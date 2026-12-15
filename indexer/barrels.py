"""Barrels: the inverted index split into smaller files (Stage 3).

Why barrels?
    ``inverted_index.jsonl`` is one big file (hundreds of MB for 75,000 documents).
    As the corpus grows it must never be loaded into RAM as a whole.  Following the
    Brin & Page paper, the index is cut into *barrels*.  A query only touches the
    barrels that contain its words, and only a few barrels are held in memory at once.

How the index is divided
    Barrels are contiguous **word-id ranges**: barrel ``b`` holds the posting lists of
    every word id ``w`` with ``start_b <= w < start_{b+1}``.  Finding the barrel of a
    word is therefore one binary search over the list of start ids: O(log B).

    Word ids are assigned in order of first appearance, so common words get small ids and
    their posting lists are huge, while rare words have tiny lists.  Splitting the id space
    into *equal-sized ranges* would give very uneven barrels.  Instead the builder closes a
    barrel when it reaches a target size in BYTES, so every barrel is about the same size
    (a barrel can only be bigger when a single word's list is bigger than the target).

On-disk layout (inside ``<index_dir>/barrels/``)::

    barrels.json                 manifest: ranges, sizes, counts of every barrel
    barrel_0000.jsonl            posting lines, same line format as inverted_index.jsonl
    barrel_0000.offsets.bin      uint64 per word id in the barrel's range: byte offset of
                                 that word's line inside the barrel file (or MISSING_OFFSET)
    barrel_0001.jsonl ...

Building
    One streaming pass over ``inverted_index.jsonl`` (lines are sorted by word id and are
    copied as raw bytes without decoding the posting lists). The builder retains
    offsets for one barrel at a time.

Loading (``BarrelReader``)
    * Barrel *loading* = reading that barrel's small offsets table and opening its file
      (or, with ``load_whole_barrel=True``, reading the whole file into RAM).
    * At most ``max_loaded_barrels`` barrels are loaded at once; the least recently used
      one is evicted (LRU).
    * Decoded posting lists of recently used words are kept in a second LRU cache bounded
      by the total number of postings it holds.
    * ``postings_many`` groups the words of a query by barrel so each barrel is loaded
      once per query, however many of the query's words live in it.
    * The reader is thread-safe (the web server will call it from several threads).
"""

import argparse
import json
import os
import shutil
import tempfile
import threading
import time
from array import array
from bisect import bisect_right
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional

from . import config
from .config import MISSING_OFFSET
from .inverted_index import df_of_line

_LINE_PREFIX = b'{"w":'   # every line of inverted_index.jsonl starts like this


def _word_id_of_line(line: bytes) -> int:
    """Read the word id from a raw posting line without parsing the whole JSON."""
    if not line.startswith(_LINE_PREFIX):
        raise ValueError("unexpected line in inverted index: %r" % line[:40])
    return int(line[len(_LINE_PREFIX):line.index(b",")])


def barrels_dir(index_dir: str) -> str:
    return os.path.join(index_dir, config.BARRELS_DIR)


# =============================================================== building
class _BarrelWriter:
    """Writes the barrel files one after another while streaming the inverted index."""

    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.barrels: List[dict] = []
        self._reset()

    def _reset(self) -> None:
        self._f = None
        self._start = None
        self._entries = []       # (word_id, offset_in_file) of the words in the open barrel
        self._pos = 0
        self._postings = 0

    @property
    def is_open(self) -> bool:
        return self._f is not None

    @property
    def size(self) -> int:
        return self._pos

    def open(self, first_word_id: int) -> None:
        number = len(self.barrels)
        self._number = number
        self._f = open(os.path.join(self.out_dir, config.BARREL_FILE.format(number)), "wb")
        self._start = first_word_id
        self._entries, self._pos, self._postings = [], 0, 0

    def add(self, word_id: int, line: bytes, n_postings: int) -> None:
        self._entries.append((word_id, self._pos))
        self._f.write(line)
        self._pos += len(line)
        self._postings += n_postings

    def abort(self) -> None:
        """Close the open barrel file without finishing it (used when the build fails)."""
        if self._f is not None:
            self._f.close()
            self._f = None

    def close(self, end_word_id: int) -> None:
        """Finish the open barrel; it covers word ids [start, end_word_id)."""
        self._f.close()
        offsets = array("Q", [MISSING_OFFSET]) * (end_word_id - self._start)
        for wid, off in self._entries:
            offsets[wid - self._start] = off
        number = self._number
        with open(os.path.join(self.out_dir, config.BARREL_OFFSETS.format(number)), "wb") as f:
            offsets.tofile(f)
        self.barrels.append({
            "id": number,
            "file": config.BARREL_FILE.format(number),
            "offsets_file": config.BARREL_OFFSETS.format(number),
            "start_word_id": self._start,
            "end_word_id": end_word_id,          # exclusive
            "words": len(self._entries),
            "postings": self._postings,
            "bytes": self._pos,
        })
        self._reset()


def _postings_in_line(line: bytes) -> int:
    """Document frequency stored in the line: ``{"w":42,"df":3,"p":...``"""
    start = line.index(b'"df":') + 5
    return int(line[start:line.index(b",", start)])


def build_barrels(index_dir: str, target_bytes: int = config.BARREL_TARGET_BYTES,
                  *, vocab_size: Optional[int] = None) -> dict:
    """Split ``<index_dir>/inverted_index.jsonl`` into barrels.  Returns the manifest.

    ``vocab_size`` defaults to the number of words in the offsets table of the inverted
    index (== size of the lexicon).  The old barrels directory, if any, is replaced only
    after the new one has been written completely.
    """
    if target_bytes < 1:
        raise ValueError("target_bytes must be positive")
    inverted_path = os.path.join(index_dir, config.INVERTED_FILE)
    if vocab_size is None:
        vocab_size = os.path.getsize(os.path.join(index_dir, config.INVERTED_OFFSETS_FILE)) // 8

    final_dir = barrels_dir(index_dir)
    with tempfile.TemporaryDirectory(prefix="barrels-", suffix=".tmp", dir=index_dir) as work_dir:
        staged_dir = os.path.join(work_dir, "new")
        os.mkdir(staged_dir)
        t0 = time.perf_counter()
        writer = _BarrelWriter(staged_dir)
        last_wid = -1
        try:
            with open(inverted_path, "rb") as src:
                for line in src:
                    wid = _word_id_of_line(line)
                    if wid <= last_wid:
                        raise ValueError("inverted index is not sorted by word id (at word %d)" % wid)
                    if wid >= vocab_size:
                        raise ValueError("word id %d is outside the vocabulary (%d words)" % (wid, vocab_size))
                    last_wid = wid
                    if writer.is_open and writer.size >= target_bytes:
                        writer.close(end_word_id=wid)      # the new word starts the next barrel
                    if not writer.is_open:
                        writer.open(first_word_id=0 if not writer.barrels else wid)
                    writer.add(wid, line, _postings_in_line(line))
            if writer.is_open:
                writer.close(end_word_id=vocab_size)
        except BaseException:
            writer.abort()
            raise

        barrels = writer.barrels
        manifest = {
            "format_version": config.BARRELS_FORMAT_VERSION,
            "vocab_size": vocab_size,
            "target_bytes": target_bytes,
            "num_barrels": len(barrels),
            "total_words": sum(b["words"] for b in barrels),
            "total_postings": sum(b["postings"] for b in barrels),
            "total_bytes": sum(b["bytes"] for b in barrels),
            "build_seconds": round(time.perf_counter() - t0, 3),
            "starts": [b["start_word_id"] for b in barrels],
            "barrels": barrels,
        }
        with open(os.path.join(staged_dir, config.BARRELS_MANIFEST), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        previous_dir = work_dir + ".previous.tmp"
        if os.path.exists(final_dir):
            os.rename(final_dir, previous_dir)
        try:
            os.rename(staged_dir, final_dir)
        except OSError:
            if os.path.exists(previous_dir):
                os.rename(previous_dir, final_dir)
            raise
        if os.path.exists(previous_dir):
            shutil.rmtree(previous_dir)
    return manifest


def load_manifest(index_dir: str) -> dict:
    path = os.path.join(barrels_dir(index_dir), config.BARRELS_MANIFEST)
    if not os.path.exists(path):
        raise FileNotFoundError(
            "no barrels found in %s - run: python -m indexer.barrels build --index-dir %s"
            % (barrels_dir(index_dir), index_dir))
    with open(path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if "format_version" not in manifest and "starts" in manifest:
        starts = manifest["starts"]
        ends = starts[1:] + [manifest["vocab_size"]]
        manifest["barrels"] = [
            {
                "id": number,
                "file": config.BARREL_FILE.format(number),
                "offsets_file": config.BARREL_OFFSETS.format(number),
                "start_word_id": start,
                "end_word_id": end,
            }
            for number, (start, end) in enumerate(zip(starts, ends))
        ]
        manifest["num_barrels"] = len(starts)
    elif manifest.get("format_version") != config.BARRELS_FORMAT_VERSION:
        raise ValueError("unsupported barrels format version: %r" % manifest.get("format_version"))
    return manifest


# ================================================================ reading
class _LoadedBarrel:
    """One barrel that is currently 'loaded': its offsets table + file handle (or bytes)."""
    __slots__ = ("info", "offsets", "fh", "data")

    def __init__(self, info: dict, offsets: array, fh, data: Optional[bytes]):
        self.info, self.offsets, self.fh, self.data = info, offsets, fh, data

    def read_line(self, word_id: int) -> Optional[bytes]:
        """Raw posting line of ``word_id`` or None if it has no postings in this barrel."""
        offset = self.offsets[word_id - self.info["start_word_id"]]
        if offset == MISSING_OFFSET:
            return None
        if self.data is not None:                        # whole barrel is in RAM
            end = self.data.find(b"\n", offset)
            return self.data[offset:] if end == -1 else self.data[offset:end]
        self.fh.seek(offset)                             # lazy mode: one seek + one readline
        return self.fh.readline()

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()


class BarrelReader:
    """Looks up posting lists through the barrels.  Drop-in replacement for
    ``InvertedIndexReader`` (same ``postings`` / ``doc_freq`` methods).

    Returned posting lists are shared with the internal cache: do not modify them.
    """

    def __init__(self, index_dir: str,
                 max_loaded_barrels: int = config.MAX_OPEN_BARRELS,
                 max_cached_postings: int = config.DEFAULT_MAX_CACHED_POSTINGS,
                 load_whole_barrel: bool = False):
        if max_loaded_barrels < 1:
            raise ValueError("max_loaded_barrels must be >= 1")
        self.index_dir = index_dir
        self.manifest = load_manifest(index_dir)
        self._barrels_info = self.manifest["barrels"]
        self._starts = [b["start_word_id"] for b in self._barrels_info]
        self.vocab_size = self.manifest["vocab_size"]
        self.max_loaded_barrels = max_loaded_barrels
        self.max_cached_postings = max_cached_postings
        self.load_whole_barrel = load_whole_barrel

        self._lock = threading.RLock()
        self._loaded: "OrderedDict[int, _LoadedBarrel]" = OrderedDict()     # barrel id -> loaded
        self._cache: "OrderedDict[int, list]" = OrderedDict()               # word id -> postings
        self._cached_postings = 0
        self.counters = {"barrel_loads": 0, "barrel_evictions": 0,
                         "cache_hits": 0, "cache_misses": 0}

    # --------------------------------------------------------- barrel lookup
    def barrel_of(self, word_id: int) -> Optional[int]:
        """Id of the barrel whose range contains ``word_id`` (None if out of range)."""
        if not self._starts or not 0 <= word_id < self.vocab_size:
            return None
        return bisect_right(self._starts, word_id) - 1

    def _load_barrel(self, barrel_id: int) -> _LoadedBarrel:
        """Return the loaded barrel, loading it (and evicting the LRU one) if necessary.
        Caller must hold the lock."""
        barrel = self._loaded.get(barrel_id)
        if barrel is not None:
            self._loaded.move_to_end(barrel_id)
            return barrel
        info = self._barrels_info[barrel_id]
        base = barrels_dir(self.index_dir)
        offsets = array("Q")
        with open(os.path.join(base, info["offsets_file"]), "rb") as f:
            offsets.frombytes(f.read())
        path = os.path.join(base, info["file"])
        if self.load_whole_barrel:
            with open(path, "rb") as f:
                barrel = _LoadedBarrel(info, offsets, None, f.read())
        else:
            barrel = _LoadedBarrel(info, offsets, open(path, "rb"), None)
        self._loaded[barrel_id] = barrel
        self.counters["barrel_loads"] += 1
        while len(self._loaded) > self.max_loaded_barrels:
            _, old = self._loaded.popitem(last=False)
            old.close()
            self.counters["barrel_evictions"] += 1
        return barrel

    # ----------------------------------------------------------- hot-word cache
    def _cache_get(self, word_id: int) -> Optional[list]:
        plist = self._cache.get(word_id)
        if plist is None:
            self.counters["cache_misses"] += 1
            return None
        self._cache.move_to_end(word_id)
        self.counters["cache_hits"] += 1
        return plist

    def _cache_put(self, word_id: int, plist: list) -> None:
        if not plist or word_id in self._cache or len(plist) > self.max_cached_postings:
            return                                       # never cache a list bigger than the cache
        self._cache[word_id] = plist
        self._cached_postings += len(plist)
        while self._cached_postings > self.max_cached_postings:
            _, old = self._cache.popitem(last=False)
            self._cached_postings -= len(old)

    # ------------------------------------------------------------------ lookup
    def postings(self, word_id: int) -> List[list]:
        """Postings of ``word_id`` sorted by doc id, or [] if the word has none."""
        barrel_id = self.barrel_of(word_id)
        if barrel_id is None:
            return []
        with self._lock:
            cached = self._cache_get(word_id)
            if cached is not None:
                return cached
            raw = self._load_barrel(barrel_id).read_line(word_id)
        if raw is None:
            return []
        plist = json.loads(raw.decode("utf-8"))["p"]     # decode outside the lock
        with self._lock:
            self._cache_put(word_id, plist)
        return plist

    def postings_many(self, word_ids: Iterable[int]) -> Dict[int, List[list]]:
        """Postings of several words (a query).  Words are grouped by barrel so every
        barrel is loaded once, however many of the query's words it contains."""
        result: Dict[int, List[list]] = {}
        by_barrel: Dict[int, List[int]] = {}
        for wid in dict.fromkeys(word_ids):              # de-duplicate, keep order
            barrel_id = self.barrel_of(wid)
            if barrel_id is None:
                result[wid] = []
            else:
                by_barrel.setdefault(barrel_id, []).append(wid)
        for barrel_id in sorted(by_barrel):
            for wid in by_barrel[barrel_id]:
                result[wid] = self.postings(wid)
        return result

    def doc_freq(self, word_id: int) -> int:
        """Number of documents containing ``word_id``.  Uses the cached list when there is one,
        otherwise reads the posting line and parses only its ``df`` header (no JSON decode),
        so asking how common "the" is costs about a millisecond instead of decoding 70k postings."""
        barrel_id = self.barrel_of(word_id)
        if barrel_id is None:
            return 0
        with self._lock:
            cached = self._cache.get(word_id)
            if cached is not None:
                return len(cached)
            raw = self._load_barrel(barrel_id).read_line(word_id)
        return df_of_line(raw) if raw else 0

    # --------------------------------------------------------------- bookkeeping
    def loaded_barrel_ids(self) -> List[int]:
        with self._lock:
            return list(self._loaded)

    def memory_estimate_bytes(self) -> int:
        """Rough RAM held by loaded barrels (offset tables, or whole barrels) - excludes the
        decoded-postings cache, whose size is bounded by ``max_cached_postings``."""
        with self._lock:
            total = 0
            for b in self._loaded.values():
                total += len(b.offsets) * 8
                total += len(b.data) if b.data is not None else 0
            return total

    def close(self) -> None:
        with self._lock:
            for b in self._loaded.values():
                b.close()
            self._loaded.clear()
            self._cache.clear()
            self._cached_postings = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def verify_barrels(index_dir: str) -> dict:
    """Compare each barrel posting list with the original inverted index."""
    from .inverted_index import InvertedIndexReader

    inverted = os.path.join(index_dir, config.INVERTED_FILE)
    offsets = os.path.join(index_dir, config.INVERTED_OFFSETS_FILE)
    with BarrelReader(index_dir) as barrels, InvertedIndexReader(inverted, offsets) as original:
        if barrels.vocab_size != os.path.getsize(offsets) // array("Q").itemsize:
            return {"ok": False, "reason": "Vocabulary sizes differ."}
        for word_id in range(barrels.vocab_size):
            if barrels.postings(word_id) != original.postings(word_id):
                return {"ok": False, "reason": "Postings differ for word ID %d." % word_id}
    return {"ok": True}


# ===================================================================== CLI
def _cmd_build(args) -> None:
    manifest = build_barrels(args.index_dir, target_bytes=int(args.target_mb * 1024 * 1024))
    _print_summary(manifest)


def _print_summary(manifest: dict, show_all: bool = False) -> None:
    if "format_version" not in manifest:
        print("%d barrels for %d words" % (manifest["num_barrels"], manifest["vocab_size"]))
        for b in manifest["barrels"]:
            print("%4d  %7d - %-7d" % (b["id"], b["start_word_id"], b["end_word_id"] - 1))
        return
    sizes = [b["bytes"] for b in manifest["barrels"]]
    print("barrels      : %d" % manifest["num_barrels"])
    print("vocabulary   : %d words (%d with postings)" % (manifest["vocab_size"], manifest["total_words"]))
    print("postings     : %d" % manifest["total_postings"])
    print("total size   : %.2f MB" % (manifest["total_bytes"] / 1e6))
    if sizes:
        print("barrel size  : min %.2f MB, max %.2f MB" % (min(sizes) / 1e6, max(sizes) / 1e6))
    print("build time   : %s s" % manifest.get("build_seconds"))
    rows = manifest["barrels"] if show_all or len(manifest["barrels"]) <= 12 else \
        manifest["barrels"][:5] + manifest["barrels"][-3:]
    print("\n  id  word-id range          words   postings     MB")
    for b in rows:
        print("%4d  %7d - %-7d  %8d  %9d  %6.2f" % (
            b["id"], b["start_word_id"], b["end_word_id"] - 1, b["words"], b["postings"], b["bytes"] / 1e6))
    if len(rows) < len(manifest["barrels"]):
        print("  ... (use --all to list every barrel)")


def _cmd_info(args) -> None:
    _print_summary(load_manifest(args.index_dir), show_all=args.all)


def _cmd_verify(args) -> None:
    result = verify_barrels(args.index_dir)
    if not result["ok"]:
        raise SystemExit(result["reason"])
    print("Barrel postings match the inverted index.")


def _cmd_get(args) -> None:
    from .lexicon import Lexicon
    from .tokenizer import tokenize
    lexicon = Lexicon.load(os.path.join(args.index_dir, config.LEXICON_FILE))
    with BarrelReader(args.index_dir, load_whole_barrel=args.whole) as reader:
        tokens = [t for w in args.words for t in tokenize(w)]
        ids = {t: lexicon.get(t) for t in tokens}
        known = [i for i in ids.values() if i is not None]
        t0 = time.perf_counter()
        found = reader.postings_many(known)
        ms = (time.perf_counter() - t0) * 1000
        for token, wid in ids.items():
            if wid is None:
                print("'%s': not in lexicon" % token)
            else:
                print("'%s': word_id=%d  barrel=%d  document frequency=%d"
                      % (token, wid, reader.barrel_of(wid), len(found[wid])))
        print("\nlookup took %.2f ms; barrels loaded: %s" % (ms, reader.loaded_barrel_ids()))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Build and inspect inverted-index barrels.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="split inverted_index.jsonl into barrels")
    p.add_argument("--index-dir", default="index_data")
    p.add_argument("--target-mb", type=float, default=config.BARREL_TARGET_BYTES / (1024 * 1024),
                   help="approximate size of one barrel in MB (default: %(default).0f)")
    p.set_defaults(func=_cmd_build)

    p = sub.add_parser("info", help="show the barrel table")
    p.add_argument("--index-dir", default="index_data")
    p.add_argument("--all", action="store_true", help="list every barrel")
    p.set_defaults(func=_cmd_info)

    p = sub.add_parser("verify", help="compare barrels with the inverted index")
    p.add_argument("--index-dir", default="index_data")
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("get", help="look up words through the barrels")
    p.add_argument("--index-dir", default="index_data")
    p.add_argument("words", nargs="+")
    p.add_argument("--whole", action="store_true", help="load whole barrels into RAM")
    p.set_defaults(func=_cmd_get)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
