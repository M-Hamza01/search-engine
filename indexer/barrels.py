"""Barrels (Stage 3): the inverted index split into small files.

Barrel b holds the posting lists of the word ids in [starts[b], starts[b+1]).
A query opens only the barrels that contain its words, so the whole index is never in RAM.

Every barrel is a tiny copy of the Stage 2 format (a .jsonl file + an offsets file),
so the existing InvertedIndexReader is reused to read it.

    python -m indexer.barrels build  --index-dir index_data
    python -m indexer.barrels verify --index-dir index_data
"""

import argparse
import json
import os
import shutil
from array import array

from . import config
from .config import MISSING_OFFSET


def _save_barrel(folder: str, number: int, data: bytearray, offsets: array) -> None:
    """Write one barrel: its posting lines and its offsets table."""
    with open(os.path.join(folder, config.BARREL_FILE.format(number)), "wb") as f:
        f.write(data)
    with open(os.path.join(folder, config.BARREL_OFFSETS.format(number)), "wb") as f:
        offsets.tofile(f)


def build_barrels(index_dir: str, target_bytes: int = config.BARREL_TARGET_BYTES) -> dict:
    """Split inverted_index.jsonl into barrels of about ``target_bytes`` each.

    One streaming pass, no JSON parsing: the Stage 2 offsets table already tells us which
    word id owns each line (lines are sorted by word id). Time O(P), memory O(one barrel).
    """
    if target_bytes < 1:
        raise ValueError("target_bytes must be positive")
    path = lambda name: os.path.join(index_dir, name)
    final_dir = path(config.BARRELS_DIR)
    tmp_dir = final_dir + ".tmp"                         # build here, rename when complete
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir)

    offsets = array("Q")                                 # Stage 2 table: word id -> byte offset
    with open(path(config.INVERTED_OFFSETS_FILE), "rb") as f:
        offsets.frombytes(f.read())

    starts = []                                          # first word id of every barrel
    data, local = bytearray(), array("Q")                # the barrel being filled
    with open(path(config.INVERTED_FILE), "rb") as src:
        for wid, off in enumerate(offsets):
            if not starts or len(data) >= target_bytes:  # first word, or barrel is full
                if starts:
                    _save_barrel(tmp_dir, len(starts) - 1, data, local)
                starts.append(wid)                       # this word opens a new barrel
                data, local = bytearray(), array("Q")
            if off == MISSING_OFFSET:                    # word has no postings
                local.append(MISSING_OFFSET)
            else:
                local.append(len(data))                  # offset inside the barrel file
                data += src.readline()                   # copy the raw line as is
    if starts:
        _save_barrel(tmp_dir, len(starts) - 1, data, local)

    manifest = {"vocab_size": len(offsets), "target_bytes": target_bytes, "starts": starts}
    with open(os.path.join(tmp_dir, config.BARRELS_MANIFEST), "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    shutil.rmtree(final_dir, ignore_errors=True)         # swap in the new barrels only now,
    os.replace(tmp_dir, final_dir)                       # so a failed build keeps the old ones
    return manifest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Build or check the barrels of an index.")
    ap.add_argument("command", choices=["build"])
    ap.add_argument("--index-dir", default="index_data")
    ap.add_argument("--target-mb", type=float, default=config.BARREL_TARGET_BYTES / 2**20)
    args = ap.parse_args(argv)
    manifest = build_barrels(args.index_dir, int(args.target_mb * 2**20))
    print("%d barrels for %d words" % (len(manifest["starts"]), manifest["vocab_size"]))


if __name__ == "__main__":
    main()