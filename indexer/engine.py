"""Query engine: ranked search over the barrels, plus documents added while running.

Ranking is BM25 with field weights. For every query word ``t`` found in document ``d``::

    tf'   = 3*tf_title + 2*tf_authors + 1*tf_abstract + 2*tf_categories
    score = idf(t) * tf' * (K1 + 1) / (tf' + K1 * (1 - B + B * len(d) / avg_len))

then a small bonus if the word appears early in the abstract and a small bonus for
newer documents.

Matching: a document must contain every query word (AND). If no document does, any
word is accepted (OR) and the result is flagged ``partial`` so the UI can say so.

Semantic mode also matches other forms of each query word that exist in the
lexicon ("network" -> "networks", "networking"), scored at ``VARIANT_WEIGHT``, and,
when the index has GloVe vectors (``build_index --glove``), the words closest in
meaning to the whole query ("tumour detection" -> "tumor", "malignant"), scored at
``SEMANTIC_WEIGHT * similarity``.  Each related word joins the query word it is most
similar to, so a document using it counts as containing that query word.

Documents added at runtime are appended to ``added_documents.jsonl`` in the index
folder and re-indexed in memory on start-up, so they survive a restart without
rebuilding the on-disk index.  Adding documents does not block searches: the slow
part (tokenizing and counting words) runs outside the search lock, and the lock is
only taken for the few milliseconds it takes to publish the finished postings.
"""

import json
import math
import os
import re
import sys
import threading
import time
from bisect import bisect_left, insort
from collections import Counter
from datetime import date

from . import config
from .barrels import BarrelReader
from .corpus import DocStoreReader, Document, clean_text, date_ordinal
from .embeddings import WordVectors, _dot
from .forward_index import analyze_document
from .inverted_index import InvertedIndexReader
from .lexicon import Lexicon
from .tokenizer import _fold as fold, tokenize

ADDED_FILE = "added_documents.jsonl"
K1, B = 1.2, 0.75
FIELD_WEIGHTS = (3.0, 2.0, 1.0, 2.0)        # title, authors, abstract, categories
EARLY_POSITION, EARLY_BONUS = 10, 1.1        # word in the first 10 abstract tokens -> +10 %
RECENCY_BONUS = 0.1                          # newest document gets +10 %, oldest +0 %
VARIANT_WEIGHT = 0.6                         # semantic variants count a bit less than the word typed
MAX_VARIANTS = 3
MAX_QUERY_WORDS = 20
PAGE_SIZE = 10
PHRASE_CONTEXT = 3                           # suggestions follow the last 3 typed words
PHRASE_WORDS = 3                             # and add at most 3 words
SUGGEST_DOCS = 200                           # documents read per suggestion request
# A word in more than this share of documents ("the", "of", "model") barely narrows the set
# of candidate documents, and decoding its posting list alone would blow the 100 ms
# autocomplete budget, so suggestions skip it and sample documents evenly instead.
SUGGEST_COMMON_RATIO = 0.25

# arXiv archive (first part of the primary category) -> subject shown as "category" in the UI.
# Everything not listed (hep-th, cond-mat, astro-ph, quant-ph, ...) is physics.
SUBJECTS = {"cs": "Computer Science", "math": "Mathematics", "stat": "Statistics",
            "eess": "Engineering", "econ": "Economics", "q-bio": "Biology", "q-fin": "Finance"}
CATEGORIES = ["Computer Science", "Mathematics", "Physics", "Statistics",
              "Engineering", "Economics", "Biology", "Finance"]
_SUFFIXES = ("ations", "ation", "ings", "ing", "ies", "ied", "ers", "er", "es", "ed", "ly", "s")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}$")
# Real arXiv ids: "2106.11502", "2106.11502v2" or old style "hep-th/9901001", "math.AG/0601001".
# Anything else (e.g. the generated "synthetic-0003" sample papers) gets no arxiv.org link.
_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5}|[a-z-]+(\.[A-Z]{2})?/\d{7})(v\d+)?$")
_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"[.;:!?()\[\]]\s")     # phrases never cross these
_WEAK_ENDINGS = set("a an and are as at be by for from in is of on or that the this to we with".split())


def process_memory_mb() -> dict:
    """RAM of this process in MB: {"current": resident memory now, "peak": highest so far}.

    Standard library only, so it works on the hosts we use: Linux (Render) reads
    /proc/self/status, Windows asks the OS through ctypes, other systems only know the peak.
    """
    try:
        if sys.platform.startswith("linux"):
            fields = {}
            with open("/proc/self/status", encoding="ascii") as f:
                for line in f:
                    key, _, value = line.partition(":")
                    if key in ("VmRSS", "VmHWM"):              # resident now / high-water mark, in kB
                        fields[key] = int(value.split()[0]) / 1024
            return {"current": round(fields["VmRSS"], 1), "peak": round(fields["VmHWM"], 1)}
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):                  # PROCESS_MEMORY_COUNTERS
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (name, ctypes.c_size_t) for name in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                        "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = wintypes.HANDLE   # a 64-bit handle, not a C int
            k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            c = Counters(cb=ctypes.sizeof(Counters))
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return {"current": round(c.WorkingSetSize / 2**20, 1), "peak": round(c.PeakWorkingSetSize / 2**20, 1)}
        import resource                                        # macOS / other Unix: peak only
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = peak / 2**20 if sys.platform == "darwin" else peak / 1024
        return {"current": round(peak_mb, 1), "peak": round(peak_mb, 1)}
    except Exception:                                          # statistics must never break the API
        return {"current": None, "peak": None}


class _Timer:
    """Running count, average and last duration of one kind of request (thread-safe)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.count, self.total, self.last = 0, 0.0, 0.0

    def add(self, seconds: float) -> None:
        with self._lock:
            self.count += 1
            self.total += seconds
            self.last = seconds

    def summary(self) -> dict:
        with self._lock:
            avg = self.total / self.count if self.count else 0.0
            return {"count": self.count, "avg_ms": round(avg * 1000, 1), "last_ms": round(self.last * 1000, 1)}


def subject_of(categories: str) -> str:
    """'cs.GT econ.TH' -> 'Computer Science' (the primary category decides)."""
    archive = (categories.split() or ["physics"])[0].split(".")[0].lower()
    return SUBJECTS.get(archive, "Physics")


def valid_date(value) -> bool:
    """True for a real calendar date written as YYYY-MM-DD."""
    if not isinstance(value, str) or not _DATE_RE.match(value):
        return False
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False


def stem(word: str) -> str:
    """Very small suffix stripper, only used to group word forms for semantic search."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[:-len(suffix)]
            break
    # drop a final "e" too, so "vote"/"votes"/"voting" and "preference"/"preferences" meet
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


class SearchEngine:
    """Everything the API needs: search, documents, suggestions, statistics, uploads.

    Concurrency (the server answers each request on its own thread):

    * ``_lock`` guards the in-memory state that queries read (document arrays, uploaded
      postings, the sorted word list) and the document store's single file handle, so
      searches, suggestions and document reads take it for the length of the call.
    * ``_upload_lock`` lets only one upload run at a time.  An upload does its slow work
      (tokenizing, counting words, writing the file) while holding only this lock, then
      takes ``_lock`` briefly to publish the result: searches are never blocked by indexing.
    """

    def __init__(self, index_dir: str):
        started = time.perf_counter()
        self.started_at = time.time()
        # Live performance figures shown on the About page (GET /api/stats).
        self.search_timer, self.suggest_timer = _Timer(), _Timer()
        self.last_indexing = None                # {"documents", "ms"} of the latest upload
        path = lambda name: os.path.join(index_dir, name)
        self.index_dir = index_dir
        self.lexicon = Lexicon.load(path(config.LEXICON_FILE))
        self.base_vocab = len(self.lexicon)
        self.docs = DocStoreReader(path(config.DOCS_FILE), path(config.DOCS_OFFSETS_FILE))
        if os.path.exists(os.path.join(index_dir, config.BARRELS_DIR, config.BARRELS_MANIFEST)):
            self.inverted = BarrelReader(index_dir)
        else:                                    # index built without barrels (--barrel-mb 0)
            self.inverted = InvertedIndexReader(path(config.INVERTED_FILE), path(config.INVERTED_OFFSETS_FILE))
        self._lock = threading.RLock()
        self._upload_lock = threading.Lock()
        self._added_path = path(ADDED_FILE)
        self._added = []                         # records of uploaded docs, doc_id = n_base + i
        self._added_postings = {}                # word_id -> postings of uploaded docs only
        self._sorted_words = []                  # alphabetical lexicon, binary-searched by autocomplete
        self._n_sorted = 0                       # lexicon ids below this are in _sorted_words
        self._stems = {}                         # stem -> word ids, for semantic word forms
        vectors_path = path(config.SEMANTIC_VECTORS_FILE)
        self.vectors = WordVectors(index_dir) if os.path.exists(vectors_path) else None

        # One pass over docs.jsonl keeps the few fields needed for filtering and ranking in RAM,
        # so a query only reads the full records of the 10 documents on the page.
        self.n_base = len(self.docs)
        self._subject, self._dept, self._date, self._ord, self._len = [], [], [], [], []
        with open(path(config.DOCS_FILE), "r", encoding="utf-8") as f:
            for line in f:
                self._remember(json.loads(line))
        if os.path.exists(self._added_path):
            with open(self._added_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        self._publish(rec, self._analyze(rec))
        # Built once here rather than on the first keystroke, so no autocomplete request pays for it.
        self._refresh_words()
        self.load_seconds = time.perf_counter() - started

    # ------------------------------------------------------------- bookkeeping
    @property
    def size(self) -> int:
        return len(self._len)

    def _remember(self, rec: dict) -> None:
        """Store the filter/ranking fields of one document (base or uploaded)."""
        primary = (rec.get("categories") or "").split()
        self._subject.append(rec.get("subject") or subject_of(rec.get("categories") or ""))
        self._dept.append(rec.get("department") or (primary[0] if primary else "Unspecified"))
        self._date.append(rec.get("update_date") or "")
        self._ord.append(rec.get("date_ord") or date_ordinal(rec.get("update_date")))
        self._len.append(max(1, rec.get("length") or 1))

    def _analyze(self, rec: dict) -> list:
        """Forward-index entries of one uploaded record: the slow part of indexing.

        Runs WITHOUT the search lock.  New words get new lexicon ids on the way; that is safe
        while searches run because ids are only appended, and a word nobody has published
        postings for yet simply matches no document.  The doc id is attached later, in _publish.
        """
        doc = Document(0, "", rec["title"], "", "", rec.get("update_date", ""), rec["abstract"])
        rec["length"], entries = analyze_document(doc, self.lexicon)
        return entries

    def _publish(self, rec: dict, entries: list) -> None:
        """Make one analysed record searchable.  Caller holds ``_lock`` (or is the constructor)."""
        doc_id = self.size                       # uploaded docs are numbered after the base corpus
        for entry in entries:
            # entry = [word_id, tf_title, tf_authors, tf_abstract, tf_categories, first_pos]
            self._added_postings.setdefault(entry[0], []).append([doc_id] + entry[1:])
        self._added.append(rec)
        self._remember(rec)

    def _refresh_words(self) -> None:
        """Bring the autocomplete word list up to date with the lexicon.  Caller holds ``_lock``.

        New words are inserted in place (binary search, O(log V) each) instead of re-sorting
        all 230k words, so an upload never makes the next keystroke slow.
        """
        new = self.lexicon.id_to_word[self._n_sorted:]
        if not self._sorted_words:               # first call: one full sort
            self._sorted_words = sorted(w for w in new if "." not in w)
        else:
            for w in new:
                if "." not in w:                 # category tokens such as "cs.gt" are not offered
                    insort(self._sorted_words, w)
        # Word-form groups for semantic search ("network" / "networks" / "networking" share
        # a stem).  Filled here for every new word, so no query ever pays to build them.
        for wid, w in enumerate(new, self._n_sorted):
            if "." not in w and not w.isdigit():
                self._stems.setdefault(stem(w), []).append(wid)
        self._n_sorted += len(new)

    def _postings(self, word_id: int) -> list:
        """Postings of a word from the on-disk barrels joined with those of uploaded documents."""
        # Uploaded doc ids are larger than every base id, so the joined list stays sorted.
        base = self.inverted.postings(word_id) if word_id < self.base_vocab else []
        return base + self._added_postings.get(word_id, [])

    # --------------------------------------------------------------- documents
    def document(self, doc_id: int):
        """The document as the UI shows it, or None for an unknown id."""
        with self._lock:
            if not 0 <= doc_id < self.size:
                return None
            rec = self.docs.get(doc_id) if doc_id < self.n_base else self._added[doc_id - self.n_base]
            arxiv_id = rec.get("id", "")
            return {
                "id": str(doc_id),
                "title": rec["title"],
                "content": rec["abstract"],
                "authors": rec.get("authors", ""),
                "category": self._subject[doc_id],
                "department": self._dept[doc_id],
                "date": rec.get("update_date", ""),
                "source": rec.get("source") or "arXiv",
                "path": f"uploads/{doc_id}" if not arxiv_id else f"abs/{arxiv_id}",
                "url": f"https://arxiv.org/abs/{arxiv_id}" if _ARXIV_ID_RE.match(arxiv_id) else "",
            }

    def add(self, items) -> list:
        """Validate, persist and index uploaded documents. Raises ValueError with a
        message meant for the user; nothing is stored unless every item is valid."""
        # Everything is validated first: one bad item rejects the whole upload, so a JSON file
        # is never half-imported.  Text is cleaned and capped so one upload cannot exhaust RAM.
        items = items if isinstance(items, list) else [items]
        if not 1 <= len(items) <= 1000:
            raise ValueError("Upload between 1 and 1000 documents at a time.")
        records = []
        for n, item in enumerate(items, 1):
            if not isinstance(item, dict):
                raise ValueError(f"Document {n} must be a JSON object.")
            for key in ("title", "content", "category"):
                if not isinstance(item.get(key), str) or not item[key].strip():
                    raise ValueError(f'Document {n} requires a nonempty "{key}" field.')
            if item["category"] not in CATEGORIES:
                raise ValueError(f"Document {n} needs one of these categories: {', '.join(CATEGORIES)}.")
            if item.get("date") not in (None, "") and not valid_date(item["date"]):
                raise ValueError(f"Document {n} needs a valid date in YYYY-MM-DD format.")
            for key in ("department", "source"):
                if item.get(key) is not None and not isinstance(item[key], str):
                    raise ValueError(f'Document {n}: "{key}" must be text.')
            records.append({
                "title": clean_text(item["title"])[:300],
                "abstract": clean_text(item["content"])[:200_000],
                "update_date": item.get("date") or "",
                "subject": item["category"],
                "department": clean_text(item.get("department"))[:120] or "Unspecified",
                "source": clean_text(item.get("source"))[:120] or "Uploaded document",
            })
        with self._upload_lock:                  # one upload at a time; searches keep running
            started = time.perf_counter()
            entries = [self._analyze(rec) for rec in records]
            # Persist before publishing, so a document that is searchable also survives a restart.
            with open(self._added_path, "a", encoding="utf-8", newline="\n") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            with self._lock:                     # short: only list appends, no text processing
                first = self.size
                for rec, doc_entries in zip(records, entries):
                    self._publish(rec, doc_entries)
                self._refresh_words()
                added = [self.document(i) for i in range(first, self.size)]
            self.last_indexing = {"documents": len(records),
                                  "ms": round((time.perf_counter() - started) * 1000, 1)}
            return added

    # ----------------------------------------------------------------- search
    def _variants(self, word: str) -> list:
        """Other forms of ``word`` in the lexicon, most frequent (lowest id) first."""
        ids = self._stems.get(stem(word), [])
        return [self.lexicon.id_to_word[i] for i in ids if self.lexicon.id_to_word[i] != word][:MAX_VARIANTS]

    def _related(self, words: list) -> dict:
        """{query word: [(related word, weight)]} for semantic mode: other forms of the word,
        then GloVe words close to the whole query, each given to its most similar query word."""
        related = {w: [(v, VARIANT_WEIGHT) for v in self._variants(w) if v not in words] for w in words}
        if self.vectors is not None:
            vec = self.vectors
            own = {w: vec.rows[vec.row_of[i]] for w in words
                   for i in [self.lexicon.get(w)] if i in vec.row_of}
            seen = set(words) | {v for forms in related.values() for v, _ in forms}
            ids = [self.lexicon.get(w) for w in own]
            for wid, sim in (vec.neighbours(ids, config.SEMANTIC_NEIGHBOURS, config.SEMANTIC_MIN_SIM) if own else []):
                word = self.lexicon.id_to_word[wid]
                if word not in seen:
                    row = vec.rows[vec.row_of[wid]]
                    anchor = max(own, key=lambda w: _dot(own[w], row))
                    related[anchor].append((word, config.SEMANTIC_WEIGHT * sim))
                    seen.add(word)
        return related

    def _rank(self, words: list, semantic: bool):
        """Return ([(doc_id, score)] best first, related terms used, partial flag)."""
        # Corpus-wide numbers BM25 needs: N and the average document length (length normalisation),
        # plus the date range used to turn a document's date into a 0..1 recency score.
        n_docs = self.size
        avg_len = sum(self._len) / n_docs
        oldest = min((o for o in self._ord if o), default=0)    # 0 means "undated"
        span = max(1, max(self._ord) - oldest)

        # Step 1 - fetch posting lists.  Each query word becomes a "group": its own postings plus,
        # in semantic mode, the postings of its related words.  Only the barrels holding these
        # words are opened (PRD: load only the barrels a query needs).
        groups, related = [], []                  # one group per query word: [(postings, weight)]
        expansions = self._related(words) if semantic else {}
        for word in words:
            extra = expansions.get(word, [])
            related += [v for v, _ in extra]
            forms = [(word, 1.0)] + extra
            group = []
            for form, weight in forms:
                wid = self.lexicon.get(form)
                plist = self._postings(wid) if wid is not None else []
                if plist:
                    group.append((plist, weight))
            groups.append(group)

        # Step 2 - multi-word matching (PRD: documents containing ALL query words, anywhere).
        # A document "contains" a query word if it contains the word or one of its related forms.
        doc_sets = [{p[0] for plist, _ in g for p in plist} for g in groups]
        matched = set.intersection(*doc_sets) if doc_sets else set()
        partial = not matched and len(words) > 1
        if partial:
            matched = set.union(*doc_sets)

        # Step 3 - score.  Frequency: BM25 over field-weighted term counts (a title hit counts 3x
        # an abstract hit).  Position: +10 % if the word is in the first 10 abstract words.
        # Rare words weigh more through idf; long documents are normalised by their length.
        scores = dict.fromkeys(matched, 0.0)
        for group in groups:
            for plist, weight in group:
                idf = math.log(1 + (n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
                for doc_id, *tfs, pos in plist:
                    if doc_id in scores:
                        tf = sum(w * t for w, t in zip(FIELD_WEIGHTS, tfs))
                        norm = K1 * (1 - B + B * self._len[doc_id] / avg_len)
                        s = weight * idf * tf * (K1 + 1) / (tf + norm)
                        scores[doc_id] += s * EARLY_BONUS if 0 <= pos < EARLY_POSITION else s
        # Step 4 - metadata: the date scales the score by up to +10 % (newest paper), then sort.
        # Ties are broken by doc id so the same query always gives the same order.
        ranked = sorted(((d, s * (1 + RECENCY_BONUS * max(0, self._ord[d] - oldest) / span))
                         for d, s in scores.items()), key=lambda x: (-x[1], x[0]))
        return ranked, related[:10], partial

    def search(self, query: str = "", semantic: bool = False, category: str = "", department: str = "",
               date_from: str = "", date_to: str = "", sort: str = "", page: int = 1) -> dict:
        """Run a query and return one page of results plus the data the filters need.

        Without a query every document is listed, newest first (browse mode).
        """
        start = time.perf_counter()
        words = list(dict.fromkeys(tokenize(query)))[:MAX_QUERY_WORDS]
        date_from = date_from if valid_date(date_from) else ""
        date_to = date_to if valid_date(date_to) else ""
        with self._lock:
            if words:
                ranked, related, partial = self._rank(words, semantic)
            else:
                ranked = sorted(((d, 0.0) for d in range(self.size)), key=lambda x: self._date[x[0]], reverse=True)
                related, partial = [], False
            top = ranked[0][1] if ranked and ranked[0][1] > 0 else 1.0     # scores shown as % of the best

            # Filters only read the small per-document arrays kept in RAM (no disk access).
            # Category counts ("facets") are computed before the category filter so the sidebar
            # can show how many results every category would have.
            departments = sorted({self._dept[d] for d, _ in ranked})
            base = [(d, s) for d, s in ranked
                    if (not department or self._dept[d] == department)
                    and (not date_from or self._date[d] >= date_from)
                    and (not date_to or (self._date[d] and self._date[d] <= date_to))]
            facets = dict.fromkeys(CATEGORIES, 0)
            for d, _ in base:
                facets[self._subject[d]] = facets.get(self._subject[d], 0) + 1
            hits = [(d, s) for d, s in base if not category or self._subject[d] == category]
            if sort == "newest":
                hits.sort(key=lambda x: self._date[x[0]], reverse=True)

            # Pagination: only the 10 documents of the requested page are read from docs.jsonl.
            pages = max(1, math.ceil(len(hits) / PAGE_SIZE))
            page = min(max(1, page), pages)
            results = [{"doc": self.document(d), "score": round(100 * s / top)}
                       for d, s in hits[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]]
        elapsed = time.perf_counter() - start
        self.search_timer.add(elapsed)
        return {
            "query": query, "total": len(hits), "page": page, "pages": pages,
            "results": results, "facets": facets, "base_total": len(base),
            "departments": departments, "terms": related, "partial": partial,
            "elapsed": round(elapsed, 4),
            "memory_mb": process_memory_mb()["current"],   # shown next to the time on the results page
        }

    # ------------------------------------------------------------ suggestions
    def _complete_word(self, prefix: str, limit: int) -> list:
        """Lexicon words starting with ``prefix``, most frequent first (ids are given in order
        of first appearance, so low ids are the common words). Caller holds the lock."""
        words = self._sorted_words               # sorted, so all words with this prefix are adjacent
        # Binary search finds the first word >= prefix in O(log V); every completion follows it.
        # This gives a trie's prefix lookup with one sorted list and no per-node objects.
        i, found = bisect_left(words, prefix), []
        while i < len(words) and words[i].startswith(prefix) and len(found) < 500:
            found.append(words[i])
            i += 1
        found.sort(key=self.lexicon.get)
        return found[:limit]

    def _doc_ids(self, word: str):
        """Ids of the documents containing ``word``, or None when the word is too common to be
        worth reading (see SUGGEST_COMMON_RATIO).  The df check reads no posting list."""
        wid = self.lexicon.get(word)
        if wid is None:
            return set()
        added = self._added_postings.get(wid, [])
        base_df = self.inverted.doc_freq(wid) if wid < self.base_vocab else 0
        if base_df + len(added) > SUGGEST_COMMON_RATIO * self.size:
            return None
        return {p[0] for p in self._postings(wid)}

    def _doc_text(self, doc_id: int) -> str:
        rec = self.docs.get(doc_id) if doc_id < self.n_base else self._added[doc_id - self.n_base]
        return f"{rec['title']}. {rec['abstract']}"

    def suggest(self, text: str, limit: int = 8) -> list:
        """Timed wrapper: every keystroke's latency feeds the autocomplete statistics."""
        start = time.perf_counter()
        try:
            return self._suggest(text, limit)
        finally:
            self.suggest_timer.add(time.perf_counter() - start)

    def _suggest(self, text: str, limit: int) -> list:
        """Google-style completions taken from the text of the papers.

        The unfinished last word is completed and the phrase is extended with the words that
        follow it most often in titles and abstracts: "machine le" -> "machine learning",
        "machine learning models". After a space the next words are suggested instead
        ("machine " -> "machine learning"). Only the last few typed words have to appear in
        this order, and only a sample of matching documents is read, so it stays fast.
        """
        # The word still being typed may be a single letter, which tokenize() would drop.
        pieces = _WORD_RE.findall(fold(text))
        partial = pieces[-1] if pieces and not text[-1:].isspace() else ""
        tokens = tokenize(" ".join(pieces[:-1] if partial else pieces))
        if not tokens and not partial:
            return []
        context = tokens[-PHRASE_CONTEXT:]
        typed = " ".join(tokens)
        with self._lock:
            words = self._complete_word(partial, 5) if partial else []
            if partial and not words:
                return []
            # Candidate documents: those with every context word and (one completion of) the
            # partial word.  Common words are left out of the filter (None = "no restriction"),
            # which is safe because the sentence scan below checks every word again anyway.
            docs = None
            for found in [self._doc_ids(w) for w in context]:
                if found is not None:
                    docs = found if docs is None else docs & found
            completions = [self._doc_ids(w) for w in words]
            if completions and None not in completions:
                found = set().union(*completions)
                docs = found if docs is None else docs & found
            docs = range(self.size) if docs is None else sorted(docs)
            sample = docs[::max(1, len(docs) // SUGGEST_DOCS)][:SUGGEST_DOCS]   # spread over the corpus

            # Count which word sequences follow the typed context in the sampled sentences:
            # the most frequent continuations become the suggestions.
            counts, k = Counter(), len(context)
            for doc_id in sample:
                for sentence in _SENTENCE_RE.split(self._doc_text(doc_id)):
                    toks = tokenize(sentence)
                    for i in range(len(toks) - k):
                        if toks[i:i + k] == context and toks[i + k].startswith(partial):
                            for n in range(1, min(PHRASE_WORDS, len(toks) - i - k) + 1):
                                phrase = toks[i + k:i + k + n]
                                if phrase[-1] not in _WEAK_ENDINGS:   # "learning of" is not useful
                                    counts[" ".join(phrase)] += 1
        # most frequent first; on ties the shorter phrase wins
        ranked = sorted(counts, key=lambda p: (-counts[p], len(p)))
        ranked += [w for w in words if w not in counts]                 # plain word completions last
        return [f"{typed} {p}".strip() for p in ranked[:limit]]

    def stats(self) -> dict:
        with self._lock:
            counts = dict.fromkeys(CATEGORIES, 0)
            for s in self._subject:
                counts[s] += 1
            data = {"documents": self.size, "added": len(self._added), "vocabulary": len(self.lexicon),
                    "barrels": len(getattr(self.inverted, "manifest", {}).get("barrels", [])),
                    "categories": CATEGORIES, "category_counts": counts}
        # Read outside the lock: the timers have their own locks and memory is per process.
        data["performance"] = {
            "memory_mb": process_memory_mb(),
            "load_seconds": round(self.load_seconds, 2),            # time to open the index at start-up
            "uptime_seconds": round(time.time() - self.started_at),
            "search": self.search_timer.summary(),
            "suggest": self.suggest_timer.summary(),
            "last_indexing": self.last_indexing,
            "semantic_vectors": self.vectors is not None,
        }
        return data

    def close(self) -> None:
        self.docs.close()
        self.inverted.close()
