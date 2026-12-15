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
rebuilding the on-disk index.
"""

import json
import math
import os
import re
import threading
import time
from bisect import bisect_left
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

    One lock serialises all calls: the document store shares a single file handle and
    uploads change the in-memory index, so concurrent requests must not interleave.
    """

    def __init__(self, index_dir: str):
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
        self._added_path = path(ADDED_FILE)
        self._added = []                         # records of uploaded docs, doc_id = n_base + i
        self._added_postings = {}                # word_id -> postings of uploaded docs only
        self._sorted_words = None                # built lazily for suggestions
        self._stems = None                       # built lazily for semantic search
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
                        self._index_added(json.loads(line))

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

    def _index_added(self, rec: dict) -> None:
        """Index one uploaded record in memory (new words get new lexicon ids)."""
        doc_id = self.size
        doc = Document(doc_id, "", rec["title"], "", "", rec.get("update_date", ""), rec["abstract"])
        rec["length"], entries = analyze_document(doc, self.lexicon)
        for entry in entries:
            self._added_postings.setdefault(entry[0], []).append([doc_id] + entry[1:])
        self._added.append(rec)
        self._remember(rec)
        self._sorted_words = self._stems = None  # the vocabulary may have grown

    def _postings(self, word_id: int) -> list:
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
        with self._lock:
            first = self.size
            with open(self._added_path, "a", encoding="utf-8", newline="\n") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            for rec in records:
                self._index_added(rec)
            return [self.document(i) for i in range(first, self.size)]

    # ----------------------------------------------------------------- search
    def _variants(self, word: str) -> list:
        """Other forms of ``word`` in the lexicon, most frequent (lowest id) first."""
        if self._stems is None:
            self._stems = {}
            for wid, w in enumerate(self.lexicon.id_to_word):
                if "." not in w and not w.isdigit():
                    self._stems.setdefault(stem(w), []).append(wid)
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
        n_docs = self.size
        avg_len = sum(self._len) / n_docs
        oldest = min((o for o in self._ord if o), default=0)    # 0 means "undated"
        span = max(1, max(self._ord) - oldest)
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

        doc_sets = [{p[0] for plist, _ in g for p in plist} for g in groups]
        matched = set.intersection(*doc_sets) if doc_sets else set()
        partial = not matched and len(words) > 1
        if partial:
            matched = set.union(*doc_sets)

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
            top = ranked[0][1] if ranked and ranked[0][1] > 0 else 1.0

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

            pages = max(1, math.ceil(len(hits) / PAGE_SIZE))
            page = min(max(1, page), pages)
            results = [{"doc": self.document(d), "score": round(100 * s / top)}
                       for d, s in hits[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]]
        return {
            "query": query, "total": len(hits), "page": page, "pages": pages,
            "results": results, "facets": facets, "base_total": len(base),
            "departments": departments, "terms": related, "partial": partial,
            "elapsed": round(time.perf_counter() - start, 4),
        }

    # ------------------------------------------------------------ suggestions
    def _complete_word(self, prefix: str, limit: int) -> list:
        """Lexicon words starting with ``prefix``, most frequent first (ids are given in order
        of first appearance, so low ids are the common words). Caller holds the lock."""
        if self._sorted_words is None:
            self._sorted_words = sorted(w for w in self.lexicon.id_to_word if "." not in w)
        words = self._sorted_words
        i, found = bisect_left(words, prefix), []
        while i < len(words) and words[i].startswith(prefix) and len(found) < 500:
            found.append(words[i])
            i += 1
        found.sort(key=self.lexicon.get)
        return found[:limit]

    def _doc_ids(self, word: str) -> set:
        wid = self.lexicon.get(word)
        return {p[0] for p in self._postings(wid)} if wid is not None else set()

    def _doc_text(self, doc_id: int) -> str:
        rec = self.docs.get(doc_id) if doc_id < self.n_base else self._added[doc_id - self.n_base]
        return f"{rec['title']}. {rec['abstract']}"

    def suggest(self, text: str, limit: int = 8) -> list:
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
            # documents that contain every context word and (one completion of) the partial word
            docs = set.intersection(*[self._doc_ids(w) for w in context]) if context else None
            if words:
                found = set().union(*[self._doc_ids(w) for w in words])
                docs = found if docs is None else docs & found
            docs = sorted(docs or ())
            sample = docs[::max(1, len(docs) // SUGGEST_DOCS)][:SUGGEST_DOCS]   # spread over the corpus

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
            return {"documents": self.size, "added": len(self._added), "vocabulary": len(self.lexicon),
                    "barrels": len(getattr(self.inverted, "manifest", {}).get("barrels", [])),
                    "categories": CATEGORIES, "category_counts": counts}

    def close(self) -> None:
        self.docs.close()
        self.inverted.close()
