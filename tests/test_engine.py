"""Tests for the query engine and the HTTP API.  Run from backend/:
    python -m unittest discover -s tests -v
"""

import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from indexer import config
from indexer.build_index import build
from indexer.engine import SearchEngine, stem, subject_of
from indexer.server import make_server
from indexer.tokenizer import tokenize

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "data", "sample_arxiv.jsonl")
NEW_DOC = {"title": "Quokka habitat survey", "content": "Field notes on quokka populations.",
           "category": "Biology", "date": "2026-01-02", "department": "Zoology"}


class SearchEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base = os.path.join(cls._tmp.name, "base")
        build(SAMPLE, cls.base, barrel_bytes=20_000)
        cls.engine = SearchEngine(cls.base)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()
        cls._tmp.cleanup()

    def words_of(self, doc):
        return set(tokenize(f"{doc['title']} {doc['authors']} {doc['content']}"))

    def test_and_query_returns_only_documents_with_every_word(self):
        res = self.engine.search("voting election preference")
        self.assertGreater(res["total"], 0)
        self.assertFalse(res["partial"])
        for hit in res["results"]:
            self.assertTrue({"voting", "election", "preference"} <= self.words_of(hit["doc"]))
        scores = [h["score"] for h in res["results"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(scores[0], 100)

    def test_falls_back_to_any_word_when_no_document_has_all(self):
        res = self.engine.search("coisotropic voting")
        self.assertTrue(res["partial"])
        self.assertGreater(res["total"], 0)

    def test_unknown_and_empty_queries(self):
        self.assertEqual(self.engine.search("zzqxw")["total"], 0)
        browse = self.engine.search("")
        self.assertEqual(browse["total"], self.engine.size)
        dates = [h["doc"]["date"] for h in browse["results"]]
        self.assertEqual(dates, sorted(dates, reverse=True))

    def test_filters_facets_and_paging(self):
        res = self.engine.search("", category="Mathematics", page=2)
        self.assertEqual(res["total"], res["facets"]["Mathematics"])
        self.assertEqual(res["page"], 2)
        self.assertTrue(all(h["doc"]["category"] == "Mathematics" for h in res["results"]))
        last = self.engine.search("", page=10**6)                # out of range -> last page
        self.assertEqual(last["page"], last["pages"])
        dated = self.engine.search("", date_from="2015-01-01", date_to="2016-12-31")
        self.assertTrue(all("2015" <= h["doc"]["date"][:4] <= "2016" for h in dated["results"]))
        self.assertEqual(self.engine.search("", date_from="not-a-date")["total"], self.engine.size)

    def test_semantic_mode_adds_word_forms(self):
        self.assertEqual(stem("networks"), stem("network"))
        plain = self.engine.search("preference")
        semantic = self.engine.search("preference", semantic=True)
        self.assertIn("preferences", semantic["terms"])
        self.assertGreaterEqual(semantic["total"], plain["total"])

    def test_suggestions_complete_words_and_phrases_from_the_papers(self):
        self.assertIn("social voting", self.engine.suggest("social vot"))
        phrases = self.engine.suggest("Derived coiso")              # a real paper title
        self.assertIn("derived coisotropic structures", phrases)
        self.assertTrue(all(p.startswith("derived coisotropic") for p in phrases))
        after_space = self.engine.suggest("coisotropic structures on ")   # next words
        self.assertIn("coisotropic structures on morphisms", after_space)
        self.assertTrue(all(p.startswith("social v") for p in self.engine.suggest("social v")))
        self.assertEqual(self.engine.suggest("zzqx"), [])
        self.assertEqual(self.engine.suggest("   "), [])

    def test_only_real_arxiv_ids_get_a_link(self):
        urls = {self.engine.docs.get(d)["id"]: self.engine.document(d)["url"] for d in range(self.engine.n_base)}
        self.assertEqual(urls["2106.11502"], "https://arxiv.org/abs/2106.11502")
        self.assertEqual(urls["synthetic-0003"], "")

    def test_subject_mapping(self):
        self.assertEqual(subject_of("cs.GT econ.TH"), "Computer Science")
        self.assertEqual(subject_of("hep-th"), "Physics")

    def test_added_documents_are_searchable_and_survive_a_restart(self):
        folder = os.path.join(self._tmp.name, "uploads")
        shutil.copytree(self.base, folder)
        engine = SearchEngine(folder)
        added = engine.add([NEW_DOC])
        self.assertEqual(added[0]["id"], str(engine.size - 1))
        self.assertEqual(engine.search("quokka")["results"][0]["doc"]["title"], NEW_DOC["title"])
        engine.close()
        reopened = SearchEngine(folder)
        self.assertEqual(reopened.search("quokka habitat")["total"], 1)
        self.assertEqual(reopened.document(engine.size - 1)["department"], "Zoology")
        reopened.close()

    def test_upload_does_not_block_searches(self):
        # PRD: "index updates must not block searches". Hold an upload inside its slow
        # indexing step and check that a search and a suggestion still finish meanwhile.
        folder = os.path.join(self._tmp.name, "nonblocking")
        shutil.copytree(self.base, folder)
        engine = SearchEngine(folder)
        inside, release = threading.Event(), threading.Event()
        analyze = engine._analyze

        def slow_analyze(rec):
            inside.set()
            release.wait(5)
            return analyze(rec)

        with mock.patch.object(engine, "_analyze", slow_analyze):
            upload = threading.Thread(target=engine.add, args=([NEW_DOC],))
            upload.start()
            self.assertTrue(inside.wait(5))
            done = []
            reader = threading.Thread(target=lambda: done.append(
                (engine.search("voting")["total"], engine.suggest("vot"))))
            reader.start()
            reader.join(2)
            self.assertTrue(done, "search was blocked by the running upload")
            self.assertEqual(engine.search("quokka")["total"], 0)   # not published yet
            release.set()
            upload.join(5)
        self.assertEqual(engine.search("quokka")["total"], 1)
        engine.close()

    def test_suggestions_stay_fast_for_common_words(self):
        # Words in most documents ("the", "of") are skipped as filters, so no keystroke
        # has to decode a posting list that covers the whole corpus.
        self.assertIsNone(self.engine._doc_ids("the"))
        self.assertTrue(self.engine.suggest("of th"))

    def test_stats_report_memory_and_timings(self):
        self.engine.search("voting")
        self.engine.suggest("vot")
        perf = self.engine.stats()["performance"]
        self.assertGreater(perf["memory_mb"]["current"], 0)
        self.assertGreaterEqual(perf["memory_mb"]["peak"], perf["memory_mb"]["current"])
        self.assertGreaterEqual(perf["search"]["count"], 1)
        self.assertGreaterEqual(perf["suggest"]["count"], 1)
        self.assertGreaterEqual(perf["load_seconds"], 0)  # can round to 0.0 on small indexes
        self.assertIn("memory_mb", self.engine.search("voting"))

    def test_invalid_uploads_are_rejected_without_storing_anything(self):
        size = self.engine.size
        for bad in ([], [{"title": "x"}], [dict(NEW_DOC, category="Poetry")],
                    [dict(NEW_DOC, date="2026-02-30")], [NEW_DOC, "oops"]):
            with self.assertRaises(ValueError):
                self.engine.add(bad)
        self.assertEqual(self.engine.size, size)


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        build(SAMPLE, cls._tmp.name)
        cls.server = make_server(cls._tmp.name, port=0)          # any free port
        cls.url = "http://127.0.0.1:%d" % cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.server.RequestHandlerClass.engine.close()
        cls._tmp.cleanup()

    def call(self, path, body=None):
        data = None if body is None else body.encode() if isinstance(body, str) else json.dumps(body).encode()
        try:
            with urlopen(Request(self.url + path, data=data, method="POST" if data else "GET")) as r:
                return r.status, json.loads(r.read())
        except HTTPError as err:
            return err.code, json.loads(err.read())

    def test_search_and_document_round_trip(self):
        status, res = self.call("/api/search?q=voting+election&sort=newest&page=abc")
        self.assertEqual(status, 200)
        doc_id = res["results"][0]["doc"]["id"]
        status, doc = self.call("/api/documents/" + doc_id)
        self.assertEqual((status, doc["id"]), (200, doc_id))

    def test_errors_are_json(self):
        self.assertEqual(self.call("/api/documents/999999")[0], 404)
        self.assertEqual(self.call("/api/documents/abc")[0], 404)
        self.assertEqual(self.call("/api/nope")[0], 404)
        status, body = self.call("/api/documents", "{not json")
        self.assertEqual(status, 400)
        self.assertIn("not valid JSON", body["error"])

    def test_cors_allows_the_separately_hosted_web_app(self):
        with urlopen(Request(self.url + "/api/documents", method="OPTIONS")) as r:
            self.assertEqual(r.status, 204)
            self.assertIn("POST", r.headers["Access-Control-Allow-Methods"])
        with urlopen(self.url + "/api/stats") as r:
            self.assertEqual(r.headers["Access-Control-Allow-Origin"], "*")

    def test_upload_then_find(self):
        status, body = self.call("/api/documents", dict(NEW_DOC, title="Wombat burrow census",
                                                       content="Counting wombat burrows."))
        self.assertEqual(status, 201)
        _, res = self.call("/api/search?q=wombat")
        self.assertEqual(res["results"][0]["doc"]["id"], body["documents"][0]["id"])
        _, stats = self.call("/api/stats")
        self.assertEqual(stats["added"], 1)



class GloveSemanticTests(unittest.TestCase):
    """A tiny corpus and a hand-written 3-dimensional "GloVe" file."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        d = cls._tmp.name
        records = [
            {"id": "uk", "title": "Tumour detection", "abstract": "We detect a tumour in scans."},
            {"id": "us", "title": "Tumor detection", "abstract": "We detect a tumor in scans."},
            {"id": "piano", "title": "Piano detection", "abstract": "We detect a piano in scans."},
        ]
        with open(os.path.join(d, "in.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
        cls.glove = os.path.join(d, "glove.txt")
        with open(cls.glove, "w", encoding="utf-8") as f:
            f.write("tumour 1 0 0\ntumor 0.95 0.1 0\npiano 0 0 1\ndetection 0 1 0\n")
        cls.out = os.path.join(d, "idx")
        # the tiny corpus would fail the real document-frequency limits
        with mock.patch.object(config, "SEMANTIC_MIN_DF", 1), \
                mock.patch.object(config, "SEMANTIC_MAX_DF_RATIO", 1.0):
            build(os.path.join(d, "in.jsonl"), cls.out, glove_path=cls.glove)
        cls.engine = SearchEngine(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()
        cls._tmp.cleanup()

    def ids(self, result):
        return [r["doc"]["title"] for r in result["results"]]

    def test_related_word_counts_as_the_query_word(self):
        self.assertEqual(self.ids(self.engine.search("tumour detection")), ["Tumour detection"])
        semantic = self.engine.search("tumour detection", semantic=True)
        self.assertIn("tumor", semantic["terms"])
        self.assertNotIn("piano", semantic["terms"])
        self.assertEqual(self.ids(semantic), ["Tumour detection", "Tumor detection"])

    def test_rebuild_without_glove_removes_vectors(self):
        out = os.path.join(self._tmp.name, "plain")
        build(os.path.join(self._tmp.name, "in.jsonl"), out, glove_path=self.glove)
        build(os.path.join(self._tmp.name, "in.jsonl"), out)
        self.assertFalse(os.path.exists(os.path.join(out, config.SEMANTIC_VECTORS_FILE)))
        engine = SearchEngine(out)
        try:
            self.assertIsNone(engine.vectors)
            self.assertEqual(engine.search("tumour", semantic=True)["total"], 1)   # word forms only
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
