"""JSON HTTP API for the UniSearch web app (standard library only).

    python -m indexer.server                                  # sample index, port 8000
    python -m indexer.server --index-dir index_data --port 8000

If the index folder has no index yet, it is built first from ``--data``.  If the index has
no word vectors, they are added from ``--glove`` (by default the GloVe subset bundled in
``data/glove_subset.txt.gz``), so semantic search also finds words close in meaning on a
host such as Render, whatever build command it was given.

Endpoints
    GET  /api/health
    GET  /api/stats
    GET  /api/search?q=&semantic=1&category=&department=&from=&to=&sort=&page=
    GET  /api/suggest?q=
    GET  /api/documents/<id>
    POST /api/documents        body: one document object or an array of them
"""

import argparse
import json
import os
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from . import config
from .build_index import build
from .embeddings import build_vectors
from .engine import SearchEngine

MAX_BODY = 6 * 1024 * 1024                  # the web app limits uploads to 5 MB
# The web app is served from another origin (e.g. Vercel); set CORS_ORIGIN to its URL in production.
CORS_ORIGIN = os.environ.get("CORS_ORIGIN", "*")


# ThreadingHTTPServer answers every request on its own thread, so a slow request (or an upload
# being indexed) never stops other users' searches; SearchEngine does its own locking.
class ApiHandler(BaseHTTPRequestHandler):
    engine: SearchEngine = None              # set per server by make_server

    def _send(self, status: int, body) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", CORS_ORIGIN)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):                    # CORS preflight for the JSON upload
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def _handle(self, route) -> None:
        """Run a route and turn every failure into a JSON error instead of a dropped connection."""
        try:
            status, body = route()
        except ValueError as exc:            # bad input: the message is meant for the user
            status, body = 400, {"error": str(exc)}
        except Exception:
            traceback.print_exc()
            status, body = 500, {"error": "The search engine hit an unexpected error."}
        self._send(status, body)

    def do_GET(self):
        url = urlsplit(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}     # last value wins for repeated keys
        e = self.engine

        def route():
            if url.path == "/api/health":
                return 200, {"ok": True}
            if url.path == "/api/stats":
                return 200, e.stats()
            if url.path == "/api/suggest":       # autocomplete: called on every keystroke
                return 200, {"suggestions": e.suggest(q.get("q", "")[:200])}
            if url.path == "/api/search":        # query lengths are capped so one request stays cheap
                page = q.get("page", "1")
                return 200, e.search(
                    q.get("q", "")[:500], semantic=q.get("semantic") == "1",
                    category=q.get("category", ""), department=q.get("department", ""),
                    date_from=q.get("from", ""), date_to=q.get("to", ""), sort=q.get("sort", ""),
                    page=int(page) if page.isdigit() else 1)
            if url.path.startswith("/api/documents/"):
                doc_id = url.path.rsplit("/", 1)[1]
                doc = e.document(int(doc_id)) if doc_id.isdigit() else None
                return (200, doc) if doc else (404, {"error": "Document not found."})
            return 404, {"error": "Unknown endpoint."}
        self._handle(route)

    def do_POST(self):
        def route():
            if urlsplit(self.path).path != "/api/documents":
                return 404, {"error": "Unknown endpoint."}
            # Uploads (JSON file, text file and the manual form all arrive here as JSON).
            # The size is checked before reading the body, so a huge request is refused unread.
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                raise ValueError("The upload must contain between 1 byte and 6 MB of JSON.")
            try:
                items = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ValueError("This file is not valid JSON. Check the example format and try again.")
            return 201, {"documents": self.engine.add(items)}
        self._handle(route)

    def log_message(self, fmt, *args):      # one short line per request
        print("%s %s" % (self.command, self.path), flush=True)


def make_server(index_dir: str, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    # A subclass per server, so two servers (e.g. in tests) never share an engine.
    handler = type("Handler", (ApiHandler,), {"engine": SearchEngine(index_dir)})
    return ThreadingHTTPServer((host, port), handler)


def main(argv=None):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="Serve the search engine over HTTP.")
    ap.add_argument("--index-dir", default=os.path.join(here, "index_data_sample"))
    ap.add_argument("--data", default=os.path.join(here, "data", "sample_arxiv.jsonl"),
                    help="corpus used to build the index when the index folder is empty")
    ap.add_argument("--glove", default=os.path.join(here, "data", "glove_subset.txt.gz"),
                    help="GloVe vectors added to an index that has none ('' to skip)")
    # hosts such as Render pass the port in $PORT and need HOST=0.0.0.0
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = ap.parse_args(argv)

    # First start on a fresh host (e.g. Render): build the index from the bundled corpus.
    glove = args.glove if args.glove and os.path.exists(args.glove) else None
    if not os.path.exists(os.path.join(args.index_dir, config.LEXICON_FILE)):
        print("No index in %s - building it from %s ..." % (args.index_dir, args.data), flush=True)
        build(args.data, args.index_dir, glove_path=glove)
    elif glove and not os.path.exists(os.path.join(args.index_dir, config.SEMANTIC_VECTORS_FILE)):
        # Without vectors semantic search only matches word forms; adding them takes ~2 s.
        print("Adding word vectors from %s ..." % glove, flush=True)
        print(build_vectors(args.index_dir, glove), flush=True)
    server = make_server(args.index_dir, args.host, args.port)
    print("UniSearch API: %d documents, listening on http://%s:%d"
          % (server.RequestHandlerClass.engine.size, args.host, args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.RequestHandlerClass.engine.close()


if __name__ == "__main__":
    main()
