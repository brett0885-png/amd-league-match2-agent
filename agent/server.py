#!/usr/bin/env python3
"""Resident OCR server (container entrypoint process).

Why this exists: the harness invokes `python3 /app/app.py --input-image ...`
as a fresh process per image, and a VLM takes far longer than the 30 s/image
budget to load. So the container's entrypoint starts this server once; it
loads the engine a single time (inside the 10 min startup budget, and its
VRAM residency satisfies the 1-48 GiB GPU-use gate), and app.py becomes a
thin client. Pattern validated by a competitor's Qwen3-VL entry on this
exact harness (healthy after ~23 s, 0.2-0.4 s/image).

Protocol (localhost only):
  GET  /health -> {"ok": true, "engine": "..."}
  POST /ocr    {"path": "/app/input/image_01.png"}
             -> {"lines": [[y, text, conf], ...]}
"""

import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

from .ocr_engine import make_engine
from .pipeline import run_on_image

PORT = int(os.environ.get("MATCH2_SERVER_PORT", "8077"))
_engine = None


def engine():
    global _engine
    if _engine is None:
        _engine = make_engine(os.environ.get("MATCH2_ENGINE", "vlm"))
    return _engine


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep stdout clean
        pass

    def do_GET(self):
        if self.path == "/health":
            try:
                eng = engine()
                body = {"ok": True, "engine": eng.name}
            except Exception as exc:  # engine still loading / failed
                body = {"ok": False, "error": str(exc)}
            self._send(body)
        else:
            self._send({"ok": False, "error": "not found"}, code=404)

    def do_POST(self):
        if self.path != "/ocr":
            self._send({"ok": False, "error": "not found"}, code=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length) or b"{}")
            text, conf, detail = run_on_image(engine(), req["path"])
            self._send({"ok": True, "text": text, "confidence": conf, "detail": detail})
        except Exception as exc:
            self._send({"ok": False, "error": str(exc)}, code=500)

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    engine()  # load once, up front, inside the startup budget
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
