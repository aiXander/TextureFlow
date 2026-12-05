"""Serve results/batch/ for the batch review pages and save their feedback to disk.

    uv run tools/review_server.py [--port 8931]      # then http://127.0.0.1:8931/<stamp>/review.html

Static files (no-cache, so a rebuilt review.html shows on reload; HTTP Range support, without which Chrome can't
seek a video it hasn't fully buffered and the viewer's frozen-frame flips land on frame 0) plus one endpoint: the
page POSTs {"fb": ..., "md": ...} to `<stamp>/feedback` every 30 s while there are unsaved changes and when the tab
is hidden or closed; it lands in results/batch/<stamp>/feedback.json (+ feedback.md, the export markdown),
written atomically. On load the page restores from feedback.json when its browser storage is empty.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results" / "batch"


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def send_head(self):  # a GET / HEAD with a Range header → 206 with that byte slice
        path = self.translate_path(self.path)
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
        if not m or not os.path.isfile(path) or m.groups() == ("", ""):
            return super().send_head()
        size = os.path.getsize(path)
        a, b = m.groups()
        if a == "":
            start, end = max(0, size - int(b)), size - 1
        else:
            start, end = int(a), min(int(b) if b else size - 1, size - 1)
        if start > end:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return None
        with open(path, "rb") as f:
            f.seek(start)
            body = f.read(end - start + 1)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        return io.BytesIO(body)

    def do_POST(self) -> None:  # noqa: N802 — http.server's naming
        parts = self.path.strip("/").split("/")
        batch = ROOT / parts[0] if len(parts) == 2 and parts[1] == "feedback" else None
        if batch is None or not (batch / "manifest.json").exists():
            self.send_error(404)
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            fb, md = body["fb"], str(body.get("md", ""))
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
            return
        for name, text in (("feedback.json", json.dumps(fb, indent=2)), ("feedback.md", md)):
            tmp = batch / f".{name}.tmp"
            tmp.write_text(text)
            os.replace(tmp, batch / name)
        self.send_response(204)
        self.end_headers()

    def log_message(self, fmt: str, *args) -> None:
        if self.command == "POST":
            super().log_message(fmt, *args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8931)
    port = ap.parse_args().port
    print(f"serving {ROOT} on http://127.0.0.1:{port}/")
    ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(ROOT))).serve_forever()
