"""Serve permanent redirects on the previous PhotoCOPY Render service."""

import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class RedirectHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path if self.path.startswith("/") else "/"
        self.send_response(301)
        self.send_header("Location", f"https://photocopy-in.onrender.com{path}")
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_HEAD = do_GET


if __name__ == "__main__":
    with ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "10000"))), RedirectHandler) as server:
        server.serve_forever()
