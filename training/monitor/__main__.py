"""Serve only the monitor and selected reports on loopback."""

import argparse
import json
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from training.recognition import TITLES

from . import dashboard
from .diagnostic import report as analysis_report
from .network import network
from .reports import diagnostics

ASSETS = {
    "/": ("index.html", "text/html"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
    "/monitor.css": ("monitor.css", "text/css"),
    "/monitor.js": ("monitor.js", "text/javascript"),
    "/analysis.js": ("analysis.js", "text/javascript"),
    "/diagnostics.js": ("diagnostics.js", "text/javascript"),
    "/network.js": ("network.js", "text/javascript"),
}


class Dashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        port = self.server.server_port
        if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            return self.send_error(403)
        if self.path in ("/api/runs", "/api/dashboard"):
            data = dashboard()
            data["titles"] = TITLES
            payload = json.dumps(
                data if self.path == "/api/dashboard" else data["runs"], allow_nan=False
            ).encode()
            mime = "application/json"
        elif self.path.startswith("/api/analysis/"):
            data = analysis_report(self.path.removeprefix("/api/analysis/"))
            if not data:
                return self.send_error(404)
            payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            mime = "application/json"
        elif self.path.startswith("/api/diagnostics/"):
            report = diagnostics(self.path.removeprefix("/api/diagnostics/"))
            if not report:
                return self.send_error(404)
            payload = json.dumps(report, allow_nan=False).encode()
            mime = "application/json"
        elif self.path.startswith("/api/network/"):
            try:
                graph = network(self.path.removeprefix("/api/network/"))
            except (OSError, ValueError, subprocess.SubprocessError):
                return self.send_error(503)
            if not graph:
                return self.send_error(404)
            payload = json.dumps(graph, allow_nan=False).encode()
            mime = "application/json"
        elif self.path in ASSETS:
            name, mime = ASSETS[self.path]
            payload = Path(__file__).with_name(name).read_bytes()
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        )
        self.end_headers()
        self.wfile.write(payload)

    def log_request(self, code="-", size="-"):
        pass

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass  # The browser closed during a refresh.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    with ThreadingHTTPServer(("127.0.0.1", parser.parse_args().port), Dashboard) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
