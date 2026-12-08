#!/usr/bin/env python3
"""Serve a directory of images with a small, deterministic response delay."""

from __future__ import annotations

import argparse
import mimetypes
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast


class DelayedImageServer(ThreadingHTTPServer):
    """Threading HTTP server with an immutable image root and per-response delay."""

    daemon_threads = True
    allow_reuse_address = True
    # The business load can produce hundreds of concurrent URL fetches. The
    # benchmark must not turn the local test listener into the bottleneck.
    request_queue_size = 1024

    def __init__(self, address: tuple[str, int], directory: Path, delay_ms: float) -> None:
        self.directory = directory.resolve()
        self.delay_ms = delay_ms
        super().__init__(address, DelayedImageRequestHandler)


class DelayedImageRequestHandler(BaseHTTPRequestHandler):
    """Handle GET/HEAD without exposing URLs or filesystem paths in logs."""

    server_version = "DelayedImageServer/1.0"
    sys_version = ""
    # Content-Length is always emitted, so clients can safely reuse connections.
    protocol_version = "HTTP/1.1"

    @property
    def image_server(self) -> DelayedImageServer:
        return cast(DelayedImageServer, self.server)

    def log_message(self, format: str, *args: object) -> None:
        """Suppress the default access log, which includes the full request URL."""

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._serve_image(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._serve_image(send_body=False)

    def _serve_image(self, *, send_body: bool) -> None:
        try:
            path = self._image_path()
        except (ValueError, UnicodeError):
            self.send_error(400, "Bad image path")
            return
        except PermissionError:
            self.send_error(403, "Image path is outside the image directory")
            return

        if path is None or not path.is_file():
            self.send_error(404, "Image not found")
            return
        mime, _ = mimetypes.guess_type(path.name)
        if mime is None or not mime.startswith("image/"):
            self.send_error(404, "Image not found")
            return

        try:
            size = path.stat().st_size
            stream = path.open("rb")
        except OSError:
            self.send_error(404, "Image not found")
            return

        with stream:
            time.sleep(self.image_server.delay_ms / 1000.0)
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(size))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if send_body:
                try:
                    while chunk := stream.read(64 * 1024):
                        self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

    def _image_path(self) -> Path | None:
        """Resolve a URL path beneath the configured root, including symlink checks."""
        raw_path = urllib.parse.urlsplit(self.path).path
        decoded = urllib.parse.unquote(raw_path, errors="strict")
        if "\x00" in decoded:
            raise ValueError("NUL in image path")
        relative = decoded.lstrip("/")
        if not relative:
            return None
        root = self.image_server.directory
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root):
            raise PermissionError("path traversal")
        return candidate


def make_server(directory: Path | str, bind: str = "127.0.0.1", port: int = 9000, delay_ms: float = 20) -> DelayedImageServer:
    """Create a server; port zero is supported for ephemeral test servers."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"image directory does not exist: {root}")
    if delay_ms < 0:
        raise ValueError("delay-ms must be non-negative")
    return DelayedImageServer((bind, port), root, delay_ms)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True, help="Directory containing the prepared images")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--delay-ms", type=float, default=20, help="Delay before each image response (default: 20)")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")
    try:
        server = make_server(args.directory, args.bind, args.port, args.delay_ms)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    with server:
        host, port = server.server_address[:2]
        print(f"image server listening on {host}:{port}; delay_ms={args.delay_ms:g}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
