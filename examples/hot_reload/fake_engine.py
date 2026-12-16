"""A tiny served process that exercises the hot-swap protocol offline.

It plays the engine: an OpenAI-compatible chat endpoint for the harness health
and warm-up gates, plus an admin API that the command hooks call. It starts the
real control service through ``rsi_ascend.hotswap_engine.serve_from_env`` and
imports ``fake_engine_ops`` so tier-2 code replacement has a module to patch.

Start it the way the harness starts a server (the target file's
``server.command``); it accepts the rendered vLLM-style flags and ignores the
ones it does not use.
"""

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fake_engine_ops  # noqa: E402 - the module tier-2 replaces

STATE = {
    "model": "fake-model",
    "policy": {"serve_args.max-num-seqs": 8},
    "admission_open": True,
    "invalidated": [],
    "graphs": ["pool-0"],
    "weights": {"revision": "base"},
    "events": [],
}
LOCK = threading.RLock()


def _record(event, **fields):
    with LOCK:
        STATE["events"].append({"event": event, **fields})


def _admin(action, payload):
    with LOCK:
        if action == "apply-policy":
            key, value = payload["key"], payload["value"]
            previous = STATE["policy"].get(key)
            STATE["policy"][key] = value
            _record("policy", key=key, value=value)
            return {"previous": previous}
        if action == "restore-policy":
            STATE["policy"][payload["key"]] = payload["value"]
            _record("restore", key=payload["key"], value=payload["value"])
            return {"restored": True}
        if action == "invalidate":
            modules = list(payload.get("modules") or [])
            STATE["invalidated"].extend(modules)
            _record("invalidate", modules=modules)
            return {"invalidated": modules}
        if action == "rebuild-graphs":
            STATE["graphs"].append(f"pool-{len(STATE['graphs'])}")
            _record("rebuild_graphs", graphs=len(STATE["graphs"]))
            return {"graphs": len(STATE["graphs"])}
        if action == "quiesce":
            STATE["admission_open"] = False
            _record("quiesce")
            return {"admission_open": False}
        if action == "resume":
            STATE["admission_open"] = True
            _record("resume")
            return {"admission_open": True}
        if action == "refresh-weights":
            revision = str(payload.get("revision", "refreshed"))
            previous = dict(STATE["weights"])
            STATE["weights"] = {"revision": revision}
            _record("refresh_weights", revision=revision)
            return {"loaded": revision, "previous": previous}
        if action == "restore-weights":
            receipt = payload.get("receipt") or {}
            previous = receipt.get("previous") if isinstance(receipt, dict) else None
            STATE["weights"] = previous if isinstance(previous, dict) else {"revision": "base"}
            _record("restore_weights", revision=STATE["weights"]["revision"])
            return {"restored": True}
    raise KeyError(action)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def _send(self, status, body):
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            return json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, ValueError):
            return None

    def do_GET(self):
        if self.path == "/health":
            with LOCK:
                body = {"status": "ok", "admission_open": STATE["admission_open"]}
            self._send(200, body)
            return
        if self.path == "/v1/models":
            self._send(200, {"object": "list",
                             "data": [{"id": STATE["model"], "object": "model"}]})
            return
        if self.path == "/admin/state":
            if self.headers.get("X-Admin-Token") != os.environ.get("RSI_HOTSWAP_TOKEN"):
                self._send(403, {"error": "forbidden"})
                return
            with LOCK:
                self._send(200, json.loads(json.dumps(STATE)))
            return
        self._send(404, {"error": "not found"})

    def do_POST(self):
        payload = self._read_json()
        if payload is None:
            self._send(400, {"error": "invalid JSON"})
            return
        if self.path.startswith("/admin/"):
            if self.headers.get("X-Admin-Token") != os.environ.get("RSI_HOTSWAP_TOKEN"):
                self._send(403, {"error": "forbidden"})
                return
            try:
                self._send(200, _admin(self.path.split("/admin/", 1)[1], payload))
            except KeyError:
                self._send(404, {"error": "unknown admin action"})
            return
        if self.path == "/v1/chat/completions":
            with LOCK:
                open_now = STATE["admission_open"]
                policy = dict(STATE["policy"])
                weights = dict(STATE["weights"])
            if not open_now:
                self._send(503, {"error": "draining"})
                return
            messages = payload.get("messages") or []
            prompt = ""
            for message in reversed(messages):
                content = message.get("content")
                if isinstance(content, str):
                    prompt = content
                    break
            scaled = fake_engine_ops.scale(len(prompt))
            self._send(200, {
                "id": "fake-completion",
                "object": "chat.completion",
                "model": payload.get("model", STATE["model"]),
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": (f"scaled={scaled} "
                                    f"max_num_seqs={policy.get('serve_args.max-num-seqs')} "
                                    f"weights={weights.get('revision')}"),
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": 8, "total_tokens": len(prompt) + 8},
            })
            return
        self._send(404, {"error": "not found"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="fake-model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    args, _unknown = parser.parse_known_args()
    STATE["model"] = args.model
    os.environ.setdefault("RSI_HOTSWAP_ADMIN_URL", f"http://{args.host}:{args.port}/admin")
    print(f"interpreter={sys.executable} prefix={sys.prefix} "
          f"virtual_env={os.environ.get('VIRTUAL_ENV')} "
          f"pythonpath={os.environ.get('PYTHONPATH')}", flush=True)
    if os.environ.get("RSI_HOTSWAP_TOKEN"):
        from rsi_ascend.hotswap_engine import serve_from_env

        server = serve_from_env()
        print(f"hot-swap control endpoint: {server.url if server else 'disabled'}", flush=True)
    else:
        print("RSI_HOTSWAP_TOKEN is unset; no hot-swap control endpoint", flush=True)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"fake engine serving on http://{args.host}:{args.port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
