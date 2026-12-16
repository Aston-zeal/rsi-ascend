"""Command hooks for the offline fake engine (examples/hot_reload).

Each subcommand reads one JSON object on stdin, calls the engine's admin API and
prints the JSON reply on stdout. ``apply-policy`` deliberately refuses the
``serve_args.enforce-eager`` key so that a multi-key activation exercises the
service's rollback path.
"""

import json
import os
import sys
import urllib.error
import urllib.request

REFUSED_KEYS = {"serve_args.enforce-eager"}
ACTIONS = (
    "apply-policy",
    "restore-policy",
    "invalidate",
    "rebuild-graphs",
    "quiesce",
    "resume",
    "refresh-weights",
    "restore-weights",
)


def call(action, payload):
    base = os.environ.get("RSI_HOTSWAP_ADMIN_URL")
    token = os.environ.get("RSI_HOTSWAP_TOKEN")
    if not base or not token:
        raise SystemExit("RSI_HOTSWAP_ADMIN_URL and RSI_HOTSWAP_TOKEN are required")
    request = urllib.request.Request(
        f"{base.rstrip('/')}/{action}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Admin-Token": token},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        raise SystemExit(f"{action} failed with HTTP {exc.code}: {detail}") from None
    except (urllib.error.URLError, OSError) as exc:
        raise SystemExit(f"{action} could not reach the engine: {exc}") from None


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action not in ACTIONS:
        raise SystemExit(f"unknown hook: {action!r}")
    payload = json.loads(sys.stdin.read() or "{}")
    if action == "apply-policy" and payload.get("key") in REFUSED_KEYS:
        raise SystemExit(f"engine refuses {payload['key']} at runtime")
    print(json.dumps(call(action, payload), ensure_ascii=False))


if __name__ == "__main__":
    main()
