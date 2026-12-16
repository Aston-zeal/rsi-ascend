"""Start the hot-swap control service inside a served process.

Put this directory on the server's ``PYTHONPATH`` (or call
``rsi_ascend.hotswap_engine.serve_from_env`` from a serve wrapper). Python
imports ``sitecustomize`` at interpreter start, so the control endpoint exists
before the engine loads. Nothing happens unless ``RSI_HOTSWAP_TOKEN`` is set;
``RSI_HOTSWAP_CAPABILITIES`` selects a command-driven capability document
(see ``rsi_ascend/hotswap_engine.py``).

A missing ``rsi_ascend`` package must not break the served process: the import
error is reported on stderr and the server starts without a control endpoint, so
the coordinator simply keeps using cold starts.
"""

import os
import sys

if os.environ.get("RSI_HOTSWAP_TOKEN"):
    try:
        from rsi_ascend.hotswap_engine import serve_from_env
    except ImportError as error:  # pragma: no cover - depends on the deployment
        print(f"rsi-ascend hot-swap bootstrap disabled: {error}", file=sys.stderr)
    else:
        serve_from_env()
