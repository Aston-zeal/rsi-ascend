#!/usr/bin/env python3
"""Verify a ModelScope Qwen3.8 checkpoint against repository size/SHA metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--sha256", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    document = json.loads(args.metadata.read_text(encoding="utf-8"))
    files = document["Data"]["Files"]
    expected = {item["Path"]: item for item in files if item.get("Type") == "blob"}
    missing: list[str] = []
    wrong_size: list[str] = []
    wrong_hash: list[str] = []
    total_bytes = 0
    for name, item in expected.items():
        path = args.root / name
        if not path.is_file():
            missing.append(name)
            continue
        size = path.stat().st_size
        total_bytes += size
        if size != item.get("Size"):
            wrong_size.append(name)
            continue
        if args.sha256 and item.get("Sha256"):
            with path.open("rb") as stream:
                digest_builder = hashlib.sha256()
                while chunk := stream.read(16 * 1024 * 1024):
                    digest_builder.update(chunk)
                digest = digest_builder.hexdigest()
            if digest != item["Sha256"]:
                wrong_hash.append(name)
    report = {
        "root": str(args.root),
        "expected_files": len(expected),
        "total_bytes": total_bytes,
        "sha256_checked": args.sha256,
        "missing": missing,
        "wrong_size": wrong_size,
        "wrong_hash": wrong_hash,
        "ok": not (missing or wrong_size or wrong_hash),
    }
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    print(text, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
