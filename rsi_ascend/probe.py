"""Host probe: NPU model, CANN and package versions, and the model type; a failing command leaves its field ``None``."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import Config
from .executor import CommandResult, ExecError, Executor

#: Timeout of every probe command, in seconds.
PROBE_TIMEOUT_S = 60.0
#: Characters of each command output kept in ``raw``.
RAW_LIMIT = 2000

#: Keys of the probe result, in order.
PROBE_KEYS: tuple[str, ...] = (
    "hardware_type",
    "soc",
    "cann_version",
    "torch_npu_version",
    "vllm_ascend_version",
    "vllm_version",
    "npu_count",
    "model_type",
    "architecture",
    "raw",
)

# Result key and distribution name of each package version; all are queried in one ``python -c``.
PACKAGES: tuple[tuple[str, str], ...] = (
    ("torch_npu_version", "torch-npu"),
    ("vllm_ascend_version", "vllm-ascend"),
    ("vllm_version", "vllm"),
)
PACKAGE_QUERY = (
    "import json, importlib.metadata as m; "
    "d = {(x.metadata['Name'] or '').lower().replace('_', '-'): x.version for x in m.distributions()}; "
    f"print(json.dumps({{key: d.get(name) for key, name in {dict(PACKAGES)!r}.items()}}))"
)

# The newest toolkit's install record, read on the host (``xargs -r`` runs nothing when no file matches).
CANN_QUERY = (
    "ls -t /usr/local/Ascend/ascend-toolkit/latest/*-linux/ascend_toolkit_install.info 2>/dev/null | head -n 1 "
    "| xargs -r grep -i -m1 version"
)

# A SoC name as ``npu-smi`` prints it (``910B4``, ``310P3``), with or without the ``Ascend`` prefix.
_SOC_PATTERN = re.compile(r"\b(?:Ascend\s*)?(910\w*|310\w*)\b")


def parse_npu_smi(text: str) -> tuple[str | None, int | None]:
    """``(hardware_type, npu_count)`` from the output of ``npu-smi info``; ``None`` for whatever is not found.

    An NPU line looks like ``| 0  910B4 | OK | ...``: the NPU index and the SoC
    name share its first cell. The chip line below it (``| 0  0 | 0000:C1:00.0 |
    ...``) repeats the index with a numeric chip id, so it is not counted. The
    name is spelled the way CANN spells it (``910B4`` becomes ``Ascend910B4``).
    When no table is recognised, the first SoC name in the output is used.
    """
    names: list[str] = []
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        tokens = cells[0].split() if cells else []
        if len(tokens) >= 2:  # index and name in one cell: "0     910B4"
            index, name = tokens[0], tokens[1]
        elif len(tokens) == 1 and len(cells) >= 3:  # index and name in separate cells
            index, name = tokens[0], cells[1]
            if not re.match(r"(?:Ascend)?\d", name):
                continue
        else:
            continue
        if index.isdigit() and not name.isdigit():
            names.append(name)
    hardware_type = next((name if name.lower().startswith("ascend") else f"Ascend{name}" for name in names if name), None)
    if hardware_type is None:
        match = _SOC_PATTERN.search(text)
        hardware_type = f"Ascend{match.group(1)}" if match else None
    return hardware_type, len(names) or None


def cann_version_in(text: str) -> str | None:
    """The version on the first ``version`` line of an ``ascend_toolkit_install.info`` (``version=8.0.RC2``)."""
    for line in text.splitlines():
        if "version" not in line.lower():
            continue
        value = re.split(r"[=:]", line, maxsplit=1)[-1] if re.search(r"[=:]", line) else line
        value = value.strip().strip("\"'")
        return value if re.search(r"\d", value) else None  # "version" without a number is not a version
    return None


def model_info_text(text: str) -> tuple[str | None, str | None]:
    """Parse a model's config.json content, read locally or over SSH."""
    try:
        data = json.loads(text)
    except ValueError:
        return None, None
    if not isinstance(data, dict):
        return None, None
    architectures = data.get("architectures")
    architecture = architectures[0] if isinstance(architectures, list) and architectures else None
    model_type = data.get("model_type")
    return (str(model_type) if model_type else None, str(architecture) if architecture else None)


def model_info_in(model_path: Any) -> tuple[str | None, str | None]:
    """``(model_type, architecture)`` from the ``config.json`` of a local model directory."""
    if not model_path:
        return None, None
    try:
        return model_info_text((Path(str(model_path)) / "config.json").read_text(encoding="utf-8"))
    except OSError:
        return None, None


def _run(executor: Executor, command: list[str] | str, raw: dict[str, str], key: str) -> CommandResult | None:
    """Run one probe command; ``None`` when it cannot run. Its output (or the error) is kept in ``raw[key]``."""
    try:
        result = executor.run(command, timeout_s=PROBE_TIMEOUT_S)
    except (ExecError, OSError) as exc:
        raw[key] = str(exc)[:RAW_LIMIT]
        return None
    raw[key] = f"{result.stdout}{result.stderr}"[:RAW_LIMIT]
    return result


def probe_host(cfg: Config, executor: Executor) -> dict[str, Any]:
    """Describe the host the harness runs on; never raises because of a failing command.

    With ``probe.kind`` = ``mock`` or a set ``hardware.type`` no command runs and
    only ``hardware_type`` and ``npu_count`` are filled. Otherwise ``npu-smi info``
    supplies the SoC and the NPU count, the CANN version comes from the newest
    ``ascend_toolkit_install.info``, one ``python -c`` reports the torch_npu,
    vllm_ascend and vllm versions, and a local model directory supplies
    ``model_type`` and ``architecture``. ``soc`` equals ``hardware_type`` because
    ``npu-smi`` names nothing finer than the SoC.
    """
    result: dict[str, Any] = {key: None for key in PROBE_KEYS}
    result["raw"] = {}
    hardware_type = cfg.get("hardware.type")
    if cfg.get("probe.kind") == "mock" or hardware_type:
        result["hardware_type"] = hardware_type or "mock"
        result["npu_count"] = cfg.get("hardware.npus")
        return result

    raw: dict[str, str] = {}
    npu_smi = _run(executor, ["npu-smi", "info"], raw, "npu_smi")
    if npu_smi is not None and npu_smi.ok:
        result["hardware_type"], result["npu_count"] = parse_npu_smi(npu_smi.stdout)
        result["soc"] = result["hardware_type"]
    cann = _run(executor, CANN_QUERY, raw, "cann")
    if cann is not None and cann.ok:
        result["cann_version"] = cann_version_in(cann.stdout)
    packages = _run(executor, ["python", "-c", PACKAGE_QUERY], raw, "packages")
    if packages is not None and packages.ok:
        try:
            versions = json.loads(packages.stdout)
        except ValueError:
            versions = None
        if isinstance(versions, dict):
            for key, name in PACKAGES:
                value = versions.get(name)
                result[key] = str(value) if value else None
    if getattr(executor, "kind", None) == "ssh":
        try:
            result["model_type"], result["architecture"] = model_info_text(
                executor.read_text(f"{str(cfg.get('model.path')).rstrip('/')}/config.json")
            )
        except (ExecError, OSError):
            result["model_type"], result["architecture"] = None, None
    else:
        result["model_type"], result["architecture"] = model_info_in(cfg.get("model.path"))
    result["raw"] = raw
    return result
