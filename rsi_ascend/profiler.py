"""Profiling adapters: torch_npu kernel profiles of a running server, and an offline mock."""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .config import Config
from .executor import ExecError, Executor

#: Suffix of the directory the torch_npu profiler writes (``PERF<timestamp>_ascend_pt``).
PROFILE_DIR_SUFFIX = "_ascend_pt"
#: Per-kernel table inside an analysed profile directory.
KERNEL_DETAILS = "kernel_details.csv"
#: Other files of an analysed profile directory that are worth keeping as artifacts.
ARTIFACT_NAMES = ("op_statistic.csv", "trace_view.json")
#: Kernel speedup assumed by the Amdahl estimate behind ``priority``.
PLAUSIBLE_SPEEDUP = 1.3
#: Characters of stderr kept in an error message.
ERROR_TAIL_CHARS = 2000
#: Timeout of the profiling workload, in seconds (``profile.workload_timeout_s`` overrides it).
WORKLOAD_TIMEOUT_S = 1800.0


# ----- pure summary ---------------------------------------------------------------------


def _first_column(columns: dict[str, str], matches: Callable[[str], bool]) -> str | None:
    """The original name of the first column whose lower-cased name satisfies ``matches``."""
    for lowered, original in columns.items():
        if matches(lowered):
            return original
    return None


def _to_float(value: Any) -> float | None:
    try:
        number = float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _to_count(value: Any) -> int | None:
    number = _to_float(value)
    return int(number) if number is not None and number.is_integer() else None


def summarize_kernels(rows: list[dict], *, top_k: int, head_pct: float) -> dict[str, Any]:
    """Summarise kernel rows into the total time, the ``top_k`` kernels and the heads.

    Rows are dictionaries in the spelling of torch_npu's ``kernel_details.csv``
    (or any table with a ``Name``-like and a ``Total Time``-like column): the
    name column is the first whose lower-cased name starts with ``name`` (then
    one containing it) and the time column the first whose name contains
    ``total time`` (falling back to ``duration``). ``pct`` is the share of the
    total time in percent. ``heads`` are the kernels whose share reaches
    ``head_pct`` percent, each with a ``priority``: the Amdahl estimate
    ``pct * (1 - 1 / 1.3)`` of the whole-profile gain from a 1.3x faster kernel.
    A kernel without any time is never a head. Empty input yields zeros and
    empty lists.
    """
    if not rows:
        return {"total_time_us": 0.0, "top_kernels": [], "heads": []}
    columns = {str(name).strip().lower(): name for name in rows[0]}
    name_column = _first_column(columns, lambda name: name.startswith("name")) or _first_column(
        columns, lambda name: "name" in name
    )
    time_column = _first_column(columns, lambda name: "total time" in name) or _first_column(
        columns, lambda name: "duration" in name
    )
    count_column = _first_column(columns, lambda name: name.startswith("count") or name.endswith("count"))
    if name_column is None or time_column is None:
        raise ValueError(
            f"kernel rows need a name column and a total time column; columns are {list(columns.values())}"
        )

    kernels: dict[str, dict[str, Any]] = {}
    for row in rows:
        time_us = _to_float(row.get(time_column))
        if row.get(name_column) is None or time_us is None:
            continue
        name = str(row[name_column])
        kernel = kernels.setdefault(name, {"name": name, "total_time_us": 0.0, "count": None})
        kernel["total_time_us"] += time_us
        count = _to_count(row.get(count_column)) if count_column else None
        if count is not None:
            kernel["count"] = (kernel["count"] or 0) + count
    total_us = sum(kernel["total_time_us"] for kernel in kernels.values())
    ranked = []
    for kernel in sorted(kernels.values(), key=lambda kernel: -kernel["total_time_us"]):
        pct = kernel["total_time_us"] / total_us * 100.0 if total_us > 0 else 0.0
        ranked.append({"name": kernel["name"], "total_time_us": kernel["total_time_us"], "pct": pct, "count": kernel["count"]})
    heads = [
        {**kernel, "priority": round(kernel["pct"] * (1.0 - 1.0 / PLAUSIBLE_SPEEDUP), 2)}
        for kernel in ranked
        if kernel["pct"] >= head_pct and kernel["total_time_us"] > 0
    ]
    return {"total_time_us": total_us, "top_kernels": ranked[: max(0, top_k) :], "heads": heads}


# ----- artifact discovery (local file system) -------------------------------------------


def pd_stage_evidence(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool histogram means by sample count and counters by draft count within each role."""
    hist_names = ("request_queue_time_seconds", "request_prefill_time_seconds", "mooncake_xfer_time_seconds")
    observations: dict[str, Any] = {}
    for row in rounds:
        for role, stage in (row.get("pd_stages") or {}).items():
            if not isinstance(stage, dict):
                continue
            role_data = observations.setdefault(role, {"histograms": {}, "drafts": 0, "accepted": 0})
            for key in hist_names:
                stat = (stage.get("histograms") or {}).get(key) or {}
                count, mean = stat.get("count"), stat.get("mean")
                if isinstance(count, int) and count > 0 and isinstance(mean, (int, float)) and mean >= 0:
                    pair = role_data["histograms"].setdefault(key, [0, 0.0])
                    pair[0] += count
                    pair[1] += count * mean
            counters = stage.get("counters") or {}
            drafts = counters.get("spec_decode_num_drafts_total")
            accepted = counters.get("spec_decode_num_accepted_tokens_total")
            if isinstance(drafts, (float, int)) and drafts > 0 and isinstance(accepted, (float, int)) and accepted >= 0:
                role_data["drafts"] += drafts
                role_data["accepted"] += accepted
    result = {}
    for role, data in observations.items():
        values = {key.removesuffix("_seconds") + "_mean_ms": round(total * 1000 / count, 3)
                  for key, (count, total) in data["histograms"].items()}
        if data["drafts"]:
            values["accepted_draft_tokens_per_draft"] = round(data["accepted"] / data["drafts"], 3)
        if values:
            result[role] = values
    return result


def moe_overlap(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Intersect measured device intervals within each export and device clock domain."""
    from collections import defaultdict
    from decimal import Decimal, InvalidOperation

    groups = defaultdict(list)
    for row in rows:
        name = str(row.get("Name") or "").lower()
        if "groupedmatmul" in name or "grouped_matmul" in name:
            kind = 0
        elif name.startswith(("hcom_", "hccl")) or "moedistributedispatch" in name or "moedistributecombine" in name:
            kind = 1
        else:
            continue
        try:
            start = Decimal(str(row.get("Start Time(us)")).strip())
            duration = Decimal(str(row.get("Duration(us)")).strip())
        except InvalidOperation:
            continue
        if not start.is_finite() or not duration.is_finite() or duration <= 0:
            continue
        domain = (row.get("_trace_file", ""), str(row.get("Device_id", row.get("Device ID", row.get("Device Id", "")))))
        groups[domain].extend([(start, kind, 1), (start + duration, kind, -1)])

    result = []
    for (source, device), events in sorted(groups.items()):
        active = [0, 0]
        gemm = communication = overlap = Decimal(0)
        events.sort()
        previous = events[0][0]
        for timestamp, kind, delta in events:
            elapsed = timestamp - previous
            if active[0]:
                gemm += elapsed
            if active[1]:
                communication += elapsed
            if all(active):
                overlap += elapsed
            active[kind] += delta
            previous = timestamp
        result.append({"trace": source, "device": device, "expert_gemm_us": float(gemm),
                       "communication_us": float(communication), "overlap_us": float(overlap),
                       "communication_outside_expert_gemm_us": float(communication - overlap)})
    return result


def profile_dirs(out_dir: str | Path) -> list[Path]:
    """Every ``*_ascend_pt`` directory under ``out_dir`` (at any depth), newest first."""
    root = Path(out_dir)
    if not root.is_dir():
        return []
    found = [path for path in root.rglob(f"*{PROFILE_DIR_SUFFIX}") if path.is_dir()]
    return sorted(found, key=lambda path: path.stat().st_mtime, reverse=True)


def kernel_details_in(directory: Path) -> Path | None:
    """The ``kernel_details.csv`` inside an analysed profile directory, when it exists."""
    return next((path for path in directory.rglob(KERNEL_DETAILS) if path.is_file()), None)


def read_kernel_details(path: Path | str) -> list[dict[str, Any]]:
    """Rows of a ``kernel_details.csv`` file as dictionaries."""
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as stream:
        return [{key: value for key, value in row.items() if key is not None} for row in csv.DictReader(stream)]


# ----- profilers ------------------------------------------------------------------------


class Profiler:
    """Base class: captures a kernel profile of a running server."""

    def capture(self, *, url_base: str, out_dir: str, workload_command: list[str] | None) -> dict[str, Any]:
        """Profile ``workload_command`` against the server at ``url_base``; artifacts go under ``out_dir``."""
        raise NotImplementedError


class TorchNpuProfiler(Profiler):
    """Drives the torch_npu profiler built into vLLM-Ascend.

    ``capture`` POSTs ``/start_profile``, runs the workload, POSTs
    ``/stop_profile``, then waits for ``kernel_details.csv`` to appear in a new
    ``*_ascend_pt`` directory under ``out_dir`` (or under the server's
    ``torch_profiler_dir`` when that names another directory); the directory
    must be on a file system this process can read. When only the raw profile
    directory appears, ``torch_npu.profiler.profiler.analyse`` is run on it once
    and the wait repeats.
    """

    def __init__(self, cfg: Config, executor: Executor, *, poll_interval_s: float = 2.0) -> None:
        self.cfg = cfg
        self.executor = executor
        self.poll_interval_s = poll_interval_s

    def capture(self, *, url_base: str, out_dir: str, workload_command: list[str] | None) -> dict[str, Any]:
        timeout_s = float(self.cfg.get("profile.analyse_timeout_s", 1800))
        search = self._search_dirs(out_dir)
        known = {path for directory in search for path in profile_dirs(directory)}
        self._post(f"{url_base}/start_profile", timeout_s)
        try:
            if workload_command:
                self._run_workload(workload_command)
        finally:
            self._post(f"{url_base}/stop_profile", timeout_s)

        details = self._await_kernel_details(search, known, timeout_s)
        if details is None:
            raw_dirs = [path for directory in search for path in profile_dirs(directory) if path not in known]
            if raw_dirs:
                self._analyse(raw_dirs[0], timeout_s)
                details = self._await_kernel_details(search, known, timeout_s)
        if details is None:
            raise RuntimeError(
                f"no {KERNEL_DETAILS} appeared in a new *{PROFILE_DIR_SUFFIX} directory under "
                f"{' or '.join(search)} within {timeout_s:g} s after stop_profile"
            )

        directory = next(parent for parent in details.parents if parent.name.endswith(PROFILE_DIR_SUFFIX))
        artifacts = [str(directory), str(details)]
        artifacts += [str(path) for name in ARTIFACT_NAMES if (path := next(directory.rglob(name), None)) is not None]
        summary = summarize_kernels(
            read_kernel_details(details),
            top_k=int(self.cfg.get("profile.top_k", 15)),
            head_pct=float(self.cfg.get("profile.head_pct", 5.0)),
        )
        return {**summary, "source": "torch-npu", "artifacts": artifacts}

    def _post(self, url: str, timeout_s: float) -> None:
        """POST to ``url`` with curl; any status other than 200 is an error."""
        try:
            result = self.executor.run(["curl", "-sS", "-X", "POST", "-w", "\n%{http_code}", url], timeout_s=timeout_s)
        except ExecError as exc:
            raise RuntimeError(f"could not POST {url}: {exc}") from exc
        lines = result.stdout.rstrip().split("\n")
        status = int(lines[-1]) if lines and lines[-1].strip().isdigit() else 0
        if status != 200:
            detail = " ".join(("\n".join(lines[:-1]) + " " + result.stderr).split())[-ERROR_TAIL_CHARS:]
            raise RuntimeError(f"POST {url} did not return HTTP 200 (status {status or result.returncode}): {detail}")

    def _run_workload(self, workload_command: list[str]) -> None:
        timeout_s = float(self.cfg.get("profile.workload_timeout_s", WORKLOAD_TIMEOUT_S))
        try:
            result = self.executor.run(workload_command, timeout_s=timeout_s)
        except ExecError as exc:
            raise RuntimeError(f"the profiling workload could not run: {exc}") from exc
        if not result.ok:
            raise RuntimeError(
                f"the profiling workload exited with status {result.returncode}: {result.stderr[-ERROR_TAIL_CHARS:]}"
            )

    def _analyse(self, directory: Path, timeout_s: float) -> None:
        """Run torch_npu's analysis on a raw profile directory."""
        code = f"import torch_npu.profiler.profiler as p; p.analyse({str(directory)!r})"
        try:
            result = self.executor.run(["python", "-c", code], timeout_s=timeout_s)
        except ExecError as exc:
            raise RuntimeError(f"could not analyse {directory}: {exc}") from exc
        if not result.ok:
            raise RuntimeError(
                f"analysing {directory} exited with status {result.returncode}: {result.stderr[-ERROR_TAIL_CHARS:]}"
            )

    def _search_dirs(self, out_dir: str) -> list[str]:
        """``out_dir`` first, then the ``torch_profiler_dir`` of ``server.profiler_config`` when it names another directory.

        vLLM-Ascend's profiler writes into ``torch_profiler_dir`` relative to the
        server's working directory, which with the default ``./vllm_profile`` is
        not necessarily ``out_dir``; the configured directory is searched as a
        fallback (in the same polling loop, so this costs no extra waiting).
        """
        directories = [out_dir]
        try:
            configured = json.loads(str(self.cfg.get("server.profiler_config") or "{}"))
        except ValueError:
            configured = None
        if isinstance(configured, dict) and configured.get("torch_profiler_dir"):
            fallback = str(configured["torch_profiler_dir"])
            if fallback not in directories:
                directories.append(fallback)
        return directories

    def _await_kernel_details(
        self, directories: Sequence[str], known: set[Path], timeout_s: float
    ) -> Path | None:
        """Wait up to ``timeout_s`` for ``kernel_details.csv`` in a profile directory created after ``known``."""
        deadline = time.monotonic() + timeout_s
        while True:
            for directory in [path for root in directories for path in profile_dirs(root)]:
                if directory in known:
                    continue
                details = kernel_details_in(directory)
                if details is not None:
                    return details
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            time.sleep(min(self.poll_interval_s, remaining))


class MockProfiler(Profiler):
    """Offline stand-in: summarises a fixed synthetic kernel table (no server, no subprocess)."""

    ROWS: list[dict[str, str]] = [
        {"Name": "aclnnFlashAttention", "Type": "AI_CORE", "Total Time (us)": "4500.0", "Count": "1200"},
        {"Name": "matmul all reduce", "Type": "AI_CORE", "Total Time (us)": "3000.0", "Count": "600"},
        {"Name": "rms_norm", "Type": "AI_VECTOR", "Total Time (us)": "1000.0", "Count": "2400"},
        {"Name": "other", "Type": "MIX_AIC", "Total Time (us)": "1500.0", "Count": "5000"},
    ]

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg

    def capture(self, *, url_base: str, out_dir: str, workload_command: list[str] | None) -> dict[str, Any]:
        top_k = int(self.cfg.get("profile.top_k", 15)) if self.cfg else 15
        head_pct = float(self.cfg.get("profile.head_pct", 5.0)) if self.cfg else 5.0
        summary = summarize_kernels(self.ROWS, top_k=top_k, head_pct=head_pct)
        return {**summary, "source": "mock", "artifacts": []}


def make_profiler(cfg: Config, executor: Executor) -> Profiler | None:
    """The profiler named by ``profile.kind``; ``None`` when profiling is disabled."""
    if not cfg.get("profile.enabled", True):
        return None
    kind = cfg.get("profile.kind", "torch-npu")
    if kind == "torch-npu":
        if executor.kind == "ssh":
            from .remote_profiler import RemoteTorchNpuProfiler

            return RemoteTorchNpuProfiler(cfg, executor)
        return TorchNpuProfiler(cfg, executor)
    if kind == "pd-torch-npu" and executor.kind == "ssh":
        from .remote_profiler import RemotePdTorchNpuProfiler

        return RemotePdTorchNpuProfiler(cfg, executor)
    if kind == "mock":
        return MockProfiler(cfg)
    raise ValueError(f"unsupported profile.kind {kind!r} for executor {executor.kind!r}")
