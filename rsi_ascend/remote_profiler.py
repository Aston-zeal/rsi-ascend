"""Remote torch_npu profiling: capture on Ascend, parse and summarise locally."""

from __future__ import annotations

import csv
import io
import json
import shlex
import time
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from .config import Config
from .executor import CommandResult, ExecError, SshExecutor
from .profiler import KERNEL_DETAILS, PROFILE_DIR_SUFFIX, Profiler, moe_overlap, summarize_kernels

_ERROR_TAIL_CHARS = 2000
_WORKLOAD_TIMEOUT_S = 1800.0


def _output_tail(*chunks: str) -> str:
    """Return a bounded, single-line tail of command output."""
    output = " ".join("\n".join(chunks).split())
    return output[-_ERROR_TAIL_CHARS:] if output else "<no output>"


class RemoteTorchNpuProfiler(Profiler):
    """Drive torch_npu on a remote Ascend host and analyse its CSV locally.

    All commands run through :class:`SshExecutor`; in particular, raw profile
    analysis also runs remotely. Only ``kernel_details.csv`` is transported back
    to this process, where its rows are parsed and summarised.
    """

    def __init__(self, cfg: Config, executor: SshExecutor, *, poll_interval_s: float = 2.0) -> None:
        self.cfg = cfg
        self.executor = executor
        self.poll_interval_s = poll_interval_s

    def capture(self, *, url_base: str, out_dir: str, workload_command: list[str] | None) -> dict[str, Any]:
        """Capture a new remote profile and return the standard kernel summary."""
        timeout_s = float(self.cfg.get("profile.analyse_timeout_s", 1800))
        search = self._search_dirs(out_dir)
        known = {path for root in search for path in self._profile_dirs(root, timeout_s)}

        self._post(f"{url_base}/start_profile", timeout_s)
        try:
            if workload_command:
                self._run_workload(workload_command)
        finally:
            self._post(f"{url_base}/stop_profile", timeout_s)

        found = self._await_kernel_details(search, known, timeout_s)
        if found is None:
            raw_dirs = self._new_profile_dirs(search, known, timeout_s)
            if raw_dirs:
                self._analyse(raw_dirs[0], timeout_s)
                found = self._await_kernel_details(search, known, timeout_s)
        if found is None:
            raise RuntimeError(
                f"no {KERNEL_DETAILS} appeared in a new *{PROFILE_DIR_SUFFIX} directory under "
                f"{' or '.join(search)} within {timeout_s:g} s after stop_profile"
            )

        directory, details_path = found
        try:
            text = self.executor.read_text(details_path)
        except ExecError as exc:
            raise RuntimeError(
                f"could not read remote {details_path}: {_output_tail(str(exc))}"
            ) from exc
        rows: list[dict[str, Any]] = [
            {key: value for key, value in row.items() if key is not None}
            for row in csv.DictReader(io.StringIO(text))
        ]
        summary = summarize_kernels(
            rows,
            top_k=int(self.cfg.get("profile.top_k", 15)),
            head_pct=float(self.cfg.get("profile.head_pct", 5.0)),
        )
        return {
            **summary,
            "source": "torch-npu-ssh",
            "artifacts": [directory, details_path],
            "analysis": "local",
        }

    def _post(self, url: str, timeout_s: float) -> None:
        """POST through remote curl and require an HTTP 200 response."""
        try:
            result = self.executor.run(
                ["curl", "-sS", "-X", "POST", "-w", "\n%{http_code}", url],
                timeout_s=timeout_s,
            )
        except ExecError as exc:
            raise RuntimeError(f"could not POST {url}: {_output_tail(str(exc))}") from exc
        lines = result.stdout.rstrip().split("\n")
        status = int(lines[-1].strip()) if lines and lines[-1].strip().isdigit() else 0
        if status != 200:
            detail = _output_tail("\n".join(lines[:-1]), result.stderr)
            raise RuntimeError(
                f"POST {url} did not return HTTP 200 "
                f"(status {status or result.returncode}): {detail}"
            )

    def _run_workload(self, workload_command: list[str]) -> None:
        timeout_s = float(self.cfg.get("profile.workload_timeout_s", _WORKLOAD_TIMEOUT_S))
        try:
            result = self.executor.run(workload_command, timeout_s=timeout_s)
        except ExecError as exc:
            raise RuntimeError(
                f"the profiling workload could not run: {_output_tail(str(exc))}"
            ) from exc
        if not result.ok:
            raise RuntimeError(
                f"the profiling workload exited with status {result.returncode}: "
                f"{_output_tail(result.stdout, result.stderr)}"
            )

    def _analyse(self, directory: str, timeout_s: float) -> None:
        """Analyse a raw profile on the remote host, never in this process."""
        code = f"import torch_npu.profiler.profiler as p; p.analyse({directory!r})"
        try:
            result = self.executor.run(["python", "-c", code], timeout_s=timeout_s)
        except ExecError as exc:
            raise RuntimeError(
                f"could not analyse remote profile {directory}: {_output_tail(str(exc))}"
            ) from exc
        if not result.ok:
            raise RuntimeError(
                f"analysing remote profile {directory} exited with status {result.returncode}: "
                f"{_output_tail(result.stdout, result.stderr)}"
            )

    def _search_dirs(self, out_dir: str) -> list[str]:
        """Return remote search roots, with the configured profiler root second."""
        directories = [out_dir]
        configured_value = self.cfg.get("server.profiler_config")
        configured: Any = configured_value
        if isinstance(configured_value, str):
            try:
                configured = json.loads(configured_value or "{}")
            except ValueError:
                configured = None
        if isinstance(configured, dict) and configured.get("torch_profiler_dir"):
            fallback = str(configured["torch_profiler_dir"])
            if fallback not in directories:
                directories.append(fallback)
        return directories

    def _profile_dirs(self, root: str, timeout_s: float) -> list[str]:
        """Find remote profile directories, treating an absent root as empty."""
        command = (
            f"find {shlex.quote(root)} -type d "
            f"-name {shlex.quote('*' + PROFILE_DIR_SUFFIX)} -print"
        )
        result = self._run_find(command, f"profile directories under {root}", timeout_s)
        if result is None:
            return []
        return sorted(
            (line.strip() for line in result.stdout.splitlines() if line.strip()),
            reverse=True,
        )

    def _kernel_details(self, directory: str, timeout_s: float) -> str | None:
        """Return the first remote kernel_details.csv below a profile directory."""
        command = (
            f"find {shlex.quote(directory)} -name {shlex.quote(KERNEL_DETAILS)} "
            "-print | head -n 1"
        )
        result = self._run_find(command, f"{KERNEL_DETAILS} under {directory}", timeout_s)
        if result is None:
            return None
        return next((line.strip() for line in result.stdout.splitlines() if line.strip()), None)

    def _run_find(self, command: str, description: str, timeout_s: float) -> CommandResult | None:
        """Run a bounded find; find's status 1 includes a missing search root."""
        try:
            result = self.executor.run(command, timeout_s=timeout_s)
        except ExecError as exc:
            raise RuntimeError(
                f"could not find remote {description}: {_output_tail(str(exc))}"
            ) from exc
        if not result.ok:
            if result.returncode == 1:
                return None
            raise RuntimeError(
                f"could not find remote {description} (status {result.returncode}): "
                f"{_output_tail(result.stdout, result.stderr)}"
            )
        return result

    def _new_profile_dirs(
        self, directories: Sequence[str], known: set[str], timeout_s: float
    ) -> list[str]:
        return [
            path
            for root in directories
            for path in self._profile_dirs(root, timeout_s)
            if path not in known
        ]

    def _await_kernel_details(
        self, directories: Sequence[str], known: set[str], timeout_s: float
    ) -> tuple[str, str] | None:
        """Poll for kernel details in a directory not present before capture."""
        deadline = time.monotonic() + timeout_s
        while True:
            for directory in self._new_profile_dirs(directories, known, timeout_s):
                details = self._kernel_details(directory, timeout_s)
                if details is not None:
                    return directory, details
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            time.sleep(min(self.poll_interval_s, remaining))


class RemotePdTorchNpuProfiler(RemoteTorchNpuProfiler):
    """Capture representative Prefill and Decode workers during one routed workload."""

    def _docker(self, command: list[str], timeout_s: float) -> str:
        args = ["docker", "exec", str(self.cfg.require("profile.pd_container")), *command]
        result = self.executor.run(args, timeout_s=timeout_s)
        if not result.ok:
            raise RuntimeError(f"profiling command {command[0]} failed: {_output_tail(result.stderr)}")
        return result.stdout

    def _endpoints(self) -> dict[str, str]:
        roles = ("prefill", "decode-0")
        endpoints = {}
        for row in self.cfg.get("server.readiness") or []:
            if row["name"] in roles:
                url = urlsplit(row["url"])
                if url.scheme and url.netloc:
                    endpoints[row["name"]] = f"{url.scheme}://{url.netloc}"
        if set(endpoints) != set(roles):
            raise RuntimeError("per-role profiling needs absolute prefill and decode-0 readiness URLs")
        return {role: endpoints[role] for role in roles}

    def _collect_role(self, role: str, out_dir: str, timeout_s: float) -> tuple[list[dict], list[str]]:
        remote = f"{out_dir}/{role}"
        local = self.cfg.work_dir() / "measurements" / PurePosixPath(out_dir).name / role
        local.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + timeout_s
        analysed = False
        while True:
            paths = self._docker(["find", remote, "-name", KERNEL_DETAILS, "-type", "f"], 40).splitlines()
            if paths:
                rows = []
                for index, path in enumerate(sorted(paths), 1):
                    text = self._docker(["cat", path], 90)
                    (local / f"{index:02d}-{KERNEL_DETAILS}").write_text(text, encoding="utf-8")
                    rows.extend({**row, "_trace_file": path} for row in csv.DictReader(io.StringIO(text)))
                if rows:
                    return rows, paths
            if not analysed:
                traces = self._docker(["find", remote, "-name", f"*{PROFILE_DIR_SUFFIX}", "-type", "d"], 40)
                if traces.strip():
                    code = "import sys; from torch_npu.profiler.profiler import analyse; analyse(sys.argv[1])"
                    self._docker(["python", "-c", code, remote], timeout_s)
                    analysed = True
                    continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"no kernel events exported for {role} under {remote}")
            time.sleep(min(remaining, self.poll_interval_s))

    def capture(self, *, url_base: str, out_dir: str, workload_command: list[str] | None) -> dict[str, Any]:
        if not workload_command:
            raise RuntimeError("PD profiling requires the routed business workload")
        endpoints = self._endpoints()
        timeout_s = float(self.cfg.get("profile.analyse_timeout_s", 1800))
        started: list[str] = []
        capture_error: BaseException | None = None
        stop_errors: list[str] = []
        try:
            for endpoint in endpoints.values():
                self._post(f"{endpoint}/start_profile", timeout_s)
                started.append(endpoint)
            self._run_workload(workload_command)
        except BaseException as exc:
            capture_error = exc
            raise
        finally:
            for endpoint in reversed(started):
                try:
                    self._post(f"{endpoint}/stop_profile", timeout_s)
                except RuntimeError as exc:
                    stop_errors.append(str(exc))
            if stop_errors and capture_error is None:
                raise RuntimeError("; ".join(stop_errors))

        roles = {}
        artifacts = []
        for role in endpoints:
            rows, paths = self._collect_role(role, out_dir, timeout_s)
            artifacts.extend(paths)
            roles[role] = summarize_kernels(
                rows, top_k=int(self.cfg.get("profile.top_k", 15)), head_pct=float(self.cfg.get("profile.head_pct", 5.0)),
            )
            roles[role]["moe_overlap"] = moe_overlap(rows)
        heads = [{**row, "role": role} for role, data in roles.items() for row in data["heads"]]
        top = [{**row, "role": role} for role, data in roles.items() for row in data["top_kernels"]]
        return {
            "source": "pd-torch-npu-ssh", "artifacts": artifacts, "analysis": "local", "by_role": roles,
            "heads": sorted(heads, key=lambda row: -row["priority"]), "top_kernels": top,
        }
