"""Remote operator build, packaging, isolated installation, and rollback.

The coordinator uses this module only to execute already-decided operator work on
an Ascend host.  Analysis and tuning decisions remain outside this module.
"""

from __future__ import annotations

import math
import posixpath
import shlex
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from string import Formatter
from typing import Any

from .config import Config
from .executor import CommandResult, ExecError, SshExecutor
from .util import env_value, write_json_atomic

_TAIL_CHARS = 4000
_FORBIDDEN_ROOTS = frozenset({"/", "/usr", "/etc"})
_INSTALL_FIELDS = frozenset({"package", "install_root", "worktree"})


@dataclass
class OperatorStep:
    """The observable result of one remote pipeline command."""

    name: str
    command: str
    returncode: int
    duration_s: float
    stdout_tail: str
    stderr_tail: str


@dataclass
class OperatorRun:
    """The complete outcome of an operator attempt, including unrun-step absence."""

    ok: bool
    install_root: str | None
    activation_env: dict[str, str]
    package: str | None
    steps: list[OperatorStep]
    artifacts: list[str]
    error: str | None


class RemoteOperatorPipeline:
    """Execute trusted operator commands through an SSH-compatible executor."""

    def __init__(self, cfg: Config, executor: SshExecutor) -> None:
        self.cfg = cfg
        self.executor = executor
        # Uninstall templates may refer to a package discovered during run().
        # The API deliberately has no package argument for rollback().
        self._packages: dict[tuple[str, str], str] = {}

    def configured(self) -> bool:
        """Return whether an explicit build/test/benchmark/package/install command exists."""
        return any(
            self._is_set(self.cfg.get(f"kernel.{name}"))
            for name in (
                "build_command",
                "correctness_command",
                "benchmark_command",
                "package_command",
                "install_command",
            )
        )

    def run(self, *, worktree: str, attempt_id: str, local_workspace: Path) -> OperatorRun:
        """Run the configured pipeline, stopping immediately at its first failure."""
        steps: list[OperatorStep] = []
        package: str | None = None
        install_root: str | None = None

        try:
            timeout_s = self._step_timeout_s()
            activation_env = self._activation_env()
            build_command = self._command("build_command")
            package_command = self._command("package_command")
            correctness_command = self._command("correctness_command")
            benchmark_command = self._command("benchmark_command")
            install_template = self._command("install_command")
            uninstall_command = self._command("uninstall_command")
            package_glob = self._package_glob()
            allow_global = bool(self.cfg.get("kernel.allow_global_install", False))
            install_fields = self._template_fields(install_template, _INSTALL_FIELDS, "install_command")
            if uninstall_command is not None:
                self._template_fields(uninstall_command, _INSTALL_FIELDS, "uninstall_command")
            if allow_global and uninstall_command is None:
                raise ValueError("kernel.uninstall_command is required when kernel.allow_global_install is true")

            install_planned = install_template is not None or package_glob is not None
            if install_template is not None and "package" in install_fields and package_glob is None:
                raise ValueError("kernel.install_command uses {package} but kernel.package_glob is not set")
            if package_glob is not None:
                self._absolute_posix(worktree, "worktree")

            planned_install_root: str | None = None
            if install_planned:
                configured_root = self.cfg.get("kernel.install_root")
                if configured_root is None:
                    planned_install_root = self._default_install_root(attempt_id)
                else:
                    planned_install_root = self._absolute_posix(str(configured_root), "kernel.install_root")
                if not allow_global:
                    planned_install_root = self._safe_isolated_path(planned_install_root)
        except (TypeError, ValueError) as exc:
            return self._finish(
                local_workspace=local_workspace,
                ok=False,
                install_root=None,
                activation_env={},
                package=None,
                steps=steps,
                error=f"configuration error: {exc}",
            )

        for name, command in (("build", build_command), ("package", package_command)):
            if command is None:
                continue
            step = self._execute(name, command, worktree=worktree, timeout_s=timeout_s)
            steps.append(step)
            if step.returncode != 0:
                return self._finish_run(local_workspace, install_root, activation_env, package, steps, step)

        if package_glob is not None:
            discovery_command = self._discovery_command(worktree, package_glob)
            step = self._execute("package-discovery", discovery_command, worktree=worktree, timeout_s=timeout_s)
            steps.append(step)
            if step.returncode != 0:
                return self._finish_run(local_workspace, install_root, activation_env, package, steps, step)
            try:
                package = self._newest_package(step.stdout_tail, worktree)
            except ValueError as exc:
                return self._finish(
                    local_workspace=local_workspace,
                    ok=False,
                    install_root=None,
                    activation_env=activation_env,
                    package=None,
                    steps=steps,
                    error=f"package discovery failed: {exc}",
                )
            if package is None:
                return self._finish(
                    local_workspace=local_workspace,
                    ok=False,
                    install_root=None,
                    activation_env=activation_env,
                    package=None,
                    steps=steps,
                    error=f"package discovery failed: no file below {worktree!r} matches {package_glob!r}",
                )
            self._packages[(worktree, attempt_id)] = package

        if install_planned:
            # planned_install_root is guaranteed by the configuration block above.
            assert planned_install_root is not None
            install_root = planned_install_root
            if install_template is None:
                assert package is not None  # package_glob selects the default installer
                install_command = (
                    f"bash {shlex.quote(package)} --install-path={shlex.quote(install_root)}"
                )
            else:
                install_command = self._render_template(
                    install_template,
                    package=package,
                    install_root=install_root,
                    worktree=worktree,
                )
            step = self._execute("install", install_command, worktree=worktree, timeout_s=timeout_s)
            steps.append(step)
            if step.returncode != 0:
                return self._finish_run(local_workspace, install_root, activation_env, package, steps, step)
            if not activation_env:
                activation_env = {"ASCEND_CUSTOM_OPP_PATH": install_root}

        for name, command in (("correctness", correctness_command), ("benchmark", benchmark_command)):
            if command is None:
                continue
            step = self._execute(name, command, worktree=worktree, timeout_s=timeout_s)
            steps.append(step)
            if step.returncode != 0:
                return self._finish_run(local_workspace, install_root, activation_env, package, steps, step)

        return self._finish(
            local_workspace=local_workspace,
            ok=True,
            install_root=install_root,
            activation_env=activation_env,
            package=package,
            steps=steps,
            error=None,
        )

    def rollback(self, *, worktree: str, attempt_id: str, install_root: str | None) -> OperatorStep | None:
        """Uninstall an attempt, or recursively delete only a verified isolated root."""
        if install_root is None:
            return None
        try:
            timeout_s = self._step_timeout_s()
            uninstall_template = self._command("uninstall_command")
            allow_global = bool(self.cfg.get("kernel.allow_global_install", False))
            normalized_root = self._absolute_posix(install_root, "install_root")
        except (TypeError, ValueError) as exc:
            return self._refused(f"rollback configuration error: {exc}")

        if uninstall_template is not None:
            try:
                fields = self._template_fields(uninstall_template, _INSTALL_FIELDS, "uninstall_command")
                if not allow_global:
                    normalized_root = self._safe_isolated_path(normalized_root)
                package = self._packages.get((worktree, attempt_id))
                if "package" in fields and package is None:
                    raise ValueError("the discovered package is unavailable in this pipeline instance")
                command = self._render_template(
                    uninstall_template,
                    package=package,
                    install_root=normalized_root,
                    worktree=worktree,
                )
            except ValueError as exc:
                return self._refused(f"rollback refused: {exc}")
            return self._execute("rollback", command, worktree=worktree, timeout_s=timeout_s)

        # Recursive deletion is never allowed for a global installation, even if
        # allow_global_install was enabled: global installs require uninstall_command.
        try:
            requested_root = self._safe_isolated_path(normalized_root)
        except ValueError as exc:
            return self._refused(f"rollback refused: {exc}")

        verify_command = f"realpath -m -- {shlex.quote(requested_root)}"
        verified = self._execute("rollback-verify", verify_command, worktree=None, timeout_s=timeout_s)
        if verified.returncode != 0:
            return verified
        output_lines = [line.strip() for line in verified.stdout_tail.splitlines() if line.strip()]
        if len(output_lines) != 1:
            verified.returncode = 1
            verified.stderr_tail = "rollback refused: realpath did not return exactly one path"
            return verified
        try:
            resolved_root = self._safe_isolated_path(output_lines[0])
        except ValueError as exc:
            verified.returncode = 1
            verified.stderr_tail = f"rollback refused: resolved path is unsafe: {exc}"
            return verified

        remove_command = f"rm -rf -- {shlex.quote(resolved_root)}"
        return self._execute("rollback", remove_command, worktree=None, timeout_s=timeout_s)

    @staticmethod
    def _is_set(value: Any) -> bool:
        return value is not None and bool(str(value).strip())

    def _command(self, name: str) -> str | None:
        value = self.cfg.get(f"kernel.{name}")
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"kernel.{name} must be null or a non-empty command string")
        return value

    def _package_glob(self) -> str | None:
        value = self.cfg.get("kernel.package_glob")
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("kernel.package_glob must be null or a non-empty glob")
        return value

    def _step_timeout_s(self) -> float:
        try:
            timeout_s = float(self.cfg.get("kernel.step_timeout_s", 3600))
        except (TypeError, ValueError) as exc:
            raise ValueError("kernel.step_timeout_s must be a positive finite number") from exc
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("kernel.step_timeout_s must be a positive finite number")
        return timeout_s

    def _activation_env(self) -> dict[str, str]:
        value = self.cfg.get("kernel.activation_env", {})
        if not isinstance(value, dict):
            raise ValueError("kernel.activation_env must be a mapping")
        return {str(key): env_value(item) for key, item in value.items()}

    @property
    def _remote_root(self) -> str | None:
        value = getattr(self.executor, "remote_root", None)
        return str(value) if value else None

    def _default_install_root(self, attempt_id: str) -> str:
        if not attempt_id:
            raise ValueError("attempt_id must not be empty when install_root is omitted")
        if self._remote_root is None:
            raise ValueError("executor.remote_root is required when kernel.install_root is omitted")
        root = self._absolute_posix(self._remote_root, "executor.remote_root")
        return posixpath.join(root, "operator-env", attempt_id)

    @staticmethod
    def _absolute_posix(path: str, label: str) -> str:
        if not path.startswith("/"):
            raise ValueError(f"{label} must be an absolute POSIX path")
        normalized = posixpath.normpath(path)
        # POSIX gives paths beginning with exactly two slashes implementation-
        # defined semantics.  Ascend Linux treats them as ordinary root paths.
        if normalized.startswith("//"):
            normalized = normalized[1:]
        return normalized

    def _safe_isolated_path(self, path: str) -> str:
        candidate = self._absolute_posix(path, "install_root")
        if self._remote_root is None:
            raise ValueError("executor.remote_root is required for an isolated installation")
        root = self._absolute_posix(self._remote_root, "executor.remote_root")
        if root in _FORBIDDEN_ROOTS:
            raise ValueError(f"executor.remote_root {root!r} is not an isolated root")
        if candidate in _FORBIDDEN_ROOTS:
            raise ValueError(f"install_root {candidate!r} is a forbidden system path")
        if not candidate.startswith(root.rstrip("/") + "/"):
            raise ValueError(f"install_root {candidate!r} is not strictly below executor.remote_root {root!r}")
        return candidate

    @staticmethod
    def _template_fields(template: str | None, allowed: frozenset[str], label: str) -> frozenset[str]:
        if template is None:
            return frozenset()
        fields: set[str] = set()
        try:
            parsed = Formatter().parse(template)
            for _, field, format_spec, conversion in parsed:
                if field is None:
                    continue
                if field not in allowed or format_spec or conversion:
                    raise ValueError(f"kernel.{label} contains an unsupported placeholder: {field!r}")
                fields.add(field)
        except ValueError as exc:
            if str(exc).startswith("kernel."):
                raise
            raise ValueError(f"kernel.{label} is not a valid command template: {exc}") from exc
        return frozenset(fields)

    @staticmethod
    def _render_template(
        template: str,
        *,
        package: str | None,
        install_root: str,
        worktree: str,
    ) -> str:
        values = {
            "package": shlex.quote(package or ""),
            "install_root": shlex.quote(install_root),
            "worktree": shlex.quote(worktree),
        }
        return template.format(**values)

    @staticmethod
    def _discovery_command(worktree: str, package_glob: str) -> str:
        pattern = package_glob
        if pattern.startswith("./"):
            pattern = pattern[2:]
        if not pattern.startswith(("/", "*")):
            pattern = f"*/{pattern}"
        # find is rooted at the worktree, pipefail preserves traversal errors,
        # and head bounds the output after sort has selected the newest file.
        return (
            "set -o pipefail; "
            f"find {shlex.quote(worktree)} -type f -path {shlex.quote(pattern)} "
            "-printf '%T@ %p\\n' | sort -nr | head -n 1"
        )

    def _newest_package(self, stdout: str, worktree: str) -> str | None:
        root = self._absolute_posix(worktree, "worktree")
        candidates: list[tuple[float, str]] = []
        for line in stdout.splitlines():
            if not line.strip():
                continue
            timestamp_text, separator, path_text = line.partition(" ")
            if not separator or not path_text.strip():
                raise ValueError("malformed find output; expected '<mtime> <path>'")
            try:
                timestamp = float(timestamp_text)
            except ValueError as exc:
                raise ValueError("malformed find output timestamp") from exc
            if not math.isfinite(timestamp):
                raise ValueError("non-finite find output timestamp")
            candidate = self._absolute_posix(path_text.strip(), "discovered package")
            prefix = "/" if root == "/" else root.rstrip("/") + "/"
            if not candidate.startswith(prefix):
                raise ValueError(f"discovered package {candidate!r} is outside worktree {root!r}")
            candidates.append((timestamp, candidate))
        if not candidates:
            return None
        return max(candidates, key=lambda item: (item[0], item[1]))[1]

    def _execute(self, name: str, command: str, *, worktree: str | None, timeout_s: float) -> OperatorStep:
        started = time.monotonic()
        try:
            result: CommandResult = self.executor.run(
                command,
                cwd=worktree,
                env=None,
                timeout_s=timeout_s,
            )
        except ExecError as exc:
            return OperatorStep(
                name=name,
                command=command,
                returncode=127,
                duration_s=time.monotonic() - started,
                stdout_tail="",
                stderr_tail=str(exc)[-_TAIL_CHARS:],
            )
        return OperatorStep(
            name=name,
            command=command,
            returncode=int(result.returncode),
            duration_s=float(result.duration_s),
            stdout_tail=(result.stdout or "")[-_TAIL_CHARS:],
            stderr_tail=(result.stderr or "")[-_TAIL_CHARS:],
        )

    @staticmethod
    def _step_error(step: OperatorStep) -> str:
        detail = step.stderr_tail.strip() or step.stdout_tail.strip()
        message = f"{step.name} failed with return code {step.returncode}"
        return f"{message}: {detail}" if detail else message

    def _finish_run(
        self,
        local_workspace: Path,
        install_root: str | None,
        activation_env: dict[str, str],
        package: str | None,
        steps: list[OperatorStep],
        failing_step: OperatorStep,
    ) -> OperatorRun:
        return self._finish(
            local_workspace=local_workspace,
            ok=False,
            install_root=install_root,
            activation_env=activation_env,
            package=package,
            steps=steps,
            error=self._step_error(failing_step),
        )

    @staticmethod
    def _refused(message: str) -> OperatorStep:
        return OperatorStep(
            name="rollback",
            command="",
            returncode=1,
            duration_s=0.0,
            stdout_tail="",
            stderr_tail=message,
        )

    @staticmethod
    def _finish(
        *,
        local_workspace: Path,
        ok: bool,
        install_root: str | None,
        activation_env: dict[str, str],
        package: str | None,
        steps: list[OperatorStep],
        error: str | None,
    ) -> OperatorRun:
        report_path = Path(local_workspace) / "operator-run.json"
        payload = {
            "ok": ok,
            "steps": [asdict(step) for step in steps],
            "package": package,
            "install_root": install_root,
            "activation_env": activation_env,
            "error": error,
        }
        write_json_atomic(report_path, payload)
        return OperatorRun(
            ok=ok,
            install_root=install_root,
            activation_env=activation_env,
            package=package,
            steps=steps,
            artifacts=[str(report_path)],
            error=error,
        )
