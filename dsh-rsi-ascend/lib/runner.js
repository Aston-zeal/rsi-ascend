/**
 * Process execution for the DSH rsi-ascend plugin.
 *
 * Supports local CLI execution and SSH execution on a remote Ascend host. Remote
 * background jobs are started with setsid/nohup and carry a PID, exit-status file
 * and log file, so status and stop do not depend on keeping an SSH connection open.
 */

import { spawn } from 'node:child_process';
import { mkdtempSync, mkdirSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { resolve as resolveLocal, dirname as dirnameLocal } from 'node:path';
import { posix as posixPath } from 'node:path';

const OUTPUT_TAIL = 12000;
const JOB_OUTPUT_TAIL = 16000;

export function tail(text, limit = OUTPUT_TAIL) {
  const value = String(text ?? '');
  return value.length <= limit ? value : `… (${value.length - limit} earlier characters omitted)\n${value.slice(-limit)}`;
}

export function posixQuote(value) {
  const text = String(value ?? '');
  return `'${text.replaceAll("'", `'"'"'`)}'`;
}

export function resolveRemoteTarget(cwd, target) {
  const value = String(target ?? '').trim();
  if (!value) throw new Error('target must not be empty');
  if (value.startsWith('/')) return posixPath.normalize(value);
  return posixPath.resolve(cwd || '.', value);
}

function joinCommand(parts) {
  return parts.map(posixQuote).join(' ');
}

function resultFrom(command, code, stdout, stderr, extra = {}) {
  const output = `${stdout ?? ''}${stderr ? `\n${stderr}` : ''}`.trim();
  return {
    ok: code === 0,
    code,
    stdout: stdout ?? '',
    stderr: stderr ?? '',
    text: tail(output || `command exited with status ${code}`),
    command,
    ...extra,
  };
}

export function createRunner(options = {}) {
  const command = options.command || 'rsi-ascend';
  const argsPrefix = Array.isArray(options.argsPrefix) ? options.argsPrefix.map(String) : [];
  const cwd = options.cwd || process.cwd();
  const syncTimeoutMs = Number(options.syncTimeoutMs || 120000);
  const runTimeoutMs = Number(options.runTimeoutMs || 21600000);
  const remote = options.remote?.host
    ? {
        host: String(options.remote.host),
        user: options.remote.user ? String(options.remote.user) : null,
        port: Number(options.remote.port || 22),
        key: options.remote.key ? String(options.remote.key) : null,
        cwd: options.remote.cwd ? String(options.remote.cwd) : '.',
      }
    : null;
  const spawnImpl = options.spawnImpl || spawn;
  const jobs = new Map();
  let sequence = 0;

  function targetPath(target) {
    if (typeof target !== 'string' || !target.trim()) throw new Error('target is required');
    return remote ? resolveRemoteTarget(remote.cwd, target) : resolveLocal(cwd, target);
  }

  function cliParts(subcommand, args = []) {
    return [command, ...argsPrefix, subcommand, ...args.map(String)];
  }

  function sshArgv(script) {
    const destination = remote.user ? `${remote.user}@${remote.host}` : remote.host;
    const argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-p', String(remote.port)];
    if (remote.key) argv.push('-i', remote.key);
    argv.push(destination, '--', 'bash', '-lc', script);
    return argv;
  }

  function spawnSync(argv, timeoutMs, workingDirectory = cwd) {
    return new Promise((resolvePromise) => {
      const started = Date.now();
      let stdout = '';
      let stderr = '';
      let settled = false;
      let timer;
      const child = spawnImpl(argv[0], argv.slice(1), {
        cwd: workingDirectory,
        windowsHide: true,
        shell: false,
      });
      const finish = (code, extra = {}) => {
        if (settled) return;
        settled = true;
        if (timer) clearTimeout(timer);
        resolvePromise(resultFrom(joinCommand(argv), code, tail(stdout), tail(stderr), {
          durationMs: Date.now() - started,
          ...extra,
        }));
      };
      child.stdout?.on('data', (chunk) => { stdout += chunk.toString(); });
      child.stderr?.on('data', (chunk) => { stderr += chunk.toString(); });
      child.on('error', (error) => finish(127, { error: error.message }));
      child.on('close', (code) => finish(code ?? 0));
      timer = setTimeout(() => {
        try { child.kill('SIGTERM'); } catch {}
        finish(124, { timedOut: true });
      }, timeoutMs);
      if (typeof timer.unref === 'function') timer.unref();
    });
  }

  async function sync(args, { timeoutMs = syncTimeoutMs, workingDirectory = null } = {}) {
    const parts = cliParts(args[0], args.slice(1));
    const targetFlag = args.indexOf('--target');
    const outFlag = args.indexOf('--out');
    const target = targetFlag >= 0 ? targetPath(args[targetFlag + 1]) : null;
    const out = outFlag >= 0 ? targetPath(args[outFlag + 1]) : null;
    const inferred = target || out;
    const base = workingDirectory || (inferred ? (remote ? posixPath.dirname(inferred) : dirnameLocal(inferred)) : cwd);
    if (out && !remote) mkdirSync(base, { recursive: true });
    if (remote) {
      const script = out
        ? `mkdir -p ${posixQuote(base)} && cd ${posixQuote(base)} && ${joinCommand(parts)}`
        : `cd ${posixQuote(base)} && ${joinCommand(parts)}`;
      return spawnSync(sshArgv(script), timeoutMs, cwd);
    }
    return spawnSync(parts, timeoutMs, base);
  }

  function startLocal(target, fresh) {
    const existing = [...jobs.values()].find((job) => job.target === target && job.status === 'running');
    if (existing) return { ...existing, reused: true, text: `Reusing running job ${existing.job_id}` };
    sequence += 1;
    const jobId = `rsi-${Date.now()}-${sequence}`;
    const args = cliParts('run', ['--target', target, ...(fresh ? ['--fresh'] : [])]);
    const child = spawnImpl(args[0], args.slice(1), {
      cwd: dirnameLocal(target),
      detached: process.platform !== 'win32',
      windowsHide: true,
      shell: false,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    const job = {
      job_id: jobId,
      target,
      status: 'running',
      pid: child.pid,
      startedAt: new Date().toISOString(),
      endedAt: null,
      exitCode: null,
      stopRequested: false,
      stdout: '',
      stderr: '',
      mode: 'local',
    };
    jobs.set(jobId, job);
    child.stdout.on('data', (chunk) => { job.stdout = tail(job.stdout + chunk.toString(), JOB_OUTPUT_TAIL); });
    child.stderr.on('data', (chunk) => { job.stderr = tail(job.stderr + chunk.toString(), JOB_OUTPUT_TAIL); });
    child.on('error', (error) => {
      job.status = 'failed';
      job.error = error.message;
      job.endedAt = new Date().toISOString();
    });
    child.on('close', (code) => {
      job.exitCode = code;
      job.status = job.stopRequested ? 'stopped' : (code === 0 ? 'succeeded' : 'failed');
      if (job.stopRequested && code !== 0) job.exitCode = 143;
      job.endedAt = new Date().toISOString();
    });
    setTimeout(() => {
      if (job.status === 'running') void stop(jobId);
    }, runTimeoutMs).unref?.();
    return {
      ok: true,
      job_id: jobId,
      target,
      status: 'running',
      mode: 'local',
      pid: child.pid,
      text: `Started local tuning job ${jobId} for ${target}. Job state is in memory; unloading the plugin stops it.`,
    };
  }

  async function startRemote(target, fresh) {
    const existing = [...jobs.values()].find((job) => job.target === target && job.status === 'running');
    if (existing) return { ...existing, reused: true, text: `Reusing running job ${existing.job_id}` };
    sequence += 1;
    const jobId = `rsi-${Date.now()}-${sequence}`;
    const stateDir = posixPath.join(remote.cwd, '.rsi-ascend', 'jobs');
    const logPath = posixPath.join(stateDir, `${jobId}.log`);
    const exitPath = posixPath.join(stateDir, `${jobId}.exit`);
    const cli = joinCommand(cliParts('run', ['--target', target, ...(fresh ? ['--fresh'] : [])]));
    const inner = `${cli}; code=$?; printf '%s\\n' "$code" > ${posixQuote(exitPath)}; exit "$code"`;
    const script = `cd ${posixQuote(posixPath.dirname(target))} && mkdir -p ${posixQuote(stateDir)} && ` +
      `setsid nohup bash -lc ${posixQuote(inner)} > ${posixQuote(logPath)} 2>&1 < /dev/null & echo $!`;
    const started = await spawnSync(sshArgv(script), 30000);
    if (!started.ok) return { ...started, text: `Could not start remote tuning job: ${started.text}` };
    const pid = Number(started.stdout.trim().split(/\s+/).at(-1));
    if (!Number.isInteger(pid) || pid <= 0) {
      return { ok: false, code: 1, text: `Remote launcher did not return a PID: ${started.text}` };
    }
    const job = {
      job_id: jobId,
      target,
      status: 'running',
      pid,
      remotePid: pid,
      stopRequested: false,
      logPath,
      exitPath,
      startedAt: new Date().toISOString(),
      endedAt: null,
      exitCode: null,
      mode: 'ssh',
    };
    jobs.set(jobId, job);
    setTimeout(() => {
      const current = jobs.get(jobId);
      if (current?.status === 'running') void stop(jobId);
    }, runTimeoutMs).unref?.();
    return {
      ok: true,
      job_id: jobId,
      target,
      status: 'running',
      mode: 'ssh',
      pid,
      log_path: logPath,
      text: `Started remote tuning job ${jobId} for ${target} (pid ${pid}). Job state is in memory; unloading the plugin stops it.`,
    };
  }

  async function start(targetArg, { fresh = false } = {}) {
    const target = targetPath(targetArg);
    return remote ? startRemote(target, fresh) : startLocal(target, fresh);
  }

  async function statusRemote(job) {
    const script = `if kill -0 ${job.remotePid} 2>/dev/null; then echo RSI_ALIVE=1; else echo RSI_ALIVE=0; fi; ` +
      `if [ -f ${posixQuote(job.exitPath)} ]; then echo RSI_EXIT_BEGIN; cat ${posixQuote(job.exitPath)}; echo RSI_EXIT_END; fi; ` +
      `if [ -f ${posixQuote(job.logPath)} ]; then tail -c ${JOB_OUTPUT_TAIL} ${posixQuote(job.logPath)}; fi`;
    const result = await spawnSync(sshArgv(script), 30000);
    if (!result.ok) {
      return {
        ...result,
        job_id: job.job_id,
        target: job.target,
        status: 'unknown',
        mode: 'ssh',
        text: `Could not read remote job ${job.job_id}: ${result.text}`,
      };
    }
    const alive = /RSI_ALIVE=1/.test(result.stdout);
    const exitMatch = result.stdout.match(/RSI_EXIT_BEGIN\s*\n?\s*(\d+)\s*\n?\s*RSI_EXIT_END/);
    if (job.stopRequested) {
      job.status = 'stopped';
      job.exitCode = 143;
      job.endedAt = job.endedAt || new Date().toISOString();
    } else if (exitMatch) {
      job.exitCode = Number(exitMatch[1]);
      job.status = job.exitCode === 0 ? 'succeeded' : 'failed';
      job.endedAt = job.endedAt || new Date().toISOString();
    } else if (!alive && job.status === 'running') {
      job.status = 'unknown';
      job.endedAt = job.endedAt || new Date().toISOString();
    }
    const output = result.stdout.replace(/RSI_ALIVE=\d\n?/g, '').replace(/RSI_EXIT_BEGIN[\s\S]*?RSI_EXIT_END\n?/g, '').trim();
    return {
      ok: true,
      job_id: job.job_id,
      target: job.target,
      status: job.status,
      pid: job.remotePid,
      mode: 'ssh',
      startedAt: job.startedAt,
      endedAt: job.endedAt,
      exitCode: job.exitCode,
      log_path: job.logPath,
      text: tail(`job ${job.job_id}: ${job.status}; target ${job.target}; mode ssh\n` + (output || `pid ${job.remotePid}`)),
    };
  }

  async function status(jobId) {
    const job = jobs.get(jobId);
    if (!job) return { ok: false, text: `Unknown job_id: ${jobId}` };
    if (job.mode === 'ssh') return statusRemote(job);
    return {
      ok: true,
      job_id: job.job_id,
      target: job.target,
      status: job.status,
      pid: job.pid,
      mode: 'local',
      startedAt: job.startedAt,
      endedAt: job.endedAt,
      exitCode: job.exitCode,
      text: tail(`job ${job.job_id}: ${job.status}; target ${job.target}; mode local\n` + (`${job.stdout}${job.stderr ? `\n${job.stderr}` : ''}`.trim() || `pid ${job.pid}`)),
    };
  }

  async function stopLocal(job) {
    if (job.status !== 'running') return status(job.job_id);
    job.stopRequested = true;
    if (process.platform === 'win32') {
      const result = await spawnSync(['taskkill', '/PID', String(job.pid), '/T', '/F'], 15000);
      if (!result.ok) {
        job.stopRequested = false;
        return { ...result, ok: false, job_id: job.job_id, status: 'running', text: `Could not stop local job ${job.job_id}: ${result.text}` };
      }
    } else {
      try {
        process.kill(-job.pid, 'SIGTERM');
      } catch (error) {
        if (error?.code !== 'ESRCH') {
          job.stopRequested = false;
          return { ok: false, job_id: job.job_id, status: 'running', text: `Could not stop local job ${job.job_id}: ${error.message}` };
        }
      }
      await new Promise((resolvePromise) => setTimeout(resolvePromise, 2000));
      try { process.kill(-job.pid, 'SIGKILL'); } catch {}
    }
    job.status = 'stopped';
    job.exitCode = 143;
    job.endedAt = new Date().toISOString();
    return status(job.job_id);
  }

  async function stopRemote(job) {
    const script = `kill -TERM -- -${job.remotePid} 2>/dev/null || kill -TERM ${job.remotePid} 2>/dev/null; ` +
      `sleep 2; kill -KILL -- -${job.remotePid} 2>/dev/null || true; ` +
      `if [ ! -f ${posixQuote(job.exitPath)} ]; then printf '143\\n' > ${posixQuote(job.exitPath)}; fi`;
    const result = await spawnSync(sshArgv(script), 30000);
    if (!result.ok) {
      return {
        ...result,
        ok: false,
        job_id: job.job_id,
        target: job.target,
        status: 'running',
        mode: 'ssh',
        pid: job.remotePid,
        text: `Could not stop remote job ${job.job_id}: ${result.text}`,
      };
    }
    job.stopRequested = true;
    job.status = 'stopped';
    job.exitCode = 143;
    job.endedAt = new Date().toISOString();
    return {
      ok: result.code === 0,
      job_id: job.job_id,
      target: job.target,
      status: 'stopped',
      mode: 'ssh',
      pid: job.remotePid,
      text: result.code === 0 ? `Stopped remote job ${job.job_id}` : result.text,
    };
  }

  async function stop(jobId) {
    const job = jobs.get(jobId);
    if (!job) return { ok: false, text: `Unknown job_id: ${jobId}` };
    return job.mode === 'ssh' ? stopRemote(job) : stopLocal(job);
  }

  async function demo() {
    sequence += 1;
    const base = remote ? posixPath.join(remote.cwd, `rsi-ascend-demo-${Date.now()}-${sequence}`) : mkdtempSync(`${tmpdir()}/rsi-ascend-demo-`);
    const target = remote ? posixPath.join(base, 'target.mock.yaml') : resolveLocal(base, 'target.mock.yaml');
    const init = await sync(['init', '--mock', '--out', target], { timeoutMs: syncTimeoutMs });
    if (!init.ok) return { ...init, demo_dir: base };
    const run = await sync(['run', '--target', target], { timeoutMs: Math.max(syncTimeoutMs, 180000), workingDirectory: base });
    const reportPath = remote ? posixPath.join(base, 'runs/mock-demo/report.md') : resolveLocal(base, 'runs/mock-demo/report.md');
    return {
      ...run,
      demo_dir: base,
      ...(run.ok && (remote || existsSync(reportPath)) ? { report_path: reportPath } : {}),
      text: `${init.text}\n${run.text}`,
    };
  }

  function listJobs() {
    return [...jobs.values()].map((job) => ({
      job_id: job.job_id,
      target: job.target,
      status: job.status,
      mode: job.mode,
      pid: job.pid,
      startedAt: job.startedAt,
      endedAt: job.endedAt,
    }));
  }

  async function dispose() {
    await Promise.all([...jobs.values()].filter((job) => job.status === 'running').map((job) => stop(job.job_id)));
  }

  return { sync, start, status, stop, demo, listJobs, dispose, resolveTarget: targetPath, remote, command, argsPrefix, cwd };
}
