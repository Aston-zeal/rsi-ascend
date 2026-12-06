import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import test from 'node:test';

import { createRunner, posixQuote, resolveRemoteTarget, tail } from '../lib/runner.js';

function fakeSpawn(handler) {
  return (command, args, options) => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.pid = 4242;
    child.kill = () => true;
    process.nextTick(() => handler(child, command, args, options));
    return child;
  };
}

function close(child, code = 0) {
  child.emit('close', code);
}

test('path and output helpers are bounded and POSIX-safe', () => {
  assert.equal(posixQuote("a'b"), `'a'"'"'b'`);
  assert.equal(resolveRemoteTarget('/work/rsi', 'target.yaml'), '/work/rsi/target.yaml');
  assert.equal(resolveRemoteTarget('/work/rsi', '/tmp/target.yaml'), '/tmp/target.yaml');
  assert.ok(tail('x'.repeat(20000)).length < 20000);
});

test('local sync returns command output', async () => {
  const runner = createRunner({
    command: 'rsi-ascend',
    spawnImpl: fakeSpawn((child, command, args) => {
      assert.equal(command, 'rsi-ascend');
      assert.deepEqual(args.slice(0, 2), ['check', '--target']);
      child.stdout.emit('data', 'target file: ok');
      close(child, 0);
    }),
  });
  const result = await runner.sync(['check', '--target', 'target.yaml']);
  assert.equal(result.ok, true);
  assert.match(result.text, /target file: ok/);
});

test('remote start, status and stop use an SSH process group and log files', async () => {
  const scripts = [];
  const runner = createRunner({
    command: 'rsi-ascend',
    remote: { host: 'ascend.example', user: 'ascend', cwd: '/work/rsi' },
    spawnImpl: fakeSpawn((child, command, args) => {
      assert.equal(command, 'ssh');
      assert.ok(args.includes('ascend@ascend.example'));
      const script = args.at(-1);
      scripts.push(script);
      if (script.includes('setsid nohup')) {
        child.stdout.emit('data', '4242\n');
      } else if (script.includes('kill -0 4242')) {
        child.stdout.emit('data', 'RSI_ALIVE=1\nmock tuning output\n');
      }
      close(child, 0);
    }),
  });
  const started = await runner.start('/work/rsi/target.yaml');
  assert.equal(started.ok, true);
  assert.equal(started.status, 'running');
  assert.equal(started.mode, 'ssh');
  assert.equal(started.pid, 4242);
  assert.ok(started.log_path.includes('.rsi-ascend/jobs/'));
  const running = await runner.status(started.job_id);
  assert.equal(running.status, 'running');
  assert.match(running.text, /mock tuning output/);
  const stopped = await runner.stop(started.job_id);
  assert.equal(stopped.status, 'stopped');
  assert.ok(scripts.some((script) => script.includes('kill -TERM -- -4242')));
  assert.ok(scripts.some((script) => script.includes('target.yaml')));
});

test('remote demo creates a unique target and report path', async () => {
  const runner = createRunner({
    remote: { host: 'ascend.example', cwd: '/tmp' },
    spawnImpl: fakeSpawn((child, _command, args) => {
      const script = args.at(-1);
      child.stdout.emit('data', script.includes(' init ') ? 'wrote target' : 'demo complete');
      close(child, 0);
    }),
  });
  const result = await runner.demo();
  assert.equal(result.ok, true);
  assert.ok(result.report_path.startsWith('/tmp/rsi-ascend-demo-'));
  assert.ok(result.report_path.endsWith('/runs/mock-demo/report.md'));
});

test('local background run can be stopped during disposal', async () => {
  const runner = createRunner({
    command: 'rsi-ascend',
    spawnImpl: fakeSpawn((child, command) => {
      if (command === 'taskkill') close(child, 0);
      // Otherwise deliberately leave the child running; dispose must stop it.
    }),
  });
  const started = await runner.start('target.yaml');
  assert.equal(started.status, 'running');
  await runner.dispose();
  const stopped = await runner.status(started.job_id);
  assert.equal(stopped.status, 'stopped');
});

test('unknown jobs fail without throwing', async () => {
  const runner = createRunner({ spawnImpl: fakeSpawn(() => {}) });
  assert.equal((await runner.status('missing')).ok, false);
  assert.equal((await runner.stop('missing')).ok, false);
});

test('target commands run from the target file directory', async () => {
  const runner = createRunner({
    remote: { host: 'ascend.example', cwd: '/tmp' },
    spawnImpl: fakeSpawn((child, _command, args) => {
      assert.ok(args.at(-1).startsWith("cd '/work/rsi' && "));
      close(child, 0);
    }),
  });
  const result = await runner.sync(['status', '--target', '/work/rsi/target.yaml']);
  assert.equal(result.ok, true);
});

test('remote init --out creates and uses the remote output directory', async () => {
  const runner = createRunner({
    remote: { host: 'ascend.example', cwd: '/tmp' },
    spawnImpl: fakeSpawn((child, _command, args) => {
      assert.ok(args.at(-1).startsWith("mkdir -p '/work/rsi/new' && cd '/work/rsi/new' && "));
      close(child, 0);
    }),
  });
  assert.equal((await runner.sync(['init', '--out', '/work/rsi/new/target.yaml'])).ok, true);
});

test('remote stop failure is not reported as stopped', async () => {
  const runner = createRunner({
    remote: { host: 'ascend.example', cwd: '/tmp' },
    spawnImpl: fakeSpawn((child, _command, args) => {
      const script = args.at(-1);
      if (script.includes('setsid nohup')) child.stdout.emit('data', '4242\n');
      close(child, script.includes('kill -TERM') ? 255 : 0);
    }),
  });
  const started = await runner.start('/work/target.yaml');
  const stopped = await runner.stop(started.job_id);
  assert.equal(stopped.ok, false);
  assert.equal(stopped.status, 'running');
  assert.match(stopped.text, /Could not stop remote job/);
});

test('a requested stop stays stopped when the process later closes nonzero', async () => {
  let runningChild;
  const runner = createRunner({
    spawnImpl: fakeSpawn((child, command) => {
      if (command === 'taskkill') close(child, 0);
      else runningChild = child;
    }),
  });
  const started = await runner.start('target.yaml');
  assert.equal((await runner.stop(started.job_id)).status, 'stopped');
  runningChild.emit('close', 1);
  assert.equal((await runner.status(started.job_id)).status, 'stopped');
});

test('failed demo runs do not invent a report path', async () => {
  const runner = createRunner({
    remote: { host: 'ascend.example', cwd: '/tmp' },
    spawnImpl: fakeSpawn((child, _command, args) => {
      close(child, args.at(-1).includes("'run'") ? 1 : 0);
    }),
  });
  const result = await runner.demo();
  assert.equal(result.ok, false);
  assert.equal('report_path' in result, false);
});
