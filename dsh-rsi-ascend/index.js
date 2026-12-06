// dsh-rsi-ascend: chat tools for driving the standalone rsi-ascend CLI locally or over SSH.
import { createRequire } from 'node:module';
import { createRunner } from './lib/runner.js';

// Linked bundles can live outside the profile's node_modules. Resolve the DSH
// SDK from the running host's entry point rather than from this package's directory.
const sdkAnchors = [process.env.DSH_INSTALL_DIR, process.argv[1]].filter(Boolean);
let defineTool;
let sdkImportError;
for (const anchor of sdkAnchors) {
  try {
    ({ defineTool } = createRequire(anchor)('@deepseek-ai/dsh-tools'));
    break;
  } catch (error) {
    sdkImportError = error;
  }
}
if (!defineTool) {
  throw new Error(`dsh-rsi-ascend: cannot resolve @deepseek-ai/dsh-tools from the DSH host: ${sdkImportError?.message || 'unknown error'}`);
}

const name = 'rsi-ascend';
const inject = ['tools'];

const OUTPUT = {
  schema: {
    type: 'object',
    additionalProperties: true,
    properties: {
      ok: { type: 'boolean', description: 'Whether the operation completed successfully.' },
      text: { type: 'string', description: 'Concise output or an error explanation.' },
    },
  },
  render: (_args, value) => [{ type: 'text', text: value.text }],
};

function normalize(result) {
  const value = result && typeof result === 'object' ? result : { text: String(result) };
  const ok = value.ok ?? (value.code === 0 || value.status === 'running' || value.status === 'succeeded');
  return { ...value, ok, text: value.text || (ok ? 'Done.' : 'Operation failed.') };
}

function card(kind, title, rawInput) {
  return { card: 'generic', kind, title, rawInput };
}

function apply(ctx, userConfig = {}) {
  const runner = createRunner(userConfig);
  const tools = [
    defineTool({
      name: 'rsi_ascend_demo',
      description:
        'Run an isolated offline rsi-ascend demo in a new temporary directory. No NPU, model, CANNBot, or agent CLI is used. ' +
        'Returns the demo output and report path. This is the safe first check after installing the plugin.',
      parameters: {},
      output: OUTPUT,
      timeoutMs: 240000,
      isConcurrencySafe: () => true,
      execute: async () => normalize(await runner.demo()),
      presentCall: () => card('play', 'Run RSI Ascend offline demo', ''),
    }),
    defineTool({
      name: 'rsi_ascend_init',
      description: 'Write an rsi-ascend target file. Relative paths resolve against the configured working directory, locally or on the remote host.',
      parameters: {
        out: { type: 'string', required: true, description: 'Target file to write, for example /work/target.serving-only.yaml.' },
        mock: { type: 'boolean', description: 'Write the offline mock target instead of the real-host template. Defaults to false.' },
        force: { type: 'boolean', description: 'Overwrite an existing file. Defaults to false.' },
      },
      output: OUTPUT,
      timeoutMs: 120000,
      isConcurrencySafe: () => true,
      execute: async (args) => normalize(await runner.sync([
        'init', '--out', runner.resolveTarget(args.out), ...(args.mock ? ['--mock'] : []), ...(args.force ? ['--force'] : []),
      ])),
      presentCall: (args) => card('write', `Write RSI target ${args.out}`, runner.resolveTarget(args.out)),
    }),
    defineTool({
      name: 'rsi_ascend_check',
      description: 'Validate an rsi-ascend target file, and unless config_only is set also check the agent backend and host environment.',
      parameters: {
        target: { type: 'string', required: true, description: 'Target YAML or JSON file, local or remote according to plugin configuration.' },
        config_only: { type: 'boolean', description: 'Validate only the target contents without probing the agent or NPU host.' },
      },
      output: OUTPUT,
      timeoutMs: 180000,
      isConcurrencySafe: () => true,
      execute: async (args) => normalize(await runner.sync([
        'check', '--target', runner.resolveTarget(args.target), ...(args.config_only ? ['--config-only'] : []),
      ])),
      presentCall: (args) => card('search', `Check RSI target ${args.target}`, runner.resolveTarget(args.target)),
    }),
    defineTool({
      name: 'rsi_ascend_run',
      description:
        'Start or resume an rsi-ascend tuning session in the background and return a job_id for status and stop. ' +
        'Review the target first: real tuning can start an inference server and consume NPUs. With the plugin\'s ' +
        'remote.host setting, the CLI and all measurements run remotely. With only executor.kind=ssh in the target, ' +
        'the CLI and analysis stay local and the Ascend host only executes changes and validation.',
      parameters: {
        target: { type: 'string', required: true, description: 'Reviewed target file to run or resume.' },
        fresh: { type: 'boolean', description: 'Refuse to resume an existing session in the target work_dir. Defaults to false.' },
      },
      output: OUTPUT,
      timeoutMs: 60000,
      isConcurrencySafe: () => false,
      execute: async (args) => normalize(await runner.start(args.target, { fresh: Boolean(args.fresh) })),
      presentCall: (args) => card('play', `Start RSI tuning ${args.target}`, runner.resolveTarget(args.target)),
    }),
    defineTool({
      name: 'rsi_ascend_status',
      description: 'Read one background tuning job, including its output tail, or query the saved session state of a target without a job_id.',
      parameters: {
        job_id: { type: 'string', description: 'Background job id returned by rsi_ascend_run.' },
        target: { type: 'string', description: 'Target file to query when no job_id is supplied.' },
      },
      output: OUTPUT,
      timeoutMs: 90000,
      isConcurrencySafe: () => true,
      execute: async (args) => {
        if (args.job_id) return normalize(await runner.status(args.job_id));
        if (args.target) return normalize(await runner.sync(['status', '--target', runner.resolveTarget(args.target)]));
        return normalize({ ok: false, text: 'Provide job_id for a background job or target for saved session state.' });
      },
      presentCall: (args) => card('read', `Read RSI tuning status ${args.job_id || args.target}`, args.job_id || args.target || ''),
    }),
    defineTool({
      name: 'rsi_ascend_stop',
      description: 'Stop a running tuning job and its local or remote process group. The session state remains on disk for inspection or a later resume.',
      parameters: {
        job_id: { type: 'string', required: true, description: 'Background job id returned by rsi_ascend_run.' },
      },
      output: OUTPUT,
      timeoutMs: 60000,
      isConcurrencySafe: () => false,
      execute: async (args) => normalize(await runner.stop(args.job_id)),
      presentCall: (args) => card('stop', `Stop RSI tuning job ${args.job_id}`, args.job_id),
    }),
    defineTool({
      name: 'rsi_ascend_visualize',
      description: 'Generate a self-contained interactive HTML report from a recorded rsi-ascend session, including metric history, phase timeline, attempt outcomes, accepted stack, kernel heads and log evidence.',
      parameters: {
        target: { type: 'string', required: true, description: 'Target file whose session should be visualized.' },
        out: { type: 'string', description: 'Optional output HTML path; defaults to tuning-report.html in the session work_dir.' },
        png: { type: 'boolean', description: 'Also render tuning-metrics.png with TTFT/TPOT/QPS charts for direct display.' },
      },
      output: OUTPUT,
      timeoutMs: 120000,
      isConcurrencySafe: () => true,
      execute: async (args) => normalize(await runner.sync([
        'visualize', '--target', runner.resolveTarget(args.target), ...(args.out ? ['--out', runner.resolveTarget(args.out)] : []), ...(args.png ? ['--png'] : []),
      ])),
      presentCall: (args) => card('report', `Visualize RSI session ${args.target}`, runner.resolveTarget(args.target)),
    }),
    defineTool({
      name: 'rsi_ascend_report',
      description: 'Regenerate report.md and summary.json for an rsi-ascend target and return the measured summary and report paths.',
      parameters: {
        target: { type: 'string', required: true, description: 'Target file whose session report should be regenerated.' },
      },
      output: OUTPUT,
      timeoutMs: 120000,
      isConcurrencySafe: () => true,
      execute: async (args) => normalize(await runner.sync(['report', '--target', runner.resolveTarget(args.target)])),
      presentCall: (args) => card('report', `Generate RSI report ${args.target}`, runner.resolveTarget(args.target)),
    }),
  ];

  ctx.effect(() => {
    const disposers = tools.map((tool) => ctx.tools.register(tool));
    return () => {
      for (const dispose of disposers.reverse()) dispose();
      void runner.dispose();
    };
  }, 'dsh-rsi-ascend.tools');
}

export { apply, inject, name };
