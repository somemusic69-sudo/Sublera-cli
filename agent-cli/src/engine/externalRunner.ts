import { spawn, type ChildProcess } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { createWriteStream, type WriteStream } from 'node:fs';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { logsDir } from '../config.js';
import type { Logger } from '../logger.js';
import { killTree, sleep } from '../util/exec.js';
import type { LlamaProps, RunnerStatus } from './llamaRunner.js';

export type ParsedWrapCommand = {
  binary: string;
  args: string[];
  url: string;
  boundWildcard: boolean;
  apiKey: string | null;
  modelFile: string | null;
  modelName: string | null;
  context: number | null;
  slots: number | null;
};

export type ExternalInfo = {
  url: string;
  modelId: string | null;
  modelPath: string | null;
  context: number | null;
  slots: number | null;
  props: LlamaProps | null;
};

export type ExternalRunnerOptions = {
  url: string;
  apiKey?: string | null;
  wrapCommand?: string[] | null;
  logger?: Logger;
  logFile?: string;
  healthTimeoutMs?: number;
  fetchImpl?: typeof fetch;
  onLog?: (line: string) => void;
};

function readFlagValue(args: string[], names: string[]): string | null {
  for (let i = 0; i < args.length; i++) {
    const arg = args[i]!;
    for (const name of names) {
      if (arg === name) {
        const next = args[i + 1];
        if (next != null && !next.startsWith('-')) return next;
      } else if (arg.startsWith(`${name}=`)) {
        return arg.slice(name.length + 1);
      }
    }
  }
  return null;
}

/** Normalizes an upstream base URL (strips trailing slashes and `/v1` if pasted). */
export function normalizeUpstreamUrl(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) throw new Error('Upstream URL is required (for example http://127.0.0.1:8080)');
  let parsed: URL;
  try {
    parsed = new URL(/^[a-z]+:\/\//i.test(trimmed) ? trimmed : `http://${trimmed}`);
  } catch {
    throw new Error(`Invalid upstream URL: "${raw}"`);
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Upstream URL must use http:// or https:// (got ${parsed.protocol})`);
  }
  const cleanPath = parsed.pathname.replace(/\/+$/, '').replace(/\/v1$/i, '');
  return `${parsed.origin}${cleanPath}`;
}

/** Extracts local connection details and flags from a wrapped engine command (`sublera wrap -- ./llama-server ...`). */
export function parseWrappedCommand(command: string[], overrides: { url?: string; apiKey?: string | null } = {}): ParsedWrapCommand {
  if (!command.length || !command[0]?.trim()) {
    throw new Error('Provide a command after "--", for example: sublera wrap -- ./llama-server -m model.gguf --port 8080');
  }
  const [binary, ...args] = command as [string, ...string[]];
  const rawHost = readFlagValue(args, ['--host', '-H']) || '127.0.0.1';
  const rawPort = readFlagValue(args, ['--port', '-p']);
  const port = rawPort && /^\d+$/.test(rawPort) ? Number(rawPort) : 8080;
  const boundWildcard = rawHost === '0.0.0.0' || rawHost === '::' || rawHost === '::0' || rawHost === '[::]';
  const connectHost = boundWildcard ? '127.0.0.1' : rawHost.includes(':') && !rawHost.startsWith('[') ? `[${rawHost}]` : rawHost;
  const url = overrides.url ? normalizeUpstreamUrl(overrides.url) : `http://${connectHost}:${port}`;
  const apiKey = overrides.apiKey ?? readFlagValue(args, ['--api-key', '--api_key']);
  const modelArg = readFlagValue(args, ['-m', '--model', '--model-path']);
  const modelFile = modelArg && /\.gguf$/i.test(modelArg) ? modelArg : null;
  const modelName = readFlagValue(args, ['--alias', '--served-model-name']) ?? (modelArg && !modelFile ? modelArg : null);
  const rawCtx = readFlagValue(args, ['-c', '--ctx-size', '--max-model-len']);
  const rawSlots = readFlagValue(args, ['-np', '--parallel', '--max-num-seqs']);
  const slots = rawSlots && /^\d+$/.test(rawSlots) && Number(rawSlots) > 0 ? Number(rawSlots) : null;
  const totalCtx = rawCtx && /^\d+$/.test(rawCtx) && Number(rawCtx) > 0 ? Number(rawCtx) : null;
  const context = totalCtx != null ? Math.max(256, Math.floor(totalCtx / Math.max(1, slots ?? 1))) : null;
  return { binary, args, url, boundWildcard, apiKey, modelFile, modelName, context, slots };
}

/**
 * Bridges Sublera to a host-managed OpenAI-compatible inference server (custom llama.cpp / llama-mtp /
 * ik_llama.cpp / vLLM / SGLang). In `connect` mode the process is already running and is left untouched
 * on stop; in `wrap` mode the command is spawned with all user flags intact and stopped cleanly on exit.
 */
export class ExternalRunner extends EventEmitter {
  private readonly options: ExternalRunnerOptions;
  private readonly logger?: Logger;
  private readonly fetchImpl: typeof fetch;
  private child: ChildProcess | null = null;
  private logStream: WriteStream | null = null;
  private _status: RunnerStatus = 'stopped';
  private _url: string;
  private _pid: number | null = null;
  private _info: ExternalInfo | null = null;
  private stopping = false;

  constructor(options: ExternalRunnerOptions) {
    super();
    this.options = options;
    this.logger = options.logger;
    this.fetchImpl = options.fetchImpl ?? fetch;
    this._url = normalizeUpstreamUrl(options.url);
  }

  get status(): RunnerStatus { return this._status; }
  get url(): string { return this._url; }
  get apiKey(): string | null { return this.options.apiKey?.trim() || null; }
  get pid(): number | null { return this._pid; }
  get info(): ExternalInfo | null { return this._info; }
  get isWrapped(): boolean { return Boolean(this.options.wrapCommand?.length); }

  private setStatus(status: RunnerStatus): void {
    if (this._status === status) return;
    this._status = status;
    this.emit('status', status);
  }

  private authHeaders(): Record<string, string> {
    return this.apiKey ? { authorization: `Bearer ${this.apiKey}` } : {};
  }

  async start(): Promise<ExternalInfo> {
    if (this._status === 'ready' && this._info) return this._info;
    this.stopping = false;
    this.setStatus('starting');

    if (this.options.wrapCommand?.length) {
      const [binary, ...args] = this.options.wrapCommand as [string, ...string[]];
      this.logger?.info('Launching wrapped inference server', { binary, url: this._url });
      await mkdir(logsDir(), { recursive: true }).catch(() => undefined);
      if (this.stopping) throw new Error('Wrapped server start was cancelled');
      const logFile = this.options.logFile ?? join(logsDir(), 'wrapped-server.log');
      this.logStream?.end();
      this.logStream = createWriteStream(logFile, { flags: 'a' });
      const child = spawn(binary, args, {
        env: process.env,
        windowsHide: true,
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      this.child = child;
      this._pid = child.pid ?? null;
      const recentLogs: string[] = [];
      const handleLine = (line: string, record = true) => {
        if (record) {
          recentLogs.push(line);
          if (recentLogs.length > 6) recentLogs.shift();
        }
        this.options.onLog?.(line);
        this.logStream?.write(`${new Date().toISOString()} ${line}\n`);
      };
      child.stdout?.on('data', (chunk: Buffer) => {
        for (const line of chunk.toString('utf8').split(/\r?\n/)) if (line.trim()) handleLine(line);
      });
      child.stderr?.on('data', (chunk: Buffer) => {
        for (const line of chunk.toString('utf8').split(/\r?\n/)) if (line.trim()) handleLine(line);
      });
      let ready = false;
      child.once('error', (error) => {
        handleLine(`spawn error: ${error.message}`);
        this.setStatus('failed');
        this.emit('fatal', error);
      });
      child.once('exit', (code, signal) => {
        const wasStopping = this.stopping;
        this.child = null;
        this._pid = null;
        if (wasStopping) {
          this.setStatus('stopped');
          return;
        }
        handleLine(`wrapped server exited (${code ?? signal ?? 'unknown'})`, false);
        if (!ready) return;
        this.setStatus('failed');
        this.emit('fatal', new Error(`Wrapped inference server exited unexpectedly (${code ?? signal ?? 'unknown'})`));
      });
      try {
        const info = await this.waitForReady(child, recentLogs, logFile);
        ready = true;
        this._info = info;
        this.setStatus('ready');
        this.emit('ready', info);
        return info;
      } catch (error) {
        this.setStatus(this.stopping ? 'stopped' : 'failed');
        child.removeAllListeners('exit');
        this.child = null;
        this._pid = null;
        await killTree(child);
        throw error;
      }
    }

    // Connect mode: verify an already-running local/upstream server is reachable.
    try {
      const info = await this.waitForReady(null);
      this._info = info;
      this.setStatus('ready');
      this.emit('ready', info);
      return info;
    } catch (error) {
      this.setStatus(this.stopping ? 'stopped' : 'failed');
      throw error;
    }
  }

  private async waitForReady(child: ChildProcess | null, recentLogs: string[] = [], logFile?: string): Promise<ExternalInfo> {
    const timeoutMs = this.options.healthTimeoutMs ?? (child ? 300_000 : 15_000);
    const started = Date.now();
    let lastError = '';
    while (Date.now() - started < timeoutMs) {
      if (this.stopping) throw new Error('Upstream server startup was cancelled');
      if (child && (child.exitCode != null || !this.child)) {
        await sleep(50);
        const tail = recentLogs.length ? `\n${recentLogs.map((l) => `  ${l}`).join('\n')}` : '';
        const logHint = logFile ? `\nFull log: ${logFile}` : '';
        throw new Error(`Wrapped server exited during startup (${child.exitCode ?? 'signal'})${tail}${logHint}`);
      }
      try {
        const probe = await this.probeOnce();
        if (probe) return probe;
      } catch (error) {
        lastError = error instanceof Error ? error.message : String(error);
      }
      await sleep(500);
    }
    throw new Error(`Upstream server at ${this._url} was not ready within ${Math.round(timeoutMs / 1000)}s${lastError ? ` (${lastError})` : ''}`);
  }

  /** Probes `/health`, `/props`, and `/v1/models` to verify readiness and extract context, slots, and model id. */
  async probeOnce(): Promise<ExternalInfo | null> {
    const headers = this.authHeaders();
    const health = await this.fetchImpl(`${this._url}/health`, { headers, signal: AbortSignal.timeout(2_500) }).catch(() => null);
    let modelsOk = false;
    let firstModelId: string | null = null;
    const modelsRes = await this.fetchImpl(`${this._url}/v1/models`, { headers, signal: AbortSignal.timeout(2_500) }).catch(() => null);
    if (modelsRes?.status === 401 || modelsRes?.status === 403 || health?.status === 401 || health?.status === 403) {
      throw new Error('Upstream server rejected authentication (401/403). Pass --upstream-key <api-key>.');
    }
    if (modelsRes?.ok) {
      modelsOk = true;
      const body = await modelsRes.json().catch(() => null) as { data?: Array<{ id?: unknown }> } | null;
      const id = body?.data?.[0]?.id;
      if (typeof id === 'string' && id.trim()) firstModelId = id.trim();
    }
    if (!health?.ok && !modelsOk) return null;

    let props: LlamaProps | null = null;
    const propsRes = await this.fetchImpl(`${this._url}/props`, { headers, signal: AbortSignal.timeout(2_500) }).catch(() => null);
    if (propsRes?.ok) {
      props = await propsRes.json().catch(() => null) as LlamaProps | null;
    }
    const rawSlots = Number(props?.total_slots ?? 0);
    const slots = Number.isFinite(rawSlots) && rawSlots >= 1 ? Math.round(rawSlots) : null;
    const rawCtx = Number(props?.default_generation_settings?.n_ctx ?? props?.n_ctx ?? 0);
    const context = Number.isFinite(rawCtx) && rawCtx >= 256 ? Math.round(rawCtx) : null;
    const modelPath = typeof props?.model_path === 'string' && props.model_path.trim() ? props.model_path.trim() : null;
    return { url: this._url, modelId: firstModelId, modelPath, context, slots, props };
  }

  async stop(): Promise<void> {
    this.stopping = true;
    const child = this.child;
    this.child = null;
    this._pid = null;
    if (child) await killTree(child);
    if (this.logStream) {
      await new Promise<void>((resolve) => this.logStream!.end(() => resolve()));
      this.logStream = null;
    }
    this.setStatus('stopped');
  }
}
