import { createInterface } from 'node:readline/promises';
import { stdin as input, stdout as output } from 'node:process';
import { readdir, stat } from 'node:fs/promises';
import { hostname } from 'node:os';
import { join } from 'node:path';
import { Agent } from './agent.js';
import { apiUrl, configPath, subletHome, maskToken, modelsDir, normalizeServer, wsUrl, type AgentConfig } from './config.js';
import { AGENT_NAME, BRAND, DEFAULT_SERVER, DEFAULT_WS_PATH, MIN_NODE, VERSION, compareVersions } from './version.js';
import type { Logger } from './logger.js';
import { GpuMonitor, applyGpuOverride, checkFit, type GpuOverride } from './hardware/gpuMonitor.js';
import type { GpuStats } from './hardware/types.js';
import { sleepGuardAvailable, SleepGuard } from './hardware/sleepGuard.js';
import { CPU_ON_GPU_HELP, cpuEngineOnGpuHost, ensureLlamaServer, findExistingLlama, probeLlamaServer, variantFor, type LlamaInstall } from './engine/binaryManager.js';
import { detectEngineHost, engineCandidates, type EngineHost } from './engine/engineHost.js';
import { inspectHuggingFace, parseHfUrl } from './engine/gguf.js';
import { normalizeUpstreamUrl, parseWrappedCommand } from './engine/externalRunner.js';
import { pathExists, readConfigFile, writeConfigFile } from './util/fs.js';
import { catalogTable, fetchCatalog, findCatalogModel, fitsGpu, hostCommand, parsePriceAnswer, supplyText, type CatalogEntry } from './hostMenu.js';
import { fetchJson, HttpError, latestPublishedVersion, measureDownloadSpeed } from './util/http.js';
import { execFile, sleep, toError } from './util/exec.js';
import { canOpenBrowser, openUrl, printable } from './util/open.js';
import { formatBytes, formatBytesPerSec, formatDuration, formatPercent, formatSpeed, formatUsdNanos, padRight, truncate } from './util/format.js';
import { activeRequestsOf, isRequestId, type AgentMe, type AgentRequest } from './types.js';
import { EXIT, UsageError } from './exitCodes.js';
import { SETTINGS_SPEC, type ResolvedSettings } from './settings.js';
import { proxyFor, proxySettings, redactProxy } from './network/proxy.js';
import { logsDir } from './config.js';
import { acquireInstanceLock } from './util/instanceLock.js';
import { brandEnv } from './util/env.js';

export type GlobalFlags = {
  server?: string;
  token?: string;
  wsPath?: string;
  json: boolean;
  verbose: boolean;
  color: boolean;
  simulation: boolean;
  fix: boolean;
  force: boolean;
  once: boolean;
  noInstall: boolean;
  help: boolean;
  version: boolean;
  model?: string;
  modelFile?: string;
  modelName?: string;
  upstreamKey?: string;
  upstreamUrl?: string;
  context?: number;
  slots?: number;
  price?: number;
  priceIn?: number;
  priceOut?: number;
  priceHour?: number;
  gpu?: string;
  vram?: number;
  tokPerSec?: number;
  claim?: string;
  watch: boolean;
  timeoutMs?: number;
  requireChecksum: boolean;
  noBrowser: boolean;
  nonInteractive?: boolean;
  /** host: print the models a host can serve, then exit. */
  list?: boolean;
  drainTimeoutMs?: number;
  logLevel?: string;
  logFile?: string;
  positionals: string[];
};

function serverFor(flags: GlobalFlags, fallback?: string): string {
  return normalizeServer(flags.server || brandEnv(process.env, 'SUBLET_SERVER') || fallback || DEFAULT_SERVER);
}

function gpuOverrideFrom(flags: GlobalFlags): GpuOverride | null {
  return flags.gpu || flags.vram ? { name: flags.gpu ?? null, vramMb: flags.vram ?? null } : null;
}

async function resolvedConfig(flags: GlobalFlags, requireToken: boolean): Promise<AgentConfig> {
  const existing = await readConfigFile();
  const server = serverFor(flags, existing?.server);
  if (!flags.token && existing?.token && server !== normalizeServer(existing.server)) {
    throw new UsageError('The saved host key belongs to a different server. Log in to the selected server or explicitly supply its key with SUBLERA_KEY.');
  }
  const token = flags.token || existing?.token || '';
  if (!token && requireToken) throw new UsageError('No host key. Run: sublera login, or set SUBLERA_KEY');
  const wsPath = flags.wsPath || brandEnv(process.env, 'SUBLET_WS_PATH') || existing?.wsPath || DEFAULT_WS_PATH;
  try { wsUrl(server, wsPath); } catch (error) {
    throw new UsageError(error instanceof Error ? error.message : 'Invalid tunnel URL');
  }
  return {
    server,
    token,
    wsPath,
    updatedAt: Date.now(),
  };
}

async function promptToken(): Promise<string> {
  if (!process.stdin.isTTY) throw new UsageError('No TTY to prompt. Set SUBLET_KEY or pass --key <host key>.');
  const rl = createInterface({ input, output });
  try {
    const answer = await rl.question('Paste the host key from the Sublera dashboard: ');
    return answer.trim();
  } finally {
    rl.close();
  }
}

export async function verifyHostKey(server: string, token: string): Promise<AgentMe | null> {
  try {
    return await fetchJson<AgentMe>(apiUrl(server, '/api/agent/me'), { token, timeoutMs: 15_000 });
  } catch (error) {
    if (error instanceof HttpError) {
      if (error.status === 401 || error.status === 403) throw new Error('That host key was rejected. Issue a new one from the host console.');
      if (error.status === 404 || error.status === 405) return null;
    }
    throw error;
  }
}

export type DeviceLoginCode = {
  deviceCode: string;
  userCode: string;
  verificationUrl: string;
  verificationUrlComplete?: string;
  expiresAt: number;
  intervalMs?: number;
};

/**
 * Links this computer to a web account: the server gives a short code, the person approves it on the
 * website, and the CLI receives its own host key. Returns null when the server has no device login.
 */
export async function deviceLogin(server: string, options: { name: string; onCode: (code: DeviceLoginCode) => void }): Promise<{ token: string; username: string } | null> {
  let code: DeviceLoginCode;
  try {
    code = await fetchJson<DeviceLoginCode>(apiUrl(server, '/api/cli/login'), { body: JSON.stringify({ name: options.name }), timeoutMs: 15_000 });
  } catch (error) {
    if (error instanceof HttpError && (error.status === 404 || error.status === 405)) return null;
    throw error;
  }
  options.onCode(code);
  const interval = Math.min(Math.max(code.intervalMs ?? 2_000, 10), 10_000);
  while (Date.now() < code.expiresAt) {
    await sleep(interval);
    const poll = await fetchJson<{ status: string; token?: string; username?: string }>(apiUrl(server, '/api/cli/login/poll'), {
      body: JSON.stringify({ deviceCode: code.deviceCode }),
      timeoutMs: 15_000,
    });
    if (poll.status === 'approved' && poll.token) return { token: poll.token, username: poll.username || '' };
  }
  throw new Error('The login code expired. Run sublera login again.');
}

/** Shows the device code. The link comes from the server: it is printed without control characters and opened only on the server's own origin. */
function announceLoginCode(code: DeviceLoginCode, flags: GlobalFlags, server: string): void {
  const link = printable(String(code.verificationUrlComplete || code.verificationUrl || ''));
  const userCode = printable(String(code.userCode || ''));
  if (flags.json) {
    output.write(`${JSON.stringify({ event: 'code', userCode, verificationUrl: link, expiresAt: code.expiresAt })}\n`);
    return;
  }
  output.write(`\nLink this computer to your ${BRAND} account:\n`);
  output.write(`  1. Open  ${link}\n`);
  output.write(`  2. Check that the page shows the code ${userCode}, then click Connect.\n\n`);
  output.write(`Waiting for you to connect... (Ctrl+C to stop)\n`);
  if (!flags.noBrowser && process.stdout.isTTY && canOpenBrowser()) openUrl(link, server);
}

async function saveHostKey(server: string, token: string, flags: GlobalFlags): Promise<{ cfg: AgentConfig; me: AgentMe | null }> {
  const me = await verifyHostKey(server, token);
  const cfg: AgentConfig = {
    server,
    token,
    wsPath: flags.wsPath || DEFAULT_WS_PATH,
    updatedAt: Date.now(),
    tokenLabel: me?.user.username,
  };
  await writeConfigFile(cfg);
  return { cfg, me };
}

/** start, host, and jobs connect this computer first when it has no host key, so a new host needs one command. */
export async function readyConfig(flags: GlobalFlags, logger: Logger): Promise<AgentConfig> {
  const cfg = await resolvedConfig(flags, false);
  if (cfg.token) return cfg;
  if (flags.nonInteractive) throw new UsageError('No host key in non-interactive mode. Run sublera login once, or set SUBLERA_KEY.');
  logger.info(`This computer is not connected to ${BRAND} yet. Connect it first.`);
  const linked = await deviceLogin(cfg.server, { name: hostname(), onCode: (code) => announceLoginCode(code, flags, cfg.server) });
  if (!linked) throw new Error('No host key. Run: sublera login, or pass --key <key>');
  const { cfg: saved, me } = await saveHostKey(cfg.server, linked.token, flags);
  logger.success(`Connected as @${me?.user.username || linked.username}`, { config: configPath() });
  return { ...saved, wsPath: cfg.wsPath };
}

export async function cmdLogin(flags: GlobalFlags, logger: Logger): Promise<number> {
  const existing = await readConfigFile();
  const server = serverFor(flags, existing?.server);
  let token = (flags.token || flags.positionals[0] || '').trim();
  if (!token && flags.nonInteractive) throw new UsageError('Non-interactive login requires SUBLERA_KEY or --key. No browser login was started.');
  if (!token) {
    const linked = await deviceLogin(server, { name: hostname(), onCode: (code) => announceLoginCode(code, flags, server) });
    token = linked?.token ?? (await promptToken()).trim();
  }
  if (!token) throw new Error('Host key is empty');
  const { me } = await saveHostKey(server, token, flags);
  if (flags.json) {
    output.write(`${JSON.stringify({ ok: true, server, username: me?.user.username || null, config: configPath() })}\n`);
  } else {
    logger.success(`Saved host key for ${me?.user.username ? `@${me.user.username}` : 'this machine'}`, { config: configPath() });
    if (!me) logger.warn('The server does not expose /api/agent/me yet. The key is saved, but verify it with: sublera doctor');
    output.write(`\n${BRAND} agent is configured. Next: sublera start\n`);
  }
  return 0;
}

type Check = { name: string; status: 'ok' | 'warn' | 'fail'; detail: string };

// A public single-file GGUF on HuggingFace, the same CDN that serves booking models.
const SPEED_TEST_URL = 'https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf';
// Below 2 MB/s an 8 GB model takes more than an hour to download.
const SLOW_DOWNLOAD_BYTES_PER_SEC = 2 * 1024 * 1024;

/** Linux libraries and drivers that decide which llama.cpp builds can run. */
function engineHostCheck(host: EngineHost): Check {
  const parts = [host.glibc ? `glibc ${host.glibc}` : 'no glibc found (musl?)'];
  if (host.nvidiaDriver != null) parts.push(`NVIDIA driver ${host.nvidiaDriver}${host.computeCapability != null ? `, compute ${host.computeCapability.toFixed(1)}` : ''}`);
  if (host.vulkan) parts.push(`Vulkan ${host.vulkan.loader && host.vulkan.driver ? 'found' : host.vulkan.loader ? 'loader without a driver' : 'not found'}`);
  if (host.rocm) parts.push(`ROCm ${host.rocm.driver && host.rocm.runtime ? 'found' : 'not found'}`);
  const none = engineCandidates(host).candidates.length === 0;
  return check('Engine host', none ? 'warn' : 'ok', none ? `${parts.join(' · ')} · no prebuilt llama.cpp build runs here; set LLAMA_SERVER to your own build` : parts.join(' · '));
}

function check(name: string, status: Check['status'], detail: string): Check {
  return { name, status, detail };
}

export async function cmdDoctor(flags: GlobalFlags, logger: Logger): Promise<number> {
  const cfg = await resolvedConfig(flags, false);
  const server = cfg.server;
  const checks: Check[] = [];
  const nodeOk = compareVersions(process.versions.node, MIN_NODE) >= 0;
  checks.push(check('Node.js', nodeOk ? 'ok' : 'fail', `v${process.versions.node} (need >= ${MIN_NODE})`));
  checks.push(check('Platform', 'ok', `${process.platform}/${process.arch}`));
  try {
    const proxy = proxyFor(server);
    const ca = process.env.NODE_EXTRA_CA_CERTS;
    checks.push(check('Network', 'ok', `${proxy ? `via proxy ${redactProxy(proxy)}` : 'direct (no proxy)'}${ca ? ` · extra CA ${ca}` : ''}`));
  } catch (error) {
    checks.push(check('Network', 'fail', toError(error).message));
  }
  const latest = await latestPublishedVersion();
  const outdated = latest != null && compareVersions(latest, VERSION) > 0;
  checks.push(check('Agent version', outdated ? 'warn' : 'ok', outdated
    ? `v${VERSION} installed, v${latest} available. Update with: npx ${AGENT_NAME}@latest`
    : `v${VERSION}${latest ? ' (latest)' : ''}`));

  let me: AgentMe | null = null;
  if (cfg.token) {
    try {
      me = await verifyHostKey(server, cfg.token);
      checks.push(check('Host key', me ? 'ok' : 'warn', me ? `@${me.user.username} · ${server}` : `Saved, but ${server} does not expose /api/agent/me yet`));
    } catch (error) {
      checks.push(check('Host key', 'fail', error instanceof Error ? error.message : String(error)));
    }
  } else {
    checks.push(check('Host key', 'warn', 'Not saved. Run: sublera login'));
  }

  try {
    const started = Date.now();
    const health = await fetchJson<{ ok?: boolean; brand?: string }>(apiUrl(server, '/api/health'), { timeoutMs: 8_000 });
    checks.push(check('Server', 'ok', `${health.brand || BRAND} at ${server} · ${Date.now() - started}ms`));
  } catch (error) {
    checks.push(check('Server', 'fail', error instanceof Error ? error.message : String(error)));
  }

  try {
    const speed = await measureDownloadSpeed(SPEED_TEST_URL);
    const eightGbSeconds = (8 * 1024 ** 3) / Math.max(1, speed.bytesPerSec);
    checks.push(check('Download speed', speed.bytesPerSec >= SLOW_DOWNLOAD_BYTES_PER_SEC ? 'ok' : 'warn',
      `${formatBytesPerSec(speed.bytesPerSec)} from HuggingFace · an 8 GB model takes about ${formatDuration(eightGbSeconds)}`));
  } catch (error) {
    checks.push(check('Download speed', 'warn', toError(error).message));
  }

  const monitor = new GpuMonitor();
  const gpu = applyGpuOverride(await monitor.scan(true), gpuOverrideFrom(flags));
  if (gpu.primary) {
    const p = gpu.primary;
    checks.push(check('GPU', 'ok', `${p.name} · ${(p.totalVramMb / 1024).toFixed(1)} GB total · ${(p.freeVramMb / 1024).toFixed(1)} GB free${p.temperatureC != null ? ` · ${p.temperatureC.toFixed(0)}C` : ''}`));
    checks.push(check('VRAM headroom', p.freeVramMb > 1024 ? 'ok' : 'warn', `${formatBytes(p.freeVramMb * 1024 * 1024)} free`));
    if (p.processes.length) checks.push(check('GPU processes', 'warn', p.processes.map((proc) => `${proc.name} (${proc.usedMb}MB)`).join(', ')));
  } else {
    checks.push(check('GPU', 'warn', gpu.warnings.join(' ') || 'No GPU detected. Use --simulation or --gpu/--vram.'));
  }

  const sleepOk = await sleepGuardAvailable(process.platform);
  checks.push(check('Sleep guard', sleepOk ? 'ok' : 'warn', sleepOk ? 'Wake-lock is available for overnight bookings' : 'No supported wake-lock on this platform'));

  let host: EngineHost | null = null;
  if (process.platform === 'linux') {
    host = await detectEngineHost({ gpu });
    checks.push(engineHostCheck(host));
  }

  let install: LlamaInstall | null = await findExistingLlama({ env: process.env });
  let problem: string | null = null;
  let warning: string | null = null;
  let probe = !flags.fix;
  if (flags.fix) {
    // --fix also replaces an engine that cannot start, trying the next build that fits this computer.
    let release: (() => Promise<void>) | null = null;
    try {
      release = await acquireInstanceLock();
    } catch (error) {
      // A running agent owns the engine directory; report the installed engine without changing it.
      if (!install) checks.push(check('llama-server', 'fail', toError(error).message));
      else warning = `not changed: ${toError(error).message}`;
      probe = Boolean(install);
    }
    if (release) {
      try {
        const result = await ensureLlamaServer({ fix: true, retryFailed: true, gpu, host: host ?? undefined, logger, showProgress: true, requireChecksum: flags.requireChecksum, simulation: false });
        if (result.found) {
          install = result.install;
          warning = result.warning ?? null;
        } else {
          install = null;
          checks.push(check('llama-server', 'fail', result.reason));
        }
      } catch (error) {
        install = null;
        checks.push(check('llama-server', 'fail', toError(error).message));
      } finally {
        await release();
      }
    }
  }
  if (probe && install) {
    problem = await probeLlamaServer(install.path, process.env, install.variant, host);
    if (problem && install.source !== 'env') problem += ' Run: sublera doctor --fix to try other engine builds.';
  }
  if (install) {
    const own = install.source === 'env' || install.source === 'path';
    const trust = own
      ? `your own build (${install.source === 'env' ? 'LLAMA_SERVER' : 'PATH'}), not checked; a different llama.cpp build can fail model checks`
      : install.verified ? 'checksum verified' : 'local hash recorded, no published checksum';
    const build = `${install.build === 'portable' ? 'portable ' : ''}${install.variant}${install.cuda ? ` ${install.cuda}` : ''}`;
    checks.push(problem
      ? check('llama-server', 'fail', problem)
      : cpuEngineOnGpuHost(install, gpu)
        ? check('llama-server', 'fail', `${install.path} · ${warning ?? `CPU build on a computer with a ${gpu.primary?.name || 'GPU'}; run sublera doctor --fix to see why no GPU build runs.`} ${CPU_ON_GPU_HELP}`)
      : warning
        ? check('llama-server', 'warn', `${install.path} · ${warning}`)
        : check('llama-server', install.verified ? 'ok' : flags.requireChecksum ? 'fail' : 'warn', `${install.path} · ${own ? trust : `${build} · ${trust}`}`));
  } else if (!flags.fix) {
    checks.push(check('llama-server', 'warn', `Not installed. Run: sublera doctor --fix (target: ${variantFor(process.platform, process.arch, gpu.primary?.vendor)})`));
  }

  const models = await listModels();
  checks.push(check('Model cache', 'ok', `${models.count} file(s), ${formatBytes(models.bytes)} in ${modelsDir()}`));

  const failures = checks.filter((c) => c.status === 'fail');
  if (flags.json) {
    output.write(`${JSON.stringify({ schemaVersion: 1, ok: failures.length === 0, agentVersion: VERSION, checks, server, config: configPath(), gpu, llama: install, me }, null, 2)}\n`);
  } else {
    output.write(`\n${BRAND} agent doctor\n`);
    output.write(`home: ${subletHome()}\nserver: ${server}\nkey: ${maskToken(cfg.token)}\n\n`);
    for (const item of checks) {
      const mark = item.status === 'ok' ? '[ ok ]' : item.status === 'warn' ? '[warn]' : '[fail]';
      output.write(`${mark} ${padRight(item.name, 15)} ${item.detail}\n`);
    }
    output.write(`\n${failures.length ? `${failures.length} check(s) failed.` : 'All blocking checks passed.'}\n`);
    if (!flags.fix && !install) output.write(`Tip: sublera doctor --fix downloads the matching llama-server build.\n`);
  }
  return failures.length ? 1 : 0;
}

async function listModels(): Promise<{ count: number; bytes: number }> {
  let count = 0;
  let bytes = 0;
  try {
    for (const entry of await readdir(modelsDir(), { withFileTypes: true })) {
      if (!entry.isFile() || !/\.gguf$/i.test(entry.name)) continue;
      const info = await stat(join(modelsDir(), entry.name));
      count++;
      bytes += info.size;
    }
  } catch {
    /* no cache */
  }
  return { count, bytes };
}

export async function cmdStart(flags: GlobalFlags, logger: Logger): Promise<number> {
  const requestId = flags.positionals[0] ?? null;
  if (requestId && !isRequestId(requestId)) throw new UsageError(`"${requestId}" is not a request code. Copy the start command from the website.`);
  const cfg = await readyConfig(flags, logger);
  if (requestId) logger.info(`Serving request ${requestId}. The agent stops when the booking ends and no other rental uses this GPU.`);
  const agent = new Agent({
    requestId,
    config: cfg,
    logger,
    simulation: flags.simulation,
    model: flags.model || null,
    publicMode: false,
    price: flags.price ?? null,
    priceInUsd: flags.priceIn ?? null,
    priceOutUsd: flags.priceOut ?? null,
    context: flags.context,
    slots: flags.slots,
    gpuOverride: gpuOverrideFrom(flags),
    tokPerSec: flags.tokPerSec ?? null,
    autoInstall: !flags.noInstall,
    json: flags.json,
    once: flags.once,
    requireChecksum: flags.requireChecksum,
    drainTimeoutMs: flags.drainTimeoutMs,
  });
  return await runAgent(agent, logger, requestId, cfg);
}

const HOST_USAGE = 'Usage: sublera host <model-id|huggingface-gguf-url|path.gguf> --price 0.25 --price-hour 0.5\nRun sublera host --list to see the model ids, or sublera host in a terminal to pick from a list.';

export async function cmdHost(flags: GlobalFlags, logger: Logger): Promise<number> {
  if (flags.list) return listHostModels(flags);
  let model = flags.model || flags.positionals[0];
  const interactive = !flags.nonInteractive && Boolean(input.isTTY);
  if (!model && !interactive) throw new UsageError(HOST_USAGE);
  // Fail before model inspection or download when unattended credentials are missing.
  const cfg = await readyConfig(flags, logger);
  if (!model) {
    const picked = await pickHostModel(cfg.server, flags);
    if (!picked) return 0;
    model = picked.hfUrl;
  } else if (!/^https?:\/\//i.test(model) && !(await pathExists(model))) {
    // A short id from the server's list, such as llama-3.1-8b.
    const known = findCatalogModel(model, await fetchCatalog(cfg.server));
    if (!known) throw new UsageError(`Unknown model "${model}". Run sublera host --list to see the model ids, or give a Hugging Face GGUF URL or a .gguf file.`);
    model = known.hfUrl;
  }
  if (!flags.simulation && !/^https?:\/\//i.test(model)) {
    try {
      await stat(model);
    } catch {
      throw new Error(`Model file not found: ${model}`);
    }
  }
  let modelInfo: Awaited<ReturnType<typeof inspectHuggingFace>> | null = null;
  if (!flags.simulation && /^https?:\/\//i.test(model)) {
    const parsed = parseHfUrl(model);
    if (parsed) {
      modelInfo = await inspectHuggingFace(model, 15_000);
      const info = modelInfo;
      logger.info('Model inspected', {
        file: info.file,
        layers: info.layers ?? '?',
        paramB: info.paramB ?? '?',
        vram: info.needsMb ? `${(info.needsMb / 1024).toFixed(1)}GB` : '?',
        sha: info.sha256 ? `${info.sha256.slice(0, 12)}…` : 'not published',
      });
    }
  }
  const agent = new Agent({
    config: cfg,
    logger,
    simulation: flags.simulation,
    model,
    modelInfo,
    publicMode: true,
    price: flags.price ?? 0.25,
    priceInUsd: flags.priceIn ?? null,
    priceOutUsd: flags.priceOut ?? flags.price ?? 0.25,
    priceHourUsd: flags.priceHour ?? 0.5,
    context: flags.context,
    slots: flags.slots,
    gpuOverride: gpuOverrideFrom(flags),
    tokPerSec: flags.tokPerSec ?? null,
    autoInstall: !flags.noInstall,
    json: flags.json,
    once: flags.once,
    requireChecksum: flags.requireChecksum,
    drainTimeoutMs: flags.drainTimeoutMs,
  });
  return await runAgent(agent, logger);
}

/**
 * `sublera connect <url>`: attach Sublera to an already-running OpenAI-compatible inference server
 * (custom llama-server, llama-mtp, ik_llama.cpp, vLLM, SGLang) without touching its flags or binary.
 */
export async function cmdConnect(flags: GlobalFlags, logger: Logger): Promise<number> {
  const rawUrl = flags.upstreamUrl || flags.positionals[0] || '';
  if (!rawUrl.trim()) {
    throw new UsageError('Usage: sublera connect <url> [--upstream-key <key>] [--model-file <path.gguf>] [--model-name <name>] [--price <usd>] [--price-hour <usd>]');
  }
  const url = normalizeUpstreamUrl(rawUrl);
  const cfg = await readyConfig(flags, logger);
  const agent = new Agent({
    config: cfg,
    logger,
    simulation: false,
    publicMode: true,
    price: flags.price ?? 0.25,
    priceInUsd: flags.priceIn ?? null,
    priceOutUsd: flags.priceOut ?? flags.price ?? 0.25,
    priceHourUsd: flags.priceHour ?? 0.5,
    context: flags.context,
    slots: flags.slots,
    gpuOverride: gpuOverrideFrom(flags),
    tokPerSec: flags.tokPerSec ?? null,
    json: flags.json,
    once: flags.once,
    drainTimeoutMs: flags.drainTimeoutMs,
    upstream: {
      url,
      apiKey: flags.upstreamKey ?? null,
      modelFile: flags.modelFile ?? null,
      modelName: flags.modelName ?? flags.model ?? null,
    },
  });
  return await runAgent(agent, logger);
}

/**
 * `sublera wrap [options] -- <command> [args...]`: launch the host's own custom inference server
 * command with all its flags intact and bridge it straight to Sublera.
 */
export async function cmdWrap(flags: GlobalFlags, logger: Logger): Promise<number> {
  const command = flags.positionals;
  if (!command.length) {
    throw new UsageError('Usage: sublera wrap [--price 0.20] [--price-hour 0.50] -- ./build/bin/llama-server -m model.gguf -fa on --port 8080 ...');
  }
  const parsed = parseWrappedCommand(command, {
    url: flags.upstreamUrl,
    apiKey: flags.upstreamKey ?? null,
  });
  const cfg = await readyConfig(flags, logger);
  const agent = new Agent({
    config: cfg,
    logger,
    simulation: false,
    publicMode: true,
    price: flags.price ?? 0.25,
    priceInUsd: flags.priceIn ?? null,
    priceOutUsd: flags.priceOut ?? flags.price ?? 0.25,
    priceHourUsd: flags.priceHour ?? 0.5,
    context: flags.context ?? parsed.context ?? undefined,
    slots: flags.slots ?? parsed.slots ?? undefined,
    gpuOverride: gpuOverrideFrom(flags),
    tokPerSec: flags.tokPerSec ?? null,
    json: flags.json,
    once: flags.once,
    drainTimeoutMs: flags.drainTimeoutMs,
    upstream: {
      url: parsed.url,
      apiKey: parsed.apiKey,
      modelFile: flags.modelFile ?? parsed.modelFile,
      modelName: flags.modelName ?? flags.model ?? parsed.modelName,
      wrapCommand: [parsed.binary, ...parsed.args],
      boundWildcard: parsed.boundWildcard,
    },
  });
  return await runAgent(agent, logger);
}

type RejectedEvent = { requestId: string; reason: string; wasActive: boolean };

/** With a target request (`sublera start <code>`), the agent exits when that request ends. */
async function runAgent(agent: Agent, logger: Logger, target: string | null = null, cfg: AgentConfig | null = null): Promise<number> {
  let stopping = false;
  let exitCode = 0;
  let served = false;
  const stop = async (code: number, preserveState = false) => {
    if (stopping) return;
    stopping = true;
    exitCode = code;
    if (preserveState && code === EXIT.TERMINATED) await agent.drain();
    else await agent.stop(preserveState);
  };
  const onInterrupt = () => { void stop(130); };
  // Shutdowns and service managers send SIGTERM; keep state.json so the next start can reattach to the booking.
  const onTerminate = () => { void stop(143, true); };
  process.once('SIGINT', onInterrupt);
  process.once('SIGTERM', onTerminate);
  agent.once('fatal', () => { void stop(1, true); });
  let watcher: NodeJS.Timeout | null = null;
  if (target) {
    // The target ending is not enough to exit: other bookings on the same GPU keep the agent running.
    let targetDone = false;
    let rejectedTarget = false;
    let waitingNoted = false;
    const exitWhenIdle = () => {
      if (!targetDone || stopping) return;
      if (agent.servingOthers(target)) {
        if (!waitingNoted) logger.info(`Request ${target} is over; other rentals are still active on this GPU, so the agent stays online until they end.`);
        waitingNoted = true;
        return;
      }
      if (waitingNoted) logger.info('No other rentals are left; stopping.');
      else if (served && !rejectedTarget) logger.success(`Booking ${target} finished. Run sublera start to stay online for public calls.`);
      void stop(served ? 0 : 1);
    };
    agent.on('rejected', (event: RejectedEvent) => {
      if (event.requestId !== target) return;
      served ||= event.wasActive;
      if (served) logger.info(`Request ${target} ended: ${event.reason}`);
      else logger.error(`Cannot serve ${target}: ${event.reason}`);
      targetDone = true;
      rejectedTarget = true;
      exitWhenIdle();
    });
    // `start <code>` on a review-mode request only sends an offer; the server says nothing more if the renter declines it.
    let offerSeen = false;
    let offerPollAt = Date.now() + OFFER_POLL_MS;
    let offerPolling = false;
    const pollOffer = async () => {
      if (!cfg || offerPolling || served || targetDone || stopping || agent.booking(target)) return;
      offerPolling = true;
      try {
        const board = await loadRequests(cfg, logger);
        const row = board.find((request) => request.id === target);
        if (row?.candidateStatus === 'interested') offerSeen = true;
        else if (offerSeen && (!row || row.candidateStatus === 'declined' || row.candidateStatus === 'withdrawn')) {
          const ended = await offerEndedReason(cfg, target, logger);
          if (ended && !served && !targetDone && !agent.booking(target)) {
            logger.error(`Cannot serve ${target}: ${ended}`);
            targetDone = true;
            rejectedTarget = true;
            exitWhenIdle();
          }
        }
      } catch {
        // A failed poll says nothing about the offer; the next one asks again.
      } finally {
        offerPolling = false;
      }
    };
    watcher = setInterval(() => {
      const booking = agent.booking(target);
      if (booking?.timerEndsAt) served = true;
      if (served && (!booking || Date.now() > (booking.timerEndsAt ?? 0) + 3_000)) targetDone = true;
      if (Date.now() >= offerPollAt) {
        offerPollAt = Date.now() + OFFER_POLL_MS;
        void pollOffer();
      }
      exitWhenIdle();
    }, 1_000);
  }
  try {
    await agent.run();
  } finally {
    if (watcher) clearInterval(watcher);
    process.removeListener('SIGINT', onInterrupt);
    process.removeListener('SIGTERM', onTerminate);
    await agent.stop();
  }
  return exitCode;
}


/** `sublera host --list`: the models a host can serve, whether each fits this GPU, and what other GPUs ask now. */
async function listHostModels(flags: GlobalFlags): Promise<number> {
  const server = (await resolvedConfig(flags, false)).server;
  const catalog = await fetchCatalog(server);
  if (flags.json) {
    output.write(`${JSON.stringify({ server, models: catalog }, null, 2)}\n`);
    return 0;
  }
  const gpu = applyGpuOverride(await new GpuMonitor().scan(true), gpuOverrideFrom(flags)).primary;
  output.write(`\nModels you can host on ${server}\n${gpu ? `Your GPU: ${gpu.name}${gpu.totalVramMb ? `, ${(gpu.totalVramMb / 1024).toFixed(0)} GB` : ''}\n` : ''}\n`);
  output.write(`${catalogTable(catalog, gpu?.totalVramMb ?? null)}\n\nRun: sublera host <id> --price <usd per 1M tokens> --price-hour <usd per hour>\n`);
  return 0;
}

/**
 * The menu of `sublera host` without a model: pick a model by its number or id, then set both prices with what other
 * GPUs ask in view. Prices given as flags are not asked again. Returns null when the host leaves without a pick.
 */
async function pickHostModel(server: string, flags: GlobalFlags): Promise<CatalogEntry | null> {
  const [catalog, snapshot] = await Promise.all([fetchCatalog(server), new GpuMonitor().scan(true)]);
  if (!catalog.length) throw new Error(`${server} lists no models. Give a Hugging Face GGUF URL instead: sublera host <url>`);
  const gpu = applyGpuOverride(snapshot, gpuOverrideFrom(flags)).primary;
  const vram = gpu?.totalVramMb ?? null;
  output.write(`\nPick a model to host. Buyers pay you per 1M tokens, or rent your full GPU by the hour.\n`);
  output.write(`${gpu ? `Your GPU: ${gpu.name}${vram ? `, ${(vram / 1024).toFixed(0)} GB` : ''}\n` : ''}\n${catalogTable(catalog, vram)}\n\n`);
  const rl = createInterface({ input, output });
  try {
    let picked: CatalogEntry | null = null;
    while (!picked) {
      const answer = (await rl.question('Host which model? Type its number or id, or press Enter to stop: ')).trim();
      if (!answer) return null;
      picked = /^\d+$/.test(answer) ? catalog[Number(answer) - 1] ?? null : findCatalogModel(answer, catalog);
      if (!picked) { output.write('That is not on the list.\n'); continue; }
      if (fitsGpu(picked, vram) === false) {
        const go = (await rl.question(`${picked.label} needs about ${(picked.minVramMb / 1024).toFixed(1)} GB and your GPU has ${(vram! / 1024).toFixed(0)} GB. Host it anyway? (y/N) `)).trim();
        if (!/^y(es)?$/i.test(go)) picked = null;
      }
    }
    const ask = async (question: string, fallback: number): Promise<number> => {
      for (;;) {
        const value = parsePriceAnswer(await rl.question(question), fallback);
        if (value != null) return value;
        output.write('Type a price from 0 to 50, or press Enter for the default.\n');
      }
    };
    const others = picked.hosts ? ` Other GPUs: ${supplyText(picked)}.` : ' No other GPU hosts it now.';
    if (flags.price == null && flags.priceOut == null) {
      flags.price = await ask(`Price per 1M output tokens in USD (input costs half).${others} [0.25]: `, 0.25);
    }
    if (flags.priceHour == null) {
      flags.priceHour = await ask('Price per hour for your full GPU in USD, 0 = no hourly rentals [0.50]: ', 0.5);
    }
    output.write(`\nNext time, run: ${hostCommand(picked.id, flags.price ?? flags.priceOut ?? 0.25, flags.priceHour)}\n\n`);
    return picked;
  } finally {
    rl.close();
  }
}
export async function cmdJobs(flags: GlobalFlags, logger: Logger): Promise<number> {
  const cfg = await readyConfig(flags, logger);
  const monitor = new GpuMonitor();
  const gpu = applyGpuOverride(await monitor.scan(true), gpuOverrideFrom(flags));
  const requests = await loadRequests(cfg, logger);
  if (flags.json && !flags.claim) {
    output.write(`${JSON.stringify(requests, null, 2)}\n`);
    return 0;
  }
  if (!flags.json) printRequests(requests, gpu.primary, cfg.server);
  if (flags.claim) {
    const target = requests.find((row) => row.id === flags.claim);
    if (target?.needsMb != null && gpu.primary) {
      const fit = checkFit(target.needsMb, gpu.primary);
      if (!fit.ok) throw new Error(fit.reason || 'This model does not fit in free VRAM');
    }
    if (flags.json) {
      const result = await claimRequest(cfg, flags.claim, true);
      output.write(`${JSON.stringify({ ok: true, requestId: flags.claim, ...result })}\n`);
      return 0;
    }
    return await serveClaim(cfg, flags.claim, flags, logger);
  }
  if (flags.nonInteractive || !process.stdin.isTTY) {
    output.write('\nNon-interactive terminal. Use --claim <request-id> to take a job.\n');
    return 0;
  }
  if (!requests.length) return 0;
  const rl = createInterface({ input, output });
  try {
    const answer = (await rl.question('\nRun which request? (number, or Enter to leave) ')).trim();
    if (!answer) return 0;
    const index = Number(answer) - 1;
    const picked = requests[index];
    if (!picked) {
      logger.error('That number is not on the list.');
      return 1;
    }
    if (picked.needsMb != null && gpu.primary) {
      const fit = checkFit(picked.needsMb, gpu.primary);
      if (!fit.ok) throw new Error(fit.reason || 'This model does not fit in free VRAM');
    }
    return await serveClaim(cfg, picked.id, flags, logger);
  } finally {
    rl.close();
  }
}

/**
 * Claim a request and, when no other agent is online, run this terminal as the
 * serving agent until the booking ends or the host presses Ctrl+C.
 */
async function serveClaim(cfg: AgentConfig, requestId: string, flags: GlobalFlags, logger: Logger): Promise<number> {
  const existing = await verifyHostKey(cfg.server, cfg.token).catch(() => null);
  if (existing?.host?.kind === 'live' && existing.host.status === 'online') {
    const result = await claimRequest(cfg, requestId, true);
    if (result.status === 'interested') {
      logger.success(`Offer sent for ${requestId}; waiting for the renter to review and accept.`, { claim: result.claimId || '' });
    } else {
      logger.success(`Claimed ${requestId}; an already-running agent will serve it.`, { claim: result.claimId || '' });
    }
    return 0;
  }

  const agent = new Agent({
    config: cfg,
    logger,
    simulation: flags.simulation,
    model: null,
    publicMode: false,
    context: flags.context,
    slots: 1,
    gpuOverride: gpuOverrideFrom(flags),
    tokPerSec: flags.tokPerSec ?? null,
    autoInstall: !flags.noInstall,
    json: flags.json,
    once: false,
    requireChecksum: flags.requireChecksum,
    drainTimeoutMs: flags.drainTimeoutMs,
  });
  let finished = false;
  let signalCode: number | null = null;
  const stop = async (preserveState = false) => {
    if (finished) return;
    finished = true;
    if (preserveState) await agent.drain();
    else await agent.stop();
  };
  // Same contract as start/host: Ctrl+C clears saved state (130); SIGTERM keeps it for the next start (143).
  const onInterrupt = () => { signalCode = EXIT.INTERRUPTED; void stop(); };
  const onTerminate = () => { signalCode = EXIT.TERMINATED; void stop(true); };
  process.once('SIGINT', onInterrupt);
  process.once('SIGTERM', onTerminate);
  agent.once('stop', () => { finished = true; });
  // A cancel, release, or failed check arrives as a reject. It can come before the polling below sees the booking.
  let rejected: RejectedEvent | null = null;
  agent.on('rejected', (event: RejectedEvent) => { if (event.requestId === requestId) rejected = event; });

  const runPromise = agent.run();
  runPromise.catch(async (error) => {
    logger.error('Serving agent stopped', { error: toError(error).message });
    await stop();
  });

  try {
    await Promise.race([
      agent.waitForOnline(25_000),
      runPromise.then(() => { throw new Error('Agent exited before it connected'); }),
    ]);
    const claim = await claimRequest(cfg, requestId, true);
    if (claim.status === 'interested') {
      logger.success(`Offer sent for ${requestId}. Keeping this terminal online while the renter reviews interested hosts.`, { stop: 'Ctrl+C' });
    } else {
      logger.success(`Claimed ${requestId}. This terminal is now the serving agent.`, { stop: 'Ctrl+C' });
    }

    let sawJob = false;
    let targetDone = false;
    let waitingNoted = false;
    let lastNotice = Date.now();
    let lastOfferPoll = Date.now();
    while (!finished) {
      const booking = agent.booking(requestId);
      if (booking?.timerEndsAt) {
        sawJob = true;
        if (Date.now() > booking.timerEndsAt + 3_000) targetDone = true;
      } else if (sawJob && !booking) {
        targetDone = true;
      } else if (!sawJob && !rejected && Date.now() - lastNotice > 15 * 60_000) {
        logger.info('Still waiting for the buyer to confirm or for the timer to start. Press Ctrl+C to stop.');
        lastNotice = Date.now();
      }
      if (rejected) targetDone = true;
      if (!sawJob && !rejected && !targetDone && claim.status === 'interested' && Date.now() - lastOfferPoll >= OFFER_POLL_MS) {
        lastOfferPoll = Date.now();
        const ended = await offerEndedReason(cfg, requestId, logger).catch(() => null);
        if (ended && !agent.booking(requestId)) {
          rejected = { requestId, reason: ended, wasActive: false };
          targetDone = true;
        }
      }
      // Exit only when this request is over and no other booking still uses this GPU.
      if (targetDone) {
        if (!agent.servingOthers(requestId)) break;
        if (!waitingNoted) logger.info(`Request ${requestId} is over; other rentals are still active, so this terminal keeps serving them.`);
        waitingNoted = true;
      }
      await sleep(1_000);
    }
    if (signalCode != null) return signalCode;
    const ended = rejected as RejectedEvent | null;
    if (!ended) return 0;
    if (sawJob || ended.wasActive) {
      logger.info(`Request ${requestId} ended: ${ended.reason}`);
      return 0;
    }
    logger.error(`Cannot serve ${requestId}: ${ended.reason}`);
    return 1;
  } finally {
    process.removeListener('SIGINT', onInterrupt);
    process.removeListener('SIGTERM', onTerminate);
    await stop(signalCode === EXIT.TERMINATED);
  }
}

async function loadRequests(cfg: AgentConfig, logger: Logger): Promise<AgentRequest[]> {
  try {
    const result = await fetchJson<{ requests: AgentRequest[] }>(apiUrl(cfg.server, '/api/agent/requests'), { token: cfg.token, timeoutMs: 15_000 });
    return result.requests || [];
  } catch (error) {
    if (error instanceof HttpError && (error.status === 404 || error.status === 405)) {
      const fallback = await fetchJson<{ requests: AgentRequest[] }>(apiUrl(cfg.server, '/api/board'), { timeoutMs: 15_000 });
      return fallback.requests || [];
    }
    logger.warn('Could not read the request board', { error: toError(error).message });
    throw error;
  }
}

function printRequests(requests: AgentRequest[], gpu: GpuStats | null, server: string): void {
  output.write(`\nOpen buyer requests (${requests.length})\n`);
  if (!requests.length) {
    output.write(`  None. Renters post requests on the Market page: ${server}/market\n`);
    return;
  }
  for (const [index, request] of requests.entries()) {
    const needs = request.needsMb ?? null;
    const fit = needs != null && gpu ? checkFit(needs, gpu).ok ? 'fits' : 'too big' : 'unknown size';
    const payout = request.totalPayoutNanos ?? (request.hours && request.pricePerHourNanos ? request.hours * request.pricePerHourNanos : 0);
    const model = request.modelLabel || request.file || request.repo || 'unknown model';
    output.write(`${String(index + 1).padStart(2)}. ${truncate(model, 38)}  ${formatUsdNanos(payout)} / ${request.hours || '?'}h  ${needs ? `${(needs / 1024).toFixed(1)}GB` : 'VRAM ?'}  ${fit}  ${request.minTokS || 0} tok/s min\n`);
    const stateTag = request.hostModelState === 'running' ? '  running'
      : request.cached || request.hostModelState === 'downloaded' ? '  downloaded'
      : '';
    const prefs = `${request.requireDownloaded ? '  [downloaded required]' : ''}${request.hostSelection === 'review' ? '  [host review]' : ''}${request.candidateStatus === 'interested' ? '  [offer sent]' : ''}`;
    output.write(`    id ${request.id}  ${request.status}${request.fit ? `  ${request.fit}` : ''}${stateTag}${prefs}\n`);
  }
}

/** How often a terminal waiting for the renter's review asks the server whether its offer is still open. */
const OFFER_POLL_MS = 5_000;

/**
 * Why this host's offer on a review-mode request is over, or null while the renter can still accept it.
 * Servers before the decline notice only record the decline, so the terminal has to ask.
 */
async function offerEndedReason(cfg: AgentConfig, requestId: string, logger: Logger): Promise<string | null> {
  const me = await fetchJson<AgentMe>(apiUrl(cfg.server, '/api/agent/me'), { token: cfg.token, timeoutMs: 10_000 });
  if (activeRequestsOf(me).some((row) => row.id === requestId)) return null;
  const row = (await loadRequests(cfg, logger)).find((request) => request.id === requestId);
  if (row?.candidateStatus === 'declined') return 'The renter declined this offer.';
  if (row?.candidateStatus === 'withdrawn') return 'This offer was withdrawn.';
  if (row) return null;
  // The renter may have accepted between the two calls above; then the request is a booking now.
  const again = await fetchJson<AgentMe>(apiUrl(cfg.server, '/api/agent/me'), { token: cfg.token, timeoutMs: 10_000 });
  return activeRequestsOf(again).some((active) => active.id === requestId) ? null : 'The request is no longer open.';
}

async function claimRequest(cfg: AgentConfig, requestId: string, quiet = false): Promise<{ claimId?: string; status?: string }> {
  try {
    const result = await fetchJson<{ claimId?: string; status?: string }>(apiUrl(cfg.server, `/api/agent/requests/${encodeURIComponent(requestId)}/claim`), {
      token: cfg.token,
      method: 'POST',
      body: '{}',
      timeoutMs: 20_000,
    });
    if (!quiet) {
      if (result.status === 'interested') {
        output.write(`Offer sent for ${requestId} (waiting for renter review).\n`);
        output.write('Keep `sublera start` running so your GPU starts immediately if the renter accepts you.\n');
      } else {
        output.write(`Claimed ${requestId}${result.status ? ` (${result.status})` : ''}.\n`);
        output.write('The running `sublera start` agent will download and verify the model, then the server starts the clock after the model check.\n');
      }
    }
    return result;
  } catch (error) {
    if (error instanceof HttpError && (error.status === 404 || error.status === 405)) {
      throw new Error('This server does not expose agent claims yet. Start the agent and use the website, or update the server.');
    }
    throw error;
  }
}

export async function cmdStatus(flags: GlobalFlags, logger: Logger): Promise<number> {
  const cfg = await resolvedConfig(flags, true);
  const me = await verifyHostKey(cfg.server, cfg.token);
  if (flags.json) {
    output.write(`${JSON.stringify(me, null, 2)}\n`);
    return 0;
  }
  if (!me) {
    logger.warn('Server does not expose /api/agent/me. Try: sublera doctor');
    return 0;
  }
  const host = me.host;
  // Text from the server is printed without control characters.
  const text = (value: unknown) => printable(String(value ?? ''));
  output.write(`\n${BRAND} host status\n`);
  output.write(`user        @${text(me.user.username)}\n`);
  output.write(`server      ${cfg.server}\n`);
  output.write(`host        ${host ? `${text(host.status)} · ${text(host.kind)} · ${text(host.gpuName)}` : 'not registered yet'}\n`);
  // Only the server decides a hold (two strikes, or low reliability after repeated failures); never guess from the score.
  output.write(`reliability ${host ? formatPercent(host.uptimePct) : '-'}${host?.status === 'held' ? `  HELD${host.flagReason ? ` (${text(host.flagReason)})` : ''}` : ''}\n`);
  output.write(`model       ${text(host?.modelLabel) || '-'} ${text(host?.quant)}\n`);
  output.write(`speed       ${formatSpeed(host?.tokPerSec)}\n`);
  output.write(`wallet      ${formatUsdNanos(me.wallet.availableNanos)} available · ${formatUsdNanos(me.wallet.pendingNanos)} pending\n`);
  output.write(statusBookingLines(me));
  return 0;
}

/** One `booking` line per live request: id, status, reserved speed, time left. */
export function statusBookingLines(me: Pick<AgentMe, 'activeRequest' | 'activeRequests'>, now = Date.now()): string {
  const rows = activeRequestsOf(me);
  let text = rows.length > 1 ? `bookings    ${rows.length} active\n` : '';
  // activeRequestsOf drops rows with a malformed id; the status text from the server is printed without control characters.
  for (const active of rows) {
    const remaining = active.timerEndsAt ? Math.max(0, Math.round((active.timerEndsAt - now) / 1000)) : null;
    const speed = active.tokS && active.tokS > 0 ? `${active.tokS} tok/s seat` : active.shared ? 'shared seat' : 'full GPU';
    const known = active.tokS !== undefined || active.shared != null;
    text += `booking     ${printable(active.id)} · ${printable(active.status)}${known ? ` · ${speed}` : ''}${remaining != null ? ` · ${formatDuration(remaining)} left` : ''}\n`;
  }
  return text;
}

/**
 * `sublera config` (or `config show`): the settings this agent will actually use and where each one came from.
 * `config path` prints the agent.json path. Secrets are always masked.
 */
export async function cmdConfig(flags: GlobalFlags, _logger: Logger, resolved: ResolvedSettings): Promise<number> {
  const sub = (flags.positionals[0] || 'show').toLowerCase();
  if (sub === 'path') {
    output.write(flags.json ? `${JSON.stringify({ settings: resolved.file, config: configPath(), home: subletHome() })}\n` : `${resolved.file}\n`);
    return EXIT.OK;
  }
  if (sub !== 'show') throw new UsageError(`Unknown config action "${sub}". Use: sublera config [show|path]`);
  const saved = await readConfigFile();
  const rows = SETTINGS_SPEC.map((row) => {
    let value: unknown = resolved.values[row.key];
    let source: string = resolved.sources[row.key] ?? 'default';
    if (row.key === 'server' && value === undefined) {
      value = saved?.server || DEFAULT_SERVER;
      source = saved?.server ? 'login' : 'default';
    }
    if (row.key === 'token' && value === undefined && saved?.token) {
      value = saved.token;
      source = 'login';
    }
    if (row.key === 'wsPath' && value === undefined) value = saved?.wsPath || DEFAULT_WS_PATH;
    if (row.key === 'logFile' && value === undefined) value = join(logsDir(), 'agent.log');
    const shown = row.secret ? maskToken(typeof value === 'string' ? value : null) : value ?? null;
    return { key: row.key, env: row.env.replace(/^SUBLET_/, 'SUBLERA_'), value: shown, source };
  });
  const proxy = proxySettings();
  const network = {
    httpsProxy: proxy.httpsProxy ? redactProxy(proxy.httpsProxy) : null,
    httpProxy: proxy.httpProxy ? redactProxy(proxy.httpProxy) : null,
    noProxy: proxy.noProxy,
    extraCaCerts: process.env.NODE_EXTRA_CA_CERTS || null,
  };
  if (flags.json) {
    output.write(`${JSON.stringify({ schemaVersion: 1, home: subletHome(), settingsFile: resolved.file, config: configPath(), settings: rows, network }, null, 2)}\n`);
    return EXIT.OK;
  }
  output.write(`\n${BRAND} agent settings (flag > env > ${resolved.file} > default)\n\n`);
  for (const row of rows) {
    output.write(`${padRight(row.key, 16)} ${padRight(row.value == null ? '-' : String(row.value), 44)} ${padRight(row.source, 8)} ${row.env}\n`);
  }
  output.write(`\nnetwork\n`);
  output.write(`${padRight('HTTPS_PROXY', 16)} ${network.httpsProxy || '-'}\n`);
  output.write(`${padRight('HTTP_PROXY', 16)} ${network.httpProxy || '-'}\n`);
  output.write(`${padRight('NO_PROXY', 16)} ${network.noProxy.join(',') || '-'}\n`);
  output.write(`${padRight('CA certificates', 16)} ${network.extraCaCerts || 'system default'}\n`);
  return EXIT.OK;
}

export async function cmdLogout(flags: GlobalFlags, logger: Logger): Promise<number> {
  const path = configPath();
  const { rm } = await import('node:fs/promises');
  await rm(path, { force: true });
  logger.success('Host key removed', { config: path });
  if (flags.json) output.write(`${JSON.stringify({ ok: true, config: path })}\n`);
  return 0;
}

export function globalHelp(): string {
  return [
    `${BRAND} GPU Terminal Agent v${VERSION}`,
    '',
    'Usage: sublera <command> [options]',
    '',
    'Commands:',
    '  login                 Link this computer to your Sublera account (opens the website)',
    '  doctor                Scan GPU, server, sleep guard, and llama.cpp',
    '  start [code]          Connect and serve (connects this computer on the first run); with a code, serve that request',
    '  host [model]          Serve a model with no request: per 1M tokens, plus hourly rentals of the GPU.',
    '                        No model: pick from a list. --list prints the model ids',
    '  connect <url>         Bridge Sublera to your own running llama-server / vLLM / SGLang endpoint',
    '  wrap -- <cmd...>      Launch your own custom llama-server command and bridge it to Sublera',
    '  jobs                  Browse and claim buyer requests from the terminal',
    '  status                Show this host, wallet, and every active booking',
    '  health [live|ready]    Local fresh process/serving readiness (JSON; no server attestation)',
    '  storage [status|prune] Inspect storage; prune previews old partials (--force applies)',
    '  config [show|path]    Show the settings in use and where each came from',
    '  logout                Remove the saved host key',
    '',
    'Core options:',
    '  --key <key>           Host key (sh_...) instead of the saved key',
    `  --server <url>        Central server (default: ${DEFAULT_SERVER})`,
    '  --ws-path <path>      Tunnel path (default: /tunnel)',
    '  --simulation          Test the full pipe without a GPU or GGUF',
    '  --model <url|path>    Load a model on start',
    '  --ctx <tokens>        Locked context window (default: 8192)',
    '  --slots <n>           Parallel slots (public mode default: 4)',
    '  --price <usd>         Public price per 1M output tokens',
    '  --price-in <usd>      Public price per 1M input tokens',
    '  --price-out <usd>     Public price per 1M output tokens',
    '  --price-hour <usd>    host/connect/wrap: price per hour for full GPU (default 0.50, 0 = none)',
    '  --upstream-key <key>  connect/wrap: Bearer API key for your local llama-server / vLLM',
    '  --model-file <path>   connect/wrap: local .gguf path to hash for SHA-256 verification',
    '  --model-name <name>   connect/wrap: display model ID if not read from /v1/models',
    '  --gpu <name>          Correct a wrongly detected GPU name',
    '  --vram <mb>           Correct detected VRAM in MB',
    '  --tok-s <n>           Advertised tokens/sec',
    '  --fix                 Download llama-server when doctor needs it',
    '  --require-checksum    Fail if llama-server has no published SHA-256',
    '  --no-browser          login: print the link instead of opening a browser',
    '  --non-interactive     Never prompt or start device login; requires a configured host key',
    '  --drain-timeout <ms>  SIGTERM inference grace period (default 30000, max 300000)',
    '  --claim <request-id>  Claim a board request non-interactively',
    '  --json                Machine-readable output',
    '  --verbose             Debug logs (same as --log-level debug)',
    '  --log-level <level>   debug, info, warn, error, or silent',
    '  --log-file <path|off> Agent log file (start/host/jobs default: ~/.sublet/logs/agent.log)',
    '  --no-color            Disable ANSI colors',
    '  --no-install          Do not auto-download llama-server',
    '  --once                Exit after the first public job (testing)',
    '  --help, --version',
    '',
    'Examples:',
    '  sublera login',
    '  sublera login --key sh_...          (machines without a browser)',
    '  sublera doctor --fix',
    '  sublera start',
    '  sublera start r_abc123             (the command from Take on the website)',
    '  sublera start --simulation --gpu "RTX 4060" --vram 8188',
    '  sublera host https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf --price 0.25 --price-hour 0.5',
    '  sublera connect http://127.0.0.1:8080 --upstream-key <key> --model-file /root/model.gguf --price 0.15 --price-hour 0',
    '  sublera wrap --price 0.15 --price-hour 0 -- ./build/bin/llama-server -m /root/model.gguf -fa on --port 8080',
    '  sublera jobs',
    '',
    'Supported hosting settings can also come from SUBLERA_* variables or',
    'legacy SUBLET_* aliases (SUBLERA_* wins when both are set).',
    '~/.sublet/agent.json (see: sublera config). Proxies: HTTPS_PROXY, NO_PROXY,',
    'NODE_EXTRA_CA_CERTS. Exit codes: 0 ok, 1 error, 2 usage, 130 Ctrl+C, 143 SIGTERM.',
  ].join('\n');
}
