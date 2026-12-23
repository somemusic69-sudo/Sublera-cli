# Changelog

All notable changes to `sublera-cli` (formerly `sublet-cli`) are listed here. The project follows
[Semantic Versioning](https://semver.org/). The stable surface is: command
names, flags, `SUBLET_*` variables, `agent.json` keys, exit codes, the
`--json` output of `doctor` and `config` (versioned by `schemaVersion`), and
the files under `~/.sublet`. A change to any of these needs a major version.

## [1.8.1] - 2026-12-23

### Fixed
- Omit `logprobs` / `top_logprobs` on streaming requests that include `tools` so `llama-server` no longer
  rejects agent tool-call requests with HTTP 400 (`logprobs is not supported with tools + stream`).
  Normal chat and hidden model-verification checks continue sending `logprobs` as before.
- Auto-retry once without `logprobs` or `reasoning_effort` if an upstream server rejects either optional
  parameter with HTTP 400.

## [1.8.0] - 2026-12-23

### Added
- Native OpenAI agent & thinking-model pass-through: forwards `tools`, `tool_choice`, `parallel_tool_calls`,
  `response_format`, `stop`, `top_p`, `presence_penalty`, `frequency_penalty`, `seed`, `reasoning_effort`,
  and `tool`/`assistant` tool-call message fields to `llama-server` / `vLLM` / `SGLang`.
- Streams native `reasoning_content` (`r`) and `tool_calls` (`tc`) channels separately over the tunnel
  (paired with Sublera server support for 128k output tokens and 600k-token prompts).
- Raised inference stream timeout to 30 minutes and output buffer cap to 32 MB for long reasoning/coding runs.

## [1.7.1] - 2026-12-23

### Fixed
- Forward `delta.reasoning_content` / `delta.reasoning` wrapped in `<think>...</think>` so thinking models
  (Qwen3, Qwen4, DeepSeek-R1, GLM-5, vLLM, SGLang) pass Sublera benchmarks and stream full output cleanly
  without requiring `--reasoning-format none`.
- Surface the last few lines of wrapped server stderr directly in the terminal when `sublera wrap` exits
  during startup.

## [1.7.0] - 2026-12-23

### Added
- `sublera connect <url>` attaches Sublera to an already-running OpenAI-compatible inference server
  (`llama-server`, custom forks like `llama-mtp` or `ik_llama.cpp`, `vLLM`, or `SGLang`) with optional
  `--upstream-key`, `--model-file` (for local SHA-256 hashing), `--model-name`, `--price`, and `--price-hour`.
- `sublera wrap [flags] -- <command...>` spawns your own server command with all custom flags intact
  (`-fa on`, KV cache quantization, custom `.jinja` templates, native GPU builds) and bridges it cleanly
  to Sublera while stopping the wrapped process on exit.

### Fixed
- `sublera host --price 0` now advertises `$0.00` input price instead of applying a `$0.01` floor.
- Suppressed false-positive "another process is using GPU memory" warnings while bridging an external server.

## [1.6.1] - 2026-12-22

### Fixed
- `sublera jobs --claim` and `sublera start <code>` stop waiting when the renter declines the offer, picks
  another host, or the request is cancelled or expires. Before, the terminal waited until Ctrl+C. Servers that
  do not yet send that notice are asked every few seconds instead.
- `sublera health` says the agent is not running instead of printing a missing-file error.
- An empty `sublera jobs` list points at the Market page. `/board/new` no longer exists.
- Messages that ask for a host key name `SUBLERA_KEY`. `SUBLET_KEY` still works.

### Changed
- Node.js 22 or newer is required. The `tar` package that unpacks llama.cpp only publishes security fixes
  for its version 8 line, and that line needs Node 22. `ws` is updated too.

## [1.6.0] - 2026-11-20

### Added
- `sublera host` without a model shows the models a host can serve: their size, the VRAM they need, whether
  they fit this GPU, and how many GPUs host each one now with their lowest prices. The host picks one by
  number or id, then types both prices (Enter keeps the default). A model too big for the GPU asks first.
  The menu ends with the command that does the same next time.
- `sublera host <id>` takes a model id from the server's list, such as `llama-3.1-8b`, instead of a URL.
- `sublera host --list` prints that list; with `--json` for scripts.

## [1.5.1] - 2026-11-19

### Added
- `load_failed` carries `code` when the engine is the cause: `engine_unavailable` when no llama.cpp
  build can run, and `cpu_on_gpu` when only a CPU build runs on a computer with a GPU. The website
  uses it to show the host the fix instead of a cut-off error.

## [1.5.0] - 2026-11-19

### Added
- `hello` and `heartbeat` carry `engine`: the kind of llama-server build (CUDA, Vulkan, ROCm, Metal,
  CPU or a host's own build), its llama.cpp release, and whether it runs on the GPU. The server can
  then compare model checks between hosts that run the same build.

### Changed
- Each CLI version installs one llama.cpp release: official builds of `b12503` and portable builds of
  `engine-b12503`. Before, a new install took the newest llama.cpp pre-release, so hosts ran
  different, untested engines. An engine from another release is replaced at the next install and
  kept until its replacement runs.
- On a computer with a GPU, an engine that can run only on the CPU no longer loads models, and
  `doctor` fails instead of warning. Before, such a host served at CPU speed while it showed its GPU
  to buyers. `SUBLERA_LLAMA_VARIANT=cpu` allows serving on the CPU.

## [1.4.0] - 2026-11-19

### Added
- The engine installer tries a list of llama.cpp builds for the GPU and keeps the first one that
  starts and finds the GPU: CUDA 12 and 13 (chosen by NVIDIA driver and GPU generation), Vulkan,
  ROCm for AMD on Linux, and CPU last. Linux and Windows arm64 builds are now used on arm64.
- Portable Linux x64 builds (glibc 2.28 or newer; CUDA 12.4 with native code for compute
  capability 5.0 to 9.0 and the CUDA runtime included, NVIDIA driver 525 or newer) for older GPU
  images, built from official llama.cpp tags by the new Engine workflow and published as
  `engine-<tag>` releases. This version asks for `engine-b12503`.
- CUDA builds are chosen by NVIDIA driver and GPU: a build is skipped when the driver is too old
  for it, or when it has no native code for the GPU and the driver cannot compile its PTX.
- A downloaded build that cannot run is deleted and not downloaded again for 7 days;
  `doctor --fix` tries it again.
- `SUBLERA_LLAMA_VARIANT` tries only one kind of build.
- On Linux, `doctor` shows the glibc version, NVIDIA driver and compute capability, and whether
  Vulkan and ROCm were found.

### Fixed
- On Linux, the CUDA runtime libraries were installed in a different folder from the CUDA backend,
  so the CUDA build ran on the CPU without a message. They are now next to `llama-server`.
- An engine that starts but whose GPU backend finds no GPU is no longer reported ready.
- Official builds that need a newer glibc, a Vulkan build without a Vulkan driver, and a CUDA build
  for a driver that is too old are skipped without a download, and the reason is shown.
- `doctor --fix` replaces an installed engine that cannot start instead of only reporting it. While
  the agent runs, it reports the installed engine without changing it.
- GitHub API errors such as the rate limit are reported, not shown as a missing build.
- Loader errors (`GLIBC_x not found`, a missing `libcuda.so.1` or `libvulkan.so.1`) are explained.
- llama.cpp publishes its builds as pre-releases, so the release list is read first.

## [1.3.2] - 2026-11-18

### Fixed
- Check that llama-server can start before marking it ready, and report incompatible system libraries to hosts.

## [1.3.1] - 2026-11-18

### Fixed
- Keep cached models with the same filename from different sources separate and preserve existing model files until a verified replacement is ready.
- Validate model download sizes and resumed ranges before accepting downloaded bytes.
- Run the end-to-end test with verified test email signup, isolated credentials, and a local in-memory server; refuse production URLs.

## [1.3.0] - 2026-11-14

First release as `sublera-cli` (formerly `sublet-cli`).

### Changed
- The default server is now `https://sublera.com` (was `https://sublet.duckdns.org`).
  `--server`, `SUBLERA_SERVER` and saved configs still choose another one.

### Security
- The device-login link from the server is opened only when it is on the
  server's own origin. On Windows it is opened through `rundll32.exe` by full
  path instead of `cmd /c start`, so a link can no longer run commands.
- Plain-http servers are refused unless they are on this machine, because the
  host key travels in every request. `SUBLERA_ALLOW_HTTP=1` allows a test server
  on a trusted network.
- Server text in the login prompt is printed without control characters.

### Fixed
- `start <code>` and `jobs` no longer exit when a different booking appears. They
  exit when their own booking has ended and no other booking uses the GPU.
- A booking that ended is no longer added back (and its earnings counted twice)
  by a status answer from before the end. The server's clock decides whether a
  listed booking is over.
- A load for another request is refused with "Host is busy" while a loaded request
  is still in its model check or a benchmark runs, instead of restarting
  llama-server or replacing that request.
- `start <code>` and `jobs` also keep running while another request on this host
  is claimed, loading or in its model check.
- A booking the agent learns about from the status poll now keeps the machine awake.
- A booking frame no longer clears the busy flag of a model load in progress.
- llama-server is restarted when the slot count changes, but only when no job or
  other booking uses it; otherwise the agent keeps it and logs a warning.
- A load for the file that is already running with the same settings reuses
  llama-server and skips the VRAM check, which counted the loaded model twice.
  A load that would replace the model under other bookings or public buyers is refused.
- The saved booking keeps the slot count of its load instead of 1.
- Per-token earnings are no longer overwritten on the dashboard when a booking starts.
- `--help` named `~/.sublera` for logs and `agent.json`; the files are in `~/.sublet`.
- Update the CI packed-package smoke test to install `sublera-cli` and exercise
  both the new `sublera` executable and the legacy `sublet` alias.
- Refuse linked model roots before pruning; concurrent instance-lock release
  shares one operation and cannot unlink a later owner's lock.
- Correct download budgets when an obsolete partial must be restarted.
- Serialize engine installation per home, protect `doctor --fix` with instance
  ownership, use unique staging directories and atomic manifest writes, and
  attempt rollback when replacement installation fails.
- Keep instance ownership until pending message handlers settle; clean up jobs
  after wake-lock acquisition failures and suppress work/output after stop or
  cancellation. Reject contradictory or malformed readiness snapshots.
- Attempt all shutdown cleanup steps even if one fails, retaining ownership
  through pending handlers and final state/health writes before reporting errors.

### Added
- Sublera branding, local package name `sublera-cli`, and `sublera` executable
  aliases. Legacy executables and `SUBLET_*` environment names remain supported;
  `SUBLERA_*` names take precedence. The default `.sublet` data directory and
  repository identity are unchanged.
- Several bookings at once on one loaded model: speed seats (a reserved tok/s)
  side by side, a full-GPU rental, and per-token buyers in public mode. Each
  booking has its own end timer, and a `reject` ends only its own request.
  Bookings on the loaded model are accepted without a `load` frame.
- `--price-hour <usd>` (`SUBLERA_PRICE_HOUR`, legacy `SUBLET_PRICE_HOUR`,
  `agent.json` key `priceHour`, 0 to 50): the price per hour for the full GPU in
  `sublera host`. It is sent as `priceHourUsd` in `hello` (default 0.50; `start`
  and `jobs` send 0). The server sets seat prices from it.
- The dashboard shows every rental and its reserved speed, the one that ends
  first, and the hourly price in public mode. Earnings are per-token earnings
  plus the time share of every booking. `sublera status` lists every booking.
- `state.json` saves every booking in a `bookings` list, and a restart restores
  all of them with their slot count. Files with the old single `booking` field
  are still read.
- The agent reads `activeRequests` from `/api/agent/me` and falls back to
  `activeRequest` on older servers. Bookings the server no longer lists are dropped.
- Exclusive `SUBLET_HOME` ownership for serving agents and storage maintenance.
  A lock left by a process that is no longer running is taken over, so an agent
  restarted after a crash restores its booking; a live or unreadable owner's lock
  is refused with recovery instructions.
- Local `health [live|ready]` snapshots, bounded SIGTERM inference drain, and
  `storage status|prune` with dry-run-by-default pruning of old partial files.
- Operational regression tests for cross-process ownership, cancellation,
  reconnect readiness and safe maintenance. Async server message errors are
  caught; busy hosts refuse conflicting model loads/new inference.
- Storage guards: model-cache downloads default to a 20 GiB budget and preserve
  5 GiB disk headroom, configurable through `SUBLET_MODEL_CACHE_GB` and
  `SUBLET_MIN_FREE_DISK_GB`. Partial files count; existing data is not evicted.
- Engine archive/cache limits, bounded tar extraction/link materialization,
  and staging-space preflight checks. Model downloads serialize within one
  process to avoid spending the same budget concurrently.


### Added
- **Corporate proxy support.** `HTTPS_PROXY`, `HTTP_PROXY`, and `NO_PROXY`
  (upper or lower case) now apply to every outbound connection: API calls,
  model and engine downloads, and the WebSocket tunnel (HTTP CONNECT, with
  `user:password@` proxy login). `127.0.0.1`/`localhost` (llama-server) is
  never proxied. `NODE_EXTRA_CA_CERTS` adds a corporate root CA. Proxy
  passwords are never printed.
- **Configuration without flags.** Supported settings can come from a `SUBLET_*`
  environment variable or `~/.sublet/agent.json` (override the path with
  `SUBLET_CONFIG`). Precedence: flag > environment > file > default. Unknown
  keys and bad values are errors, not silently ignored.
- **`sublet config`** shows the settings in use and where each one came from;
  `sublet config path` prints the settings file path. `--json` supported.
- **Agent log file.** `start`, `host`, and `jobs` write JSON lines to
  `~/.sublet/logs/agent.log`, rotated at 10 MB with 5 old files kept.
  `--log-file <path|off>`, `--log-level <level>`.
- **Documented exit codes:** 0 ok, 1 runtime error, 2 usage or settings error,
  130 Ctrl+C, 143 SIGTERM.
- `doctor` reports the network path (direct or proxy) and the extra CA file;
  `doctor --json` now includes `schemaVersion` and `agentVersion`.
- Release gate (`npm run check`, `scripts/check-package.mjs`), a tag-driven
  release workflow with npm provenance, and Dependabot.
- **Engine self-check.** After every model load the agent asks the engine one
  fixed question twice at temperature 0 and compares the token probabilities;
  after a crash restart it compares against the load-time answer. A difference
  is logged as a diagnostic warning, not a hardware diagnosis or attestation.
  Incomplete or invalid evidence is inconclusive. It never stops a booking,
  and a buyer's job cancels it.

### Changed
- A model already on disk is hashed again before it is served (once per agent
  run). Before, a booking trusted the sidecar file and reported "hash-checked"
  without hashing. A measured expected-hash mismatch triggers a replacement
  download without first deleting the old model; IO errors preserve the file.
- Model `verified` means a valid reference hash matched, not just that hashing
  completed. Local checks do not authenticate a hostile host.
- Streaming requires an explicit `[DONE]` marker, rejects malformed JSON and
  token counts, bounds buffers/output, and releases the response reader.
- Added unattended `--non-interactive` operation, server-scoped saved keys,
  nested secret redaction, and serialized atomic state/config writes.
- llama.cpp's environment settings (`LLAMA_ARG_*`, `LLAMA_LOG_*`,
  `LLAMA_API_KEY`) no longer reach `llama-server`.
- `start` and `doctor` say so when the engine is the host's own build
  (`LLAMA_SERVER` or `PATH`) instead of the one Sublet installs.
- Host keys, API keys, bearer tokens, and `token=` parameters are redacted from
  every log line, on screen and on disk.
- `status` shows HELD only when the server marks the host as held (with the
  server's reason), never from the reliability number alone.
- The tunnel refuses server frames over 16 MB.
- Minimum Node.js is now 20.18.1 (needed by `undici`, used for proxies).
- The npm package no longer ships source maps.

## [1.2.2] - 2026-11-09

### Added
- Shared bookings: llama-server starts with the slot count the server sends.

### Fixed
- A benchmark load is shown as a benchmark, not as a buyer request.
- `--gpu`/`--vram` apply to `jobs` and `doctor`; an unknown VRAM size is shown as unknown.

## [1.2.1] - 2026-11-09

### Changed
- HELD is shown only when the server holds the host.

## [1.2.0] - 2026-11-09

- First public beta on npm.

[Unreleased]: https://github.com/somemusic69-sudo/Sublera-cli/compare/v1.3.2...HEAD
[1.3.2]: https://github.com/somemusic69-sudo/Sublera-cli/releases/tag/v1.3.2
[1.3.1]: https://github.com/somemusic69-sudo/Sublera-cli/releases/tag/v1.3.1
[1.3.0]: https://github.com/somemusic69-sudo/Sublera-cli/releases/tag/v1.3.0
