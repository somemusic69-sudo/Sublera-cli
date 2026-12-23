import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import test from 'node:test';
import { ExternalRunner, normalizeUpstreamUrl, parseWrappedCommand } from '../src/engine/externalRunner.js';
import { parseArgv } from '../src/index.js';
import { streamChat } from '../src/network/streamProxy.js';

test('parseWrappedCommand extracts host, port, api key, model file, context, and slots from custom llama-server args', () => {
  const parsed = parseWrappedCommand([
    './build/bin/llama-server',
    '-m', '/root/models/glm53-cyber/GLM-5.3-Flash-CYBER-Q4_K_M-MTP.gguf',
    '-c', '676000',
    '-fa', 'on',
    '-ctk', 'q4_0',
    '-ctv', 'q4_0',
    '-b', '2048',
    '-ub', '512',
    '-np', '2',
    '--host', '0.0.0.0',
    '--port', '8080',
    '--api-key', 'local-secret-123',
    '--jinja',
    '--chat-template-file', '/root/glm53-fixed.jinja',
  ]);
  assert.equal(parsed.binary, './build/bin/llama-server');
  assert.equal(parsed.url, 'http://127.0.0.1:8080');
  assert.equal(parsed.boundWildcard, true);
  assert.equal(parsed.apiKey, 'local-secret-123');
  assert.equal(parsed.modelFile, '/root/models/glm53-cyber/GLM-5.3-Flash-CYBER-Q4_K_M-MTP.gguf');
  assert.equal(parsed.slots, 2);
  assert.equal(parsed.context, 338000);
});

test('normalizeUpstreamUrl strips trailing slashes and /v1 suffix', () => {
  assert.equal(normalizeUpstreamUrl('http://127.0.0.1:8080/v1/'), 'http://127.0.0.1:8080');
  assert.equal(normalizeUpstreamUrl('127.0.0.1:9000'), 'http://127.0.0.1:9000');
  assert.throws(() => normalizeUpstreamUrl('ftp://127.0.0.1:8080'));
});

test('parseArgv supports connect and wrap with -- passthrough', () => {
  const c = parseArgv(['connect', 'http://127.0.0.1:8080', '--upstream-key', 'k123', '--model-file', '/models/a.gguf', '--price', '0', '--price-hour', '0']);
  assert.equal(c.command, 'connect');
  assert.equal(c.flags.positionals[0], 'http://127.0.0.1:8080');
  assert.equal(c.flags.upstreamKey, 'k123');
  assert.equal(c.flags.modelFile, '/models/a.gguf');
  assert.equal(c.flags.price, 0);
  assert.equal(c.flags.priceHour, 0);

  const w = parseArgv(['wrap', '--price', '0.2', '--', './build/bin/llama-server', '-m', '/models/glm.gguf', '-fa', 'on', '--port', '8080']);
  assert.equal(w.command, 'wrap');
  assert.equal(w.flags.price, 0.2);
  assert.deepEqual(w.flags.positionals, ['./build/bin/llama-server', '-m', '/models/glm.gguf', '-fa', 'on', '--port', '8080']);
});

test('ExternalRunner connects with Bearer auth, reads /props + /v1/models, and streams chat completions', async () => {
  const secret = 'test-upstream-secret';
  const server = createServer((req, res) => {
    if (req.headers.authorization !== `Bearer ${secret}`) {
      res.writeHead(401, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: 'unauthorized' }));
      return;
    }
    if (req.url === '/health') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok' }));
      return;
    }
    if (req.url === '/props') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ total_slots: 4, default_generation_settings: { n_ctx: 32768 }, model_path: '/models/GLM-5.3-Flash-CYBER-Q4_K_M-MTP.gguf' }));
      return;
    }
    if (req.url === '/v1/models') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ data: [{ id: 'GLM-5.3-Flash-CYBER-Q4_K_M-MTP' }] }));
      return;
    }
    if (req.url === '/v1/chat/completions' && req.method === 'POST') {
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: 'hello' }, logprobs: { content: [{ token: 'hello', logprob: -0.1, top_logprobs: [{ token: 'hello', logprob: -0.1 }] }] } }] })}\n\n`);
      res.write(`data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 5, completion_tokens: 1, total_tokens: 6 } })}\n\n`);
      res.write('data: [DONE]\n\n');
      res.end();
      return;
    }
    res.writeHead(404).end();
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = (server.address() as { port: number }).port;
  const baseUrl = `http://127.0.0.1:${port}`;
  try {
    const unauth = new ExternalRunner({ url: baseUrl, healthTimeoutMs: 1_500 });
    await assert.rejects(unauth.start(), /401|403|authentication/i);

    const runner = new ExternalRunner({ url: `${baseUrl}/v1`, apiKey: secret });
    const info = await runner.start();
    assert.equal(runner.status, 'ready');
    assert.equal(info.modelId, 'GLM-5.3-Flash-CYBER-Q4_K_M-MTP');
    assert.equal(info.context, 32768);
    assert.equal(info.slots, 4);
    assert.equal(info.modelPath, '/models/GLM-5.3-Flash-CYBER-Q4_K_M-MTP.gguf');

    const chunks: string[] = [];
    const positions: unknown[] = [];
    const streamed = await streamChat(runner.url, {
      jobId: 'j1',
      messages: [{ role: 'user', content: 'hi' }],
      maxTokens: 16,
      temperature: 0.2,
      model: info.modelId!,
    }, {
      apiKey: runner.apiKey,
      onChunk: (text, pos) => { chunks.push(text); positions.push(...pos); },
    });
    assert.equal(streamed.text, 'hello');
    assert.equal(chunks.join(''), 'hello');
    assert.equal(positions.length, 1);
    await runner.stop();
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('streamChat forwards delta.reasoning_content wrapped in <think> tags for thinking models', async () => {
  const mkResponse = (events: string[]) => new Response(
    new ReadableStream({
      start(controller) {
        const enc = new TextEncoder();
        for (const e of events) controller.enqueue(enc.encode(`data: ${e}\n\n`));
        controller.close();
      },
    }),
    { status: 200, headers: { 'content-type': 'text/event-stream' } },
  );

  // Case 1: reasoning_content followed by content
  const chunks1: string[] = [];
  const res1 = await streamChat('http://127.0.0.1:8080', {
    jobId: 'think1', messages: [{ role: 'user', content: '2+2' }], maxTokens: 32, temperature: 0.2,
  }, {
    fetchImpl: async () => mkResponse([
      JSON.stringify({ choices: [{ delta: { reasoning_content: 'Adding 2 and 2' }, logprobs: { content: [{ token: 'Adding', logprob: -0.2, top_logprobs: [{ token: 'Adding', logprob: -0.2 }] }] } }] }),
      JSON.stringify({ choices: [{ delta: { reasoning_content: ' gives 4.' } }] }),
      JSON.stringify({ choices: [{ delta: { content: '4' } }] }),
      JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 4, completion_tokens: 8, total_tokens: 12 } }),
      '[DONE]',
    ]),
    onChunk: (t) => chunks1.push(t),
  });
  assert.equal(res1.text, '<think>\nAdding 2 and 2 gives 4.\n</think>\n\n4');
  assert.equal(chunks1.join(''), '<think>\nAdding 2 and 2 gives 4.\n</think>\n\n4');

  // Case 2: max_tokens hit during thinking (reasoning_content only, like a 96-token benchmark)
  const chunks2: string[] = [];
  const res2 = await streamChat('http://127.0.0.1:8080', {
    jobId: 'think2', messages: [{ role: 'user', content: 'bench' }], maxTokens: 96, temperature: 0.7,
  }, {
    fetchImpl: async () => mkResponse([
      JSON.stringify({ choices: [{ delta: { reasoning_content: 'Step 1...' } }] }),
      JSON.stringify({ choices: [{ delta: { reasoning_content: ' Step 2...' } }] }),
      JSON.stringify({ choices: [{ delta: {}, finish_reason: 'length' }], usage: { prompt_tokens: 10, completion_tokens: 96, total_tokens: 106 } }),
      '[DONE]',
    ]),
    onChunk: (t) => chunks2.push(t),
  });
  assert.equal(res2.text, '<think>\nStep 1... Step 2...\n</think>');
  assert.ok(chunks2.length >= 2);
});

test('ExternalRunner surfaces stderr output when wrapped server exits during startup', async () => {
  const runner = new ExternalRunner({
    url: 'http://127.0.0.1:59999',
    wrapCommand: [process.execPath, '-e', 'console.error("missing gguf checkpoint"); process.exit(1);'],
    healthTimeoutMs: 5_000,
  });
  await assert.rejects(runner.start(), /missing gguf checkpoint/);
});
