import * as crypto from 'crypto';
import * as fs from 'fs';
import * as http from 'http';
import * as os from 'os';
import * as path from 'path';
import { fileURLToPath } from 'url';
import { AnthropicNativeBridge, AnthropicTransport, OpenAiChatRequest } from './anthropicBridge';
import { ClaudeEffortLevel, ClaudeUsageStats, Controller, RunClaudePromptResult } from './controller';
import { redactTokens } from './core';

export const DEFAULT_BRIDGE_PORT = 24189;
const MAX_BRIDGE_BODY_BYTES = 32 * 1024 * 1024; // 32 MB (supports multiple high-res base64 images)
const SESSION_CACHE_TTL_MS = 2 * 60 * 60 * 1000; // 2 hours
const SESSION_CACHE_MAX = 100;
const IMAGE_CACHE_TTL_MS = 6 * 60 * 60 * 1000; // 6 hours

export interface BridgeHandle {
  readonly port: number;
  stop(): Promise<void>;
}

interface ChatMessage {
  role?: string;
  content?: unknown;
}

interface ChatCompletionRequest {
  model?: unknown;
  messages?: unknown;
  stream?: unknown;
  reasoning_effort?: unknown;
}

const BRIDGE_MODELS = [
  { id: 'claude-sonnet', object: 'model', created: 1735084800, owned_by: 'tailswap' },
  { id: 'claude-opus', object: 'model', created: 1735084800, owned_by: 'tailswap' },
  { id: 'claude-haiku', object: 'model', created: 1735084800, owned_by: 'tailswap' },
];

export function mapBridgeModel(raw: unknown): { cliModel: string; displayModel: string } {
  const s = typeof raw === 'string' ? raw.trim().toLowerCase() : '';
  if (s.includes('opus')) return { cliModel: 'opus', displayModel: 'claude-opus' };
  if (s.includes('haiku')) return { cliModel: 'haiku', displayModel: 'claude-haiku' };
  return { cliModel: 'sonnet', displayModel: 'claude-sonnet' };
}

export function mapReasoningEffort(raw: unknown): ClaudeEffortLevel | undefined {
  const s = typeof raw === 'string' ? raw.trim().toLowerCase() : '';
  if (!s) return undefined;
  if (s === 'minimal' || s === 'low') return 'low';
  if (s === 'medium') return 'medium';
  if (s === 'high') return 'high';
  if (s === 'xhigh') return 'xhigh';
  if (s === 'max' || s === 'ultra') return 'max';
  return undefined;
}

function bridgeImageDir(): string {
  return path.join(os.tmpdir(), 'tailswap-images');
}

function extForMime(mime: string): string {
  const m = mime.toLowerCase().trim();
  if (m.includes('jpeg') || m.includes('jpg')) return 'jpg';
  if (m.includes('webp')) return 'webp';
  if (m.includes('gif')) return 'gif';
  if (m.includes('bmp')) return 'bmp';
  if (m.includes('svg')) return 'svg';
  return 'png';
}

function pruneOldImages(dir: string): void {
  try {
    const cutoff = Date.now() - IMAGE_CACHE_TTL_MS;
    for (const entry of fs.readdirSync(dir)) {
      const full = path.join(dir, entry);
      try {
        const stat = fs.statSync(full);
        if (stat.isFile() && stat.mtimeMs < cutoff) fs.unlinkSync(full);
      } catch {
        /* ignore */
      }
    }
  } catch {
    /* ignore */
  }
}

function saveBase64Image(mime: string, base64Data: string, dir: string): string | undefined {
  const cleaned = base64Data.replace(/\s+/g, '');
  if (!cleaned) return undefined;
  let buf: Buffer;
  try {
    buf = Buffer.from(cleaned, 'base64');
  } catch {
    return undefined;
  }
  if (buf.length === 0) return undefined;
  fs.mkdirSync(dir, { recursive: true });
  pruneOldImages(dir);
  const hash = crypto.createHash('sha256').update(buf).digest('hex').slice(0, 16);
  const filePath = path.join(dir, `img-${hash}.${extForMime(mime)}`);
  if (!fs.existsSync(filePath)) {
    fs.writeFileSync(filePath, buf);
  }
  return filePath;
}

function extractImageRefFromUrl(url: string, dir: string): string | undefined {
  const trimmed = url.trim();
  if (!trimmed) return undefined;
  const dataMatch = /^data:([^;,]+);base64,([\s\S]+)$/i.exec(trimmed);
  if (dataMatch) {
    return saveBase64Image(dataMatch[1], dataMatch[2], dir);
  }
  if (/^file:\/\//i.test(trimmed)) {
    try {
      return fileURLToPath(trimmed);
    } catch {
      return trimmed;
    }
  }
  return trimmed;
}

function extractTextContent(content: unknown): string {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const part of content) {
      if (typeof part === 'string') parts.push(part);
      else if (part && typeof part === 'object' && typeof (part as { text?: unknown }).text === 'string') {
        parts.push((part as { text: string }).text);
      }
    }
    return parts.join('\n');
  }
  return '';
}

function extractImageAttachments(content: unknown, dir: string): string[] {
  if (!Array.isArray(content)) return [];
  const images: string[] = [];
  for (const part of content) {
    if (!part || typeof part !== 'object') continue;
    const p = part as Record<string, unknown>;
    // 1. OpenAI Chat Completions: { type: "image_url", image_url: { url } | string }
    //    or OpenAI Responses API: { type: "input_image", image_url: string }
    if (p.type === 'image_url' || p.type === 'input_image') {
      const rawUrl =
        typeof p.image_url === 'string'
          ? p.image_url
          : p.image_url && typeof p.image_url === 'object' && typeof (p.image_url as { url?: unknown }).url === 'string'
            ? (p.image_url as { url: string }).url
            : typeof p.url === 'string'
              ? p.url
              : '';
      const saved = extractImageRefFromUrl(rawUrl, dir);
      if (saved) images.push(saved);
      continue;
    }
    // 2. Anthropic format: { type: "image", source: { type: "base64", media_type, data } }
    if (p.type === 'image' && p.source && typeof p.source === 'object') {
      const src = p.source as Record<string, unknown>;
      if (src.type === 'base64' && typeof src.data === 'string') {
        const saved = saveBase64Image(typeof src.media_type === 'string' ? src.media_type : 'image/png', src.data, dir);
        if (saved) images.push(saved);
      } else if (typeof src.url === 'string') {
        const saved = extractImageRefFromUrl(src.url, dir);
        if (saved) images.push(saved);
      }
      continue;
    }
    // 3. Gemini inlineData format: { inlineData: { mimeType, data } }
    const inline = (p.inlineData ?? p.inline_data) as Record<string, unknown> | undefined;
    if (inline && typeof inline === 'object' && typeof inline.data === 'string') {
      const mime = typeof inline.mimeType === 'string' ? inline.mimeType : typeof inline.mime_type === 'string' ? inline.mime_type : 'image/png';
      const saved = saveBase64Image(mime, inline.data, dir);
      if (saved) images.push(saved);
    }
  }
  return images;
}

/** Extracts an existing workspace path from Antigravity's injected metadata, if present. */
export function extractWorkspaceFromMessages(messages: ChatMessage[]): string | undefined {
  for (const msg of messages) {
    const text = extractTextContent(msg.content);
    if (!text) continue;
    const cmdDir = /Command Working Directory:\s*([^\r\n]+)/i.exec(text);
    if (cmdDir && cmdDir[1]) {
      const p = cmdDir[1].trim();
      if (p && fs.existsSync(p)) return p;
    }
    const activeWs = /Active Workspaces:\s*\r?\n\s*-\s*([^\r\n]+)/i.exec(text);
    if (activeWs && activeWs[1]) {
      const p = activeWs[1].trim();
      if (p && fs.existsSync(p)) return p;
    }
  }
  return undefined;
}

function stripAntigravityWrappers(text: string): string {
  // Extract inner <USER_REQUEST> when Antigravity wraps user messages with metadata tags
  const reqMatches = [...text.matchAll(/<USER_REQUEST>\s*([\s\S]*?)\s*<\/USER_REQUEST>/gi)];
  if (reqMatches.length > 0) {
    return reqMatches.map((m) => m[1].trim()).filter(Boolean).join('\n\n');
  }
  return text.replace(/<ADDITIONAL_METADATA>[\s\S]*?<\/ADDITIONAL_METADATA>/gi, '').trim();
}

interface BridgePromptParts {
  fullPrompt: string;
  latestPrompt: string;
  firstUserText: string;
  turnCount: number;
  imageDirs: string[];
}

export function extractBridgePromptParts(messages: ChatMessage[], imageDir: string = bridgeImageDir()): BridgePromptParts {
  const usedImageDirs = new Set<string>();
  const convo = messages
    .filter((m) => m && (m.role === 'user' || m.role === 'assistant'))
    .map((m) => {
      const rawText = extractTextContent(m.content);
      const cleanText = m.role === 'user' ? stripAntigravityWrappers(rawText) : rawText.trim();
      const images = m.role === 'user' ? extractImageAttachments(m.content, imageDir) : [];
      if (images.length > 0) {
        for (const img of images) {
          if (!/^https?:\/\//i.test(img)) usedImageDirs.add(path.dirname(img));
        }
      }
      const imageBlock =
        images.length > 0
          ? `Attached image(s) — use the Read tool to view these image file(s) before answering:\n${images.map((p) => `- ${p}`).join('\n')}`
          : '';
      const combined = [cleanText, imageBlock].filter(Boolean).join('\n\n');
      return {
        role: m.role as 'user' | 'assistant',
        text: combined,
      };
    })
    .filter((m) => m.text.length > 0);

  const imageDirs = [...usedImageDirs];
  if (convo.length === 0) return { fullPrompt: '', latestPrompt: '', firstUserText: '', turnCount: 0, imageDirs };
  const firstUser = convo.find((m) => m.role === 'user')?.text ?? convo[0].text;
  const last = convo[convo.length - 1];
  if (convo.length === 1) {
    return { fullPrompt: last.text, latestPrompt: last.text, firstUserText: firstUser, turnCount: 1, imageDirs };
  }

  // Keep up to the last 6 turns of compact context before the latest user prompt (used when starting fresh or resuming fails)
  const recent = convo.slice(-7);
  const history = recent.slice(0, -1);
  if (history.length === 0) {
    return { fullPrompt: last.text, latestPrompt: last.text, firstUserText: firstUser, turnCount: convo.length, imageDirs };
  }

  const historyLines = history.map((m) => {
    const snippet = m.text.length > 1200 ? m.text.slice(0, 1200) + '…' : m.text;
    return `${m.role === 'user' ? 'User' : 'Assistant'}: ${snippet}`;
  });
  return {
    fullPrompt: `Recent conversation context:\n${historyLines.join('\n')}\n\nCurrent request:\n${last.text}`,
    latestPrompt: last.text,
    firstUserText: firstUser,
    turnCount: convo.length,
    imageDirs,
  };
}

/**
 * Builds a clean, quota-efficient prompt from OpenAI messages while stripping Antigravity's
 * massive system-prompt boilerplate (saving 10k-20k wasted input tokens per turn).
 */
export function buildBridgePrompt(messages: ChatMessage[]): string {
  return extractBridgePromptParts(messages).fullPrompt;
}

function toOpenAiUsage(usage?: ClaudeUsageStats) {
  const input = usage?.inputTokens ?? 0;
  const cacheRead = usage?.cacheReadTokens ?? 0;
  const cacheCreate = usage?.cacheCreationTokens ?? 0;
  const output = usage?.outputTokens ?? 0;
  const promptTokens = input + cacheRead + cacheCreate;
  return {
    prompt_tokens: promptTokens,
    completion_tokens: output,
    total_tokens: promptTokens + output,
    prompt_tokens_details: {
      cached_tokens: cacheRead,
    },
  };
}

function readJsonBody(req: http.IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let total = 0;
    req.on('data', (chunk: Buffer) => {
      total += chunk.length;
      if (total > MAX_BRIDGE_BODY_BYTES) {
        reject(new Error('Request body too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8').trim();
      if (!raw) {
        resolve({});
        return;
      }
      try {
        resolve(JSON.parse(raw));
      } catch {
        reject(new Error('Invalid JSON body'));
      }
    });
    req.on('error', reject);
  });
}

export interface BridgeOptions {
  port?: number;
  anthropicTransport?: AnthropicTransport;
}

/**
 * Starts a loopback-only (127.0.0.1) OpenAI-compatible HTTP bridge for agy-byom.
 * Routes /v1/chat/completions through Native Anthropic API (default — real-time streaming,
 * Antigravity-native tool_calls, multimodal vision, prompt caching, and auto-switch) with
 * automatic fallback to Claude Code CLI mode when configured or needed.
 */
export async function startOpenAiBridge(
  controller: Controller,
  portOrOpts: number | BridgeOptions = DEFAULT_BRIDGE_PORT,
): Promise<BridgeHandle> {
  const port = typeof portOrOpts === 'number' ? portOrOpts : (portOrOpts.port ?? DEFAULT_BRIDGE_PORT);
  const nativeBridge = new AnthropicNativeBridge(
    controller,
    typeof portOrOpts === 'object' ? portOrOpts.anthropicTransport : undefined,
  );
  // Reuse Claude Code CLI sessions (--resume) across turns of the same conversation so Anthropic's
  // prompt cache hits 80-95% instead of rebuilding from scratch on every reply.
  const sessionCache = new Map<string, { sessionId: string; lastUsedAt: number }>();

  const pruneSessions = (now: number) => {
    for (const [k, v] of sessionCache) {
      if (now - v.lastUsedAt > SESSION_CACHE_TTL_MS) sessionCache.delete(k);
    }
    while (sessionCache.size > SESSION_CACHE_MAX) {
      const oldestKey = sessionCache.keys().next().value;
      if (oldestKey === undefined) break;
      sessionCache.delete(oldestKey);
    }
  };

  const server = http.createServer(async (req, res) => {
    const sendJson = (status: number, body: unknown) => {
      if (res.writableEnded || res.destroyed) return;
      res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(JSON.stringify(body));
    };

    const reqUrl = new URL(req.url ?? '/', 'http://127.0.0.1');
    const pathname = reqUrl.pathname.replace(/\/+$/, '') || '/';

    if (req.method === 'GET' && pathname === '/health') {
      sendJson(200, { ok: true, service: 'tailswap-bridge', port });
      return;
    }

    if (req.method === 'GET' && (pathname === '/v1/models' || pathname === '/models')) {
      sendJson(200, { object: 'list', data: BRIDGE_MODELS });
      return;
    }

    if (req.method === 'POST' && (pathname === '/v1/chat/completions' || pathname === '/chat/completions')) {
      req.socket.setKeepAlive(true, 15_000);
      req.setTimeout(0);
      res.setTimeout(0);

      let body: ChatCompletionRequest;
      try {
        body = (await readJsonBody(req)) as ChatCompletionRequest;
      } catch (err) {
        sendJson(400, { error: { message: (err as Error).message, type: 'invalid_request_error' } });
        return;
      }

      const messages = Array.isArray(body.messages) ? (body.messages as ChatMessage[]) : [];
      const parts = extractBridgePromptParts(messages);
      if (!parts.fullPrompt) {
        sendJson(400, { error: { message: 'messages must contain at least one non-empty user message.', type: 'invalid_request_error' } });
        return;
      }

      const { cliModel, displayModel } = mapBridgeModel(body.model);
      const effort = mapReasoningEffort(body.reasoning_effort);
      const cwd = extractWorkspaceFromMessages(messages);
      const stream = body.stream === true;
      const id = `chatcmpl-${crypto.randomUUID().replace(/-/g, '').slice(0, 24)}`;
      const created = Math.floor(Date.now() / 1000);

      const headerSid = typeof req.headers['session-id'] === 'string' ? req.headers['session-id'].trim() : '';
      const sessionKey = crypto
        .createHash('sha256')
        .update(`${headerSid || parts.firstUserText}\0${cwd ?? ''}\0${cliModel}`)
        .digest('hex');

      const now = Date.now();
      pruneSessions(now);
      const cached = parts.turnCount > 1 ? sessionCache.get(sessionKey) : undefined;
      const cachedSessionId = cached && now - cached.lastUsedAt <= SESSION_CACHE_TTL_MS ? cached.sessionId : undefined;

      const abortController = new AbortController();
      // Abort & kill the spawned Claude CLI process tree if the client clicks Stop or disconnects mid-flight.
      res.on('close', () => {
        if (!res.writableEnded) abortController.abort();
      });

      const executeWithSessionReuse = async (onProgress?: (line: string) => void): Promise<RunClaudePromptResult> => {
        if (cachedSessionId) {
          const resumed = await controller.runClaudePrompt({
            prompt: parts.latestPrompt,
            model: cliModel,
            cwd,
            addDirs: parts.imageDirs,
            effort,
            permissionMode: 'bypassPermissions',
            sessionId: cachedSessionId,
            onProgress,
            signal: abortController.signal,
          });
          if (
            resumed.ok ||
            resumed.errorCode === 'aborted' ||
            !/no conversation found|session.*not found|invalid.*session/i.test(resumed.error ?? '')
          ) {
            if (resumed.sessionId) sessionCache.set(sessionKey, { sessionId: resumed.sessionId, lastUsedAt: Date.now() });
            return resumed;
          }
          // Stale or missing session on disk -> transparently retry once with compact context
          sessionCache.delete(sessionKey);
        }
        const fresh = await controller.runClaudePrompt({
          prompt: parts.fullPrompt,
          model: cliModel,
          cwd,
          addDirs: parts.imageDirs,
          effort,
          permissionMode: 'bypassPermissions',
          onProgress,
          signal: abortController.signal,
        });
        if (fresh.sessionId) sessionCache.set(sessionKey, { sessionId: fresh.sessionId, lastUsedAt: Date.now() });
        return fresh;
      };

      // If all Claude accounts are already limited, return HTTP 429 before starting SSE/JSON
      // so upstream gateways (e.g. agy-byom) can immediately fall through to another provider.
      const preflightLimitErr = controller.getPreflightLimitError();
      if (preflightLimitErr) {
        sendJson(429, {
          error: {
            message: redactTokens(preflightLimitErr),
            type: 'rate_limit_error',
            code: 'rate_limit_exceeded',
          },
        });
        return;
      }

      // Native Anthropic API mode (default): real-time SSE token streaming, Antigravity-native tool_calls,
      // direct multimodal images, 90-97% prompt caching, and automatic multi-account failover.
      // Automatically falls back to Claude CLI mode if bridgeMode='cli', or if tests injected runClaudeCli without a custom transport.
      const useNativeApi =
        controller.configStore.get().bridgeMode !== 'cli' &&
        (typeof portOrOpts === 'object' && portOrOpts.anthropicTransport
          ? true
          : !controller.hasCustomCliRunner());
      if (useNativeApi) {
        const nativeRes = await nativeBridge.handleChatCompletion({
          body: body as OpenAiChatRequest,
          cliModel,
          displayModel,
          effort,
          stream,
          id,
          created,
          res,
          signal: abortController.signal,
          sendJson,
        });
        if (nativeRes.handled) return;
      }

      if (stream) {
        res.writeHead(200, {
          'Content-Type': 'text/event-stream; charset=utf-8',
          'Cache-Control': 'no-cache, no-transform',
          Connection: 'keep-alive',
        });
        const writeChunk = (delta: Record<string, unknown>, finishReason: string | null = null) => {
          if (res.writableEnded || res.destroyed) return;
          const chunk = {
            id,
            object: 'chat.completion.chunk',
            created,
            model: displayModel,
            choices: [{ index: 0, delta, finish_reason: finishReason }],
          };
          res.write(`data: ${JSON.stringify(chunk)}\n\n`);
        };
        const writeUsageChunk = (usage?: ClaudeUsageStats) => {
          if (res.writableEnded || res.destroyed) return;
          const chunk = {
            id,
            object: 'chat.completion.chunk',
            created,
            model: displayModel,
            choices: [],
            usage: toOpenAiUsage(usage),
          };
          res.write(`data: ${JSON.stringify(chunk)}\n\n`);
        };

        // Emit initial role frame + periodic SSE keepalives so agy-byom/Antigravity never drop idle streams
        writeChunk({ role: 'assistant', content: '' }, null);
        const startedAt = Date.now();
        let lastProgressAt = startedAt;
        const fmtElapsed = (ms: number): string => {
          const totalSec = Math.max(0, Math.floor(ms / 1000));
          const m = Math.floor(totalSec / 60);
          const s = totalSec % 60;
          return `${m}:${String(s).padStart(2, '0')}`;
        };
        const emitProgressLine = (rawLine: string) => {
          const clean = redactTokens(rawLine).trim();
          if (!clean) return;
          lastProgressAt = Date.now();
          if (clean.startsWith('**TailSwap**')) {
            writeChunk({ reasoning_content: `${clean}\n\n` }, null);
            return;
          }
          const body = clean.replace(/^[•\-*]\s+/, '');
          const elapsed = fmtElapsed(lastProgressAt - startedAt);
          if (body.includes('\n')) {
            writeChunk({ reasoning_content: `- \`${elapsed}\` ${body}\n` }, null);
          } else {
            writeChunk({ reasoning_content: `- \`${elapsed}\` ${body}\n` }, null);
          }
        };
        const keepAlive = setInterval(() => {
          if (res.writableEnded || res.destroyed) return;
          res.write(': keepalive\n\n');
          if (Date.now() - lastProgressAt >= 45_000) {
            emitProgressLine('*Still running current step…*');
          }
        }, 10_000);
        keepAlive.unref?.();

        try {
          const runRes = await executeWithSessionReuse(emitProgressLine);
          const text = redactTokens(
            runRes.ok
              ? runRes.result || '(empty response)'
              : runRes.error || runRes.result || 'Claude CLI failed without a response.',
          );
          writeChunk({ content: text }, null);
          writeChunk({}, 'stop');
          writeUsageChunk(runRes.usage);
          if (!res.writableEnded && !res.destroyed) {
            res.write('data: [DONE]\n\n');
            res.end();
          }
        } catch (err) {
          const msg = redactTokens((err as Error).message || 'Claude CLI error');
          writeChunk({ content: `TailSwap bridge error: ${msg}` }, null);
          writeChunk({}, 'stop');
          if (!res.writableEnded && !res.destroyed) {
            res.write('data: [DONE]\n\n');
            res.end();
          }
        } finally {
          clearInterval(keepAlive);
        }
        return;
      }

      try {
        const runRes = await executeWithSessionReuse();
        if (!runRes.ok && runRes.errorCode === 'rate_limit') {
          sendJson(429, {
            error: {
              message: redactTokens(runRes.error || 'All Claude accounts are currently out of usage.'),
              type: 'rate_limit_error',
              code: 'rate_limit_exceeded',
            },
          });
          return;
        }
        const text = redactTokens(
          runRes.ok
            ? runRes.result || ''
            : runRes.error || runRes.result || 'Claude CLI failed without a response.',
        );
        sendJson(200, {
          id,
          object: 'chat.completion',
          created,
          model: displayModel,
          choices: [{ index: 0, message: { role: 'assistant', content: text }, finish_reason: 'stop' }],
          usage: toOpenAiUsage(runRes.usage),
        });
      } catch (err) {
        sendJson(502, {
          error: {
            message: redactTokens((err as Error).message || 'Claude CLI error'),
            type: 'server_error',
          },
        });
      }
      return;
    }

    sendJson(404, { error: { message: `Not found: ${pathname}`, type: 'invalid_request_error' } });
  });

  server.requestTimeout = 0;
  server.headersTimeout = 0;
  server.setTimeout(0);

  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, '127.0.0.1', () => {
      server.off('error', reject);
      resolve();
    });
  });

  const addr = server.address();
  const actualPort = typeof addr === 'object' && addr ? addr.port : port;
  controller.log.info(`TailSwap OpenAI bridge listening on http://127.0.0.1:${actualPort}/v1 (for agy-byom).`);

  return {
    port: actualPort,
    stop: async () => {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}
