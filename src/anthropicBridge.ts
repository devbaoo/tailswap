import * as crypto from 'crypto';
import * as https from 'https';
import type * as http from 'http';
import { ClaudeEffortLevel, Controller } from './controller';
import { isLimited, pickNext, redactTokens } from './core';

const ANTHROPIC_HOST = 'api.anthropic.com';
const ANTHROPIC_VERSION = '2023-06-01';
const ANTHROPIC_BETA = 'oauth-2025-04-20,claude-code-20250219,interleaved-thinking-2025-05-14';
const CLAUDE_CLI_USER_AGENT = 'claude-cli/2.1.292 (external, cli)';
const CLAUDE_CODE_SYSTEM_PREFIX = "You are Claude Code, Anthropic's official CLI for Claude.";

const DEFAULT_MODEL_MAP: Record<string, string> = {
  sonnet: 'claude-sonnet-5-6',
  opus: 'claude-opus-5-6',
  haiku: 'claude-haiku-5-5',
};

const MODEL_CACHE_TTL_MS = 30 * 60 * 1000;

export interface OpenAiToolCall {
  id?: string;
  type?: string;
  function?: { name?: string; arguments?: string };
}

export interface OpenAiMessage {
  role?: string;
  content?: unknown;
  name?: string;
  tool_call_id?: string;
  tool_calls?: OpenAiToolCall[];
}

export interface OpenAiTool {
  type?: string;
  function?: {
    name?: string;
    description?: string;
    parameters?: Record<string, unknown>;
  };
}

export interface OpenAiChatRequest {
  model?: unknown;
  messages?: unknown;
  tools?: unknown;
  tool_choice?: unknown;
  max_tokens?: unknown;
  max_completion_tokens?: unknown;
  temperature?: unknown;
  top_p?: unknown;
  stop?: unknown;
  stream?: unknown;
  reasoning_effort?: unknown;
}

export interface AnthropicUpstreamResponse {
  statusCode: number;
  headers: http.IncomingHttpHeaders;
  stream: NodeJS.ReadableStream;
  abort(): void;
}

export type AnthropicTransport = (opts: {
  path: string;
  method: 'GET' | 'POST';
  headers: Record<string, string>;
  body?: string;
  signal?: AbortSignal;
}) => Promise<AnthropicUpstreamResponse>;

export function defaultAnthropicTransport(opts: {
  path: string;
  method: 'GET' | 'POST';
  headers: Record<string, string>;
  body?: string;
  signal?: AbortSignal;
}): Promise<AnthropicUpstreamResponse> {
  return new Promise((resolve, reject) => {
    if (opts.signal?.aborted) {
      reject(new Error('Request aborted'));
      return;
    }
    const req = https.request(
      {
        hostname: ANTHROPIC_HOST,
        path: opts.path,
        method: opts.method,
        headers: opts.headers,
        timeout: 120_000,
      },
      (res) => {
        resolve({
          statusCode: res.statusCode ?? 502,
          headers: res.headers,
          stream: res,
          abort: () => {
            req.destroy();
            res.destroy();
          },
        });
      },
    );
    const onAbort = () => req.destroy(new Error('Request aborted'));
    opts.signal?.addEventListener('abort', onAbort, { once: true });
    req.on('close', () => opts.signal?.removeEventListener('abort', onAbort));
    req.on('timeout', () => req.destroy(new Error('Anthropic upstream request timed out')));
    req.on('error', reject);
    if (opts.body) req.write(opts.body);
    req.end();
  });
}

function safeJsonParseObject(raw: unknown): Record<string, unknown> {
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) return raw as Record<string, unknown>;
  if (typeof raw !== 'string' || !raw.trim()) return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : { value: parsed };
  } catch {
    return { raw };
  }
}

function convertContentPartToAnthropic(part: unknown): Record<string, unknown> | undefined {
  if (typeof part === 'string') {
    return part ? { type: 'text', text: part } : undefined;
  }
  if (!part || typeof part !== 'object') return undefined;
  const p = part as Record<string, unknown>;

  if (p.type === 'text' && typeof p.text === 'string') {
    return p.text ? { type: 'text', text: p.text } : undefined;
  }

  // OpenAI image_url / input_image
  if (p.type === 'image_url' || p.type === 'input_image') {
    const rawUrl =
      typeof p.image_url === 'string'
        ? p.image_url
        : p.image_url && typeof p.image_url === 'object' && typeof (p.image_url as { url?: unknown }).url === 'string'
          ? (p.image_url as { url: string }).url
          : typeof p.url === 'string'
            ? p.url
            : '';
    const trimmed = rawUrl.trim();
    if (!trimmed) return undefined;
    const dataMatch = /^data:([^;,]+);base64,([\s\S]+)$/i.exec(trimmed);
    if (dataMatch) {
      return {
        type: 'image',
        source: {
          type: 'base64',
          media_type: dataMatch[1].trim(),
          data: dataMatch[2].replace(/\s+/g, ''),
        },
      };
    }
    if (/^https?:\/\//i.test(trimmed)) {
      return { type: 'image', source: { type: 'url', url: trimmed } };
    }
    return undefined;
  }

  // Anthropic native image block
  if (p.type === 'image' && p.source && typeof p.source === 'object') {
    return { type: 'image', source: p.source };
  }

  // Gemini inlineData
  const inline = (p.inlineData ?? p.inline_data) as Record<string, unknown> | undefined;
  if (inline && typeof inline === 'object' && typeof inline.data === 'string') {
    const mime =
      typeof inline.mimeType === 'string'
        ? inline.mimeType
        : typeof inline.mime_type === 'string'
          ? inline.mime_type
          : 'image/png';
    return {
      type: 'image',
      source: { type: 'base64', media_type: mime, data: inline.data.replace(/\s+/g, '') },
    };
  }

  if (typeof p.text === 'string' && p.text) {
    return { type: 'text', text: p.text };
  }
  return undefined;
}

function convertContentToBlocks(content: unknown): Array<Record<string, unknown>> {
  if (typeof content === 'string') {
    return content ? [{ type: 'text', text: content }] : [];
  }
  if (Array.isArray(content)) {
    const blocks: Array<Record<string, unknown>> = [];
    for (const part of content) {
      const converted = convertContentPartToAnthropic(part);
      if (converted) blocks.push(converted);
    }
    return blocks;
  }
  return [];
}

function thinkingBudgetForEffort(effort: ClaudeEffortLevel | undefined, modelId: string): number | undefined {
  if (!effort) return undefined;
  if (/haiku/i.test(modelId) && (effort === 'low' || effort === 'medium')) return undefined;
  if (effort === 'low') return undefined;
  if (effort === 'medium') return 4096;
  if (effort === 'high') return 10240;
  if (effort === 'xhigh') return 16384;
  if (effort === 'max') return 24576;
  return undefined;
}

/**
 * Translates an OpenAI /v1/chat/completions payload into an Anthropic /v1/messages payload
 * with full tool-calling, multimodal images, interleaved thinking, and prompt caching.
 */
export function buildAnthropicPayload(
  body: OpenAiChatRequest,
  anthropicModel: string,
  effort: ClaudeEffortLevel | undefined,
  stream: boolean,
): Record<string, unknown> {
  const rawMessages = Array.isArray(body.messages) ? (body.messages as OpenAiMessage[]) : [];
  const systemBlocks: Array<Record<string, unknown>> = [{ type: 'text', text: CLAUDE_CODE_SYSTEM_PREFIX }];
  const anthropicMessages: Array<{ role: 'user' | 'assistant'; content: Array<Record<string, unknown>> }> = [];

  const pushMessage = (role: 'user' | 'assistant', blocks: Array<Record<string, unknown>>) => {
    if (blocks.length === 0) return;
    const prev = anthropicMessages[anthropicMessages.length - 1];
    if (prev && prev.role === role) {
      prev.content.push(...blocks);
    } else {
      anthropicMessages.push({ role, content: [...blocks] });
    }
  };

  for (const msg of rawMessages) {
    if (!msg || typeof msg !== 'object') continue;
    const role = typeof msg.role === 'string' ? msg.role : '';
    if (role === 'system' || role === 'developer') {
      const blocks = convertContentToBlocks(msg.content);
      for (const b of blocks) {
        if (b.type === 'text' && typeof b.text === 'string' && b.text.trim()) {
          if (b.text.trim() !== CLAUDE_CODE_SYSTEM_PREFIX) {
            systemBlocks.push({ type: 'text', text: b.text });
          }
        }
      }
      continue;
    }

    if (role === 'tool') {
      const toolUseId = typeof msg.tool_call_id === 'string' && msg.tool_call_id.trim() ? msg.tool_call_id.trim() : `toolu_${crypto.randomUUID().slice(0, 12)}`;
      const blocks = convertContentToBlocks(msg.content);
      const toolContent =
        blocks.length === 0
          ? ''
          : blocks.length === 1 && blocks[0].type === 'text'
            ? (blocks[0].text as string)
            : blocks;
      pushMessage('user', [
        {
          type: 'tool_result',
          tool_use_id: toolUseId,
          content: toolContent,
        },
      ]);
      continue;
    }

    if (role === 'assistant') {
      const blocks = convertContentToBlocks(msg.content);
      if (Array.isArray(msg.tool_calls)) {
        for (const tc of msg.tool_calls) {
          if (!tc || typeof tc !== 'object') continue;
          const name = tc.function?.name?.trim();
          if (!name) continue;
          const id = typeof tc.id === 'string' && tc.id.trim() ? tc.id.trim() : `toolu_${crypto.randomUUID().slice(0, 12)}`;
          blocks.push({
            type: 'tool_use',
            id,
            name,
            input: safeJsonParseObject(tc.function?.arguments),
          });
        }
      }
      pushMessage('assistant', blocks);
      continue;
    }

    // Default: user message
    const blocks = convertContentToBlocks(msg.content);
    pushMessage('user', blocks);
  }

  if (anthropicMessages.length === 0) {
    anthropicMessages.push({ role: 'user', content: [{ type: 'text', text: 'Hello' }] });
  } else if (anthropicMessages[0].role !== 'user') {
    anthropicMessages.unshift({ role: 'user', content: [{ type: 'text', text: 'Continue.' }] });
  }

  // Prompt Cache breakpoint #1: last system block
  if (systemBlocks.length > 0) {
    systemBlocks[systemBlocks.length - 1] = {
      ...systemBlocks[systemBlocks.length - 1],
      cache_control: { type: 'ephemeral' },
    };
  }

  // Tools translation + Prompt Cache breakpoint #2 on last tool
  const rawTools = Array.isArray(body.tools) ? (body.tools as OpenAiTool[]) : [];
  const disableTools = body.tool_choice === 'none';
  const anthropicTools: Array<Record<string, unknown>> = [];
  if (!disableTools) {
    for (const t of rawTools) {
      if (!t || typeof t !== 'object') continue;
      const fn = t.function;
      if (!fn || typeof fn.name !== 'string' || !fn.name.trim()) continue;
      const schema =
        fn.parameters && typeof fn.parameters === 'object' && !Array.isArray(fn.parameters)
          ? fn.parameters
          : { type: 'object', properties: {} };
      anthropicTools.push({
        name: fn.name.trim(),
        ...(typeof fn.description === 'string' && fn.description ? { description: fn.description } : {}),
        input_schema: schema.type ? schema : { type: 'object', ...schema },
      });
    }
    if (anthropicTools.length > 0) {
      anthropicTools[anthropicTools.length - 1] = {
        ...anthropicTools[anthropicTools.length - 1],
        cache_control: { type: 'ephemeral' },
      };
    }
  }

  // Prompt Cache breakpoint #3: last block of the latest user message (or previous user turn) for 90-97% multi-turn cache hits
  for (let i = anthropicMessages.length - 1; i >= 0; i--) {
    if (anthropicMessages[i].role === 'user' && anthropicMessages[i].content.length > 0) {
      const lastIdx = anthropicMessages[i].content.length - 1;
      anthropicMessages[i].content[lastIdx] = {
        ...anthropicMessages[i].content[lastIdx],
        cache_control: { type: 'ephemeral' },
      };
      break;
    }
  }

  const thinkingBudget = thinkingBudgetForEffort(effort, anthropicModel);
  const rawMax =
    typeof body.max_completion_tokens === 'number' && Number.isFinite(body.max_completion_tokens)
      ? body.max_completion_tokens
      : typeof body.max_tokens === 'number' && Number.isFinite(body.max_tokens)
        ? body.max_tokens
        : 16384;
  let maxTokens = Math.max(256, Math.min(32768, Math.floor(rawMax)));
  if (thinkingBudget !== undefined && maxTokens <= thinkingBudget) {
    maxTokens = Math.min(32768, thinkingBudget + 8192);
  }

  const payload: Record<string, unknown> = {
    model: anthropicModel,
    max_tokens: maxTokens,
    stream,
    system: systemBlocks,
    messages: anthropicMessages,
  };

  if (anthropicTools.length > 0) {
    payload.tools = anthropicTools;
    if (body.tool_choice === 'required') {
      payload.tool_choice = { type: 'any' };
    } else if (body.tool_choice === 'auto') {
      payload.tool_choice = { type: 'auto' };
    } else if (
      body.tool_choice &&
      typeof body.tool_choice === 'object' &&
      (body.tool_choice as { type?: unknown; function?: { name?: unknown } }).type === 'function' &&
      typeof (body.tool_choice as { function?: { name?: unknown } }).function?.name === 'string'
    ) {
      payload.tool_choice = {
        type: 'tool',
        name: ((body.tool_choice as { function: { name: string } }).function.name).trim(),
      };
    }
  }

  if (thinkingBudget !== undefined) {
    payload.thinking = { type: 'enabled', budget_tokens: thinkingBudget };
  } else {
    if (typeof body.temperature === 'number' && Number.isFinite(body.temperature)) {
      payload.temperature = Math.max(0, Math.min(1, body.temperature));
    }
    if (typeof body.top_p === 'number' && Number.isFinite(body.top_p)) {
      payload.top_p = Math.max(0, Math.min(1, body.top_p));
    }
  }

  if (typeof body.stop === 'string' && body.stop) {
    payload.stop_sequences = [body.stop];
  } else if (Array.isArray(body.stop)) {
    const stops = body.stop.filter((s): s is string => typeof s === 'string' && s.length > 0);
    if (stops.length > 0) payload.stop_sequences = stops;
  }

  return payload;
}

function mapStopReason(reason: unknown): 'stop' | 'tool_calls' | 'length' {
  if (reason === 'tool_use') return 'tool_calls';
  if (reason === 'max_tokens') return 'length';
  return 'stop';
}

function toOpenAiUsage(input: number, cacheRead: number, cacheCreate: number, output: number) {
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

function parseRetryUntilMs(headers: http.IncomingHttpHeaders, nowMs: number, fallbackMinutes: number): number {
  const retryAfter = headers['retry-after'];
  if (typeof retryAfter === 'string' && retryAfter.trim()) {
    const sec = Number(retryAfter.trim());
    if (Number.isFinite(sec) && sec > 0) return nowMs + sec * 1000;
    const dateMs = Date.parse(retryAfter);
    if (Number.isFinite(dateMs) && dateMs > nowMs) return dateMs;
  }
  for (const key of ['anthropic-ratelimit-unified-5h-reset', 'anthropic-ratelimit-unified-7d-reset']) {
    const val = headers[key];
    if (typeof val === 'string' && val.trim()) {
      const n = Number(val.trim());
      if (Number.isFinite(n) && n > 1e9) return n < 1e12 ? n * 1000 : n;
    }
  }
  return nowMs + fallbackMinutes * 60_000;
}

function readStreamText(stream: NodeJS.ReadableStream): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    stream.on('data', (c: Buffer | string) => chunks.push(typeof c === 'string' ? Buffer.from(c) : c));
    stream.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    stream.on('error', reject);
  });
}

export class AnthropicNativeBridge {
  private modelCache?: { map: Record<string, string>; fetchedAt: number };

  constructor(
    private readonly controller: Controller,
    private readonly transport: AnthropicTransport = defaultAnthropicTransport,
  ) {}

  private oauthHeaders(token: string, includeContentType = true): Record<string, string> {
    return {
      ...(includeContentType ? { 'content-type': 'application/json' } : {}),
      authorization: `Bearer ${token}`,
      'anthropic-version': ANTHROPIC_VERSION,
      'anthropic-beta': ANTHROPIC_BETA,
      'user-agent': CLAUDE_CLI_USER_AGENT,
      'x-app': 'cli',
    };
  }

  async resolveAnthropicModel(cliModel: string, rawModel: unknown, token: string): Promise<string> {
    // If caller passed a concrete Anthropic model ID like "claude-sonnet-4-6", honor it directly.
    if (typeof rawModel === 'string') {
      const trimmed = rawModel.trim().toLowerCase();
      if (/^claude-(sonnet|opus|haiku|fable)-\d/.test(trimmed)) return trimmed;
    }
    const now = Date.now();
    if (!this.modelCache || now - this.modelCache.fetchedAt > MODEL_CACHE_TTL_MS) {
      try {
        const res = await this.transport({
          path: '/v1/models?limit=20',
          method: 'GET',
          headers: this.oauthHeaders(token, false),
        });
        if (res.statusCode === 200) {
          const text = await readStreamText(res.stream);
          const parsed = JSON.parse(text) as { data?: Array<{ id?: string }> };
          const ids = (parsed.data ?? []).map((m) => m.id ?? '').filter(Boolean);
          const map: Record<string, string> = { ...DEFAULT_MODEL_MAP };
          const sonnet = ids.find((id) => /^claude-sonnet-/i.test(id));
          const opus = ids.find((id) => /^claude-opus-/i.test(id));
          const haiku = ids.find((id) => /^claude-haiku-/i.test(id));
          if (sonnet) map.sonnet = sonnet;
          if (opus) map.opus = opus;
          if (haiku) map.haiku = haiku;
          this.modelCache = { map, fetchedAt: now };
        } else {
          res.stream.resume();
        }
      } catch {
        /* keep static defaults */
      }
    }
    return this.modelCache?.map[cliModel] ?? DEFAULT_MODEL_MAP[cliModel] ?? DEFAULT_MODEL_MAP.sonnet;
  }

  async handleChatCompletion(opts: {
    body: OpenAiChatRequest;
    cliModel: string;
    displayModel: string;
    effort: ClaudeEffortLevel | undefined;
    stream: boolean;
    id: string;
    created: number;
    res: http.ServerResponse;
    signal: AbortSignal;
    sendJson: (status: number, body: unknown) => void;
  }): Promise<{ handled: boolean; fallbackReason?: string }> {
    const { body, cliModel, displayModel, effort, stream, id, created, res, signal, sendJson } = opts;
    const cfg = this.controller.configStore.get();
    const maxAttempts = Math.max(1, Math.min(4, this.controller.accountStore.list().length || 1));

    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      if (signal.aborted) return { handled: true };

      const { account: cur, accountLabel, token } = await this.controller.getActiveBridgeAuth();
      if (!token) {
        return { handled: false, fallbackReason: 'No OAuth token available for native API bridge.' };
      }

      const anthropicModel = await this.resolveAnthropicModel(cliModel, body.model, token);
      const effectiveEffort: ClaudeEffortLevel | undefined =
        effort ??
        (cfg.defaultEffort ? (cfg.defaultEffort as ClaudeEffortLevel) : undefined) ??
        (cliModel === 'opus' ? 'high' : cliModel === 'sonnet' ? 'medium' : undefined);

      const payload = buildAnthropicPayload(body, anthropicModel, effectiveEffort, stream);
      const payloadJson = JSON.stringify(payload);

      this.controller.log.info(
        `[native-api] ${anthropicModel} (effort=${effectiveEffort ?? 'default'}, stream=${stream}) on "${accountLabel}" (attempt ${attempt}/${maxAttempts}).`,
      );

      let upstream: AnthropicUpstreamResponse;
      try {
        upstream = await this.transport({
          path: '/v1/messages',
          method: 'POST',
          headers: this.oauthHeaders(token, true),
          body: payloadJson,
          signal,
        });
      } catch (err) {
        if (signal.aborted) return { handled: true };
        const msg = redactTokens((err as Error).message || 'Anthropic upstream connection error');
        this.controller.log.warn(`[native-api] Upstream error on "${accountLabel}": ${msg}`);
        sendJson(502, { error: { message: msg, type: 'server_error' } });
        return { handled: true };
      }

      if (upstream.statusCode === 429 || upstream.statusCode === 401 || upstream.statusCode === 403 || upstream.statusCode >= 400) {
        const errBody = await readStreamText(upstream.stream).catch(() => '');
        const cleanErr = redactTokens(errBody).slice(0, 400);
        const now = Date.now();
        const isRateLimit = upstream.statusCode === 429 || /rate_limit|overloaded|usage limit/i.test(errBody);
        const isAuthErr = upstream.statusCode === 401 || /authentication_error|invalid.*token|oauth.*expired/i.test(errBody);

        // If Anthropic rejects OAuth headers/policy with 400/403 (not auth/rate-limit), allow graceful fallback to CLI.
        if ((upstream.statusCode === 400 || upstream.statusCode === 403) && !isRateLimit && !isAuthErr && /oauth|credential|not authorized for this/i.test(errBody)) {
          this.controller.log.warn(`[native-api] Anthropic rejected OAuth direct call (${upstream.statusCode}); falling back to CLI mode.`);
          return { handled: false, fallbackReason: cleanErr };
        }

        if (isRateLimit && cur) {
          const until = parseRetryUntilMs(upstream.headers, now, cfg.fallbackCooldownMinutes);
          const limitType = /7d|week|seven_day/i.test(errBody) ? 'seven_day' : 'five_hour';
          await this.controller.accountStore.update(cur.id, (a) => {
            a.limitedUntil = until;
            a.limitType = limitType;
          });
          this.controller.log.warn(`[native-api] "${accountLabel}" hit HTTP ${upstream.statusCode} rate limit.`);
        } else if (isAuthErr && cur) {
          await this.controller.accountStore.update(cur.id, (a) => {
            a.authFailedAt = now;
            a.authError = cleanErr.slice(0, 200);
          });
          this.controller.log.error(`[native-api] "${accountLabel}" token rejected (HTTP ${upstream.statusCode}).`);
        }

        const canAutoSwitch =
          cfg.autoSwitch && (isRateLimit || (isAuthErr && cfg.switchOnAuthError)) && attempt < maxAttempts;
        if (canAutoSwitch) {
          const next = pickNext(this.controller.accountStore.list(), cur?.id, now);
          if (next) {
            await this.controller.switchTo(next.id, {
              reason: isRateLimit ? 'limit' : 'auth',
              force: true,
              skipAutoContinue: true,
            });
            this.controller.log.info(`[native-api] Switched "${accountLabel}" -> "${next.label}" and retrying request.`);
            continue;
          }
        }

        if (isRateLimit) {
          const msg = this.controller.formatLimitFailure(accountLabel, now, cur?.limitedUntil, cur?.limitType);
          sendJson(429, { error: { message: redactTokens(msg), type: 'rate_limit_error', code: 'rate_limit_exceeded' } });
          return { handled: true };
        }

        const status = upstream.statusCode >= 400 && upstream.statusCode < 600 ? upstream.statusCode : 502;
        sendJson(status, {
          error: {
            message: cleanErr || `Anthropic API returned HTTP ${upstream.statusCode}`,
            type: isAuthErr ? 'authentication_error' : 'api_error',
          },
        });
        return { handled: true };
      }

      // HTTP 200 OK — stream or collect JSON
      if (!stream) {
        const raw = await readStreamText(upstream.stream);
        const parsed = JSON.parse(raw) as {
          content?: Array<{ type?: string; text?: string; thinking?: string; id?: string; name?: string; input?: unknown }>;
          stop_reason?: string;
          usage?: {
            input_tokens?: number;
            output_tokens?: number;
            cache_read_input_tokens?: number;
            cache_creation_input_tokens?: number;
          };
        };
        const textParts: string[] = [];
        const thinkingParts: string[] = [];
        const toolCalls: Array<{ id: string; type: 'function'; function: { name: string; arguments: string } }> = [];
        for (const block of parsed.content ?? []) {
          if (block.type === 'text' && typeof block.text === 'string') textParts.push(block.text);
          else if (block.type === 'thinking' && typeof block.thinking === 'string') thinkingParts.push(block.thinking);
          else if (block.type === 'tool_use' && block.name) {
            toolCalls.push({
              id: block.id || `toolu_${crypto.randomUUID().slice(0, 12)}`,
              type: 'function',
              function: { name: block.name, arguments: JSON.stringify(block.input ?? {}) },
            });
          }
        }
        const message: Record<string, unknown> = {
          role: 'assistant',
          content: textParts.length > 0 ? textParts.join('') : toolCalls.length > 0 ? null : '',
        };
        if (thinkingParts.length > 0) message.reasoning_content = thinkingParts.join('');
        if (toolCalls.length > 0) message.tool_calls = toolCalls;
        const u = parsed.usage ?? {};
        sendJson(200, {
          id,
          object: 'chat.completion',
          created,
          model: displayModel,
          choices: [{ index: 0, message, finish_reason: mapStopReason(parsed.stop_reason) }],
          usage: toOpenAiUsage(
            u.input_tokens ?? 0,
            u.cache_read_input_tokens ?? 0,
            u.cache_creation_input_tokens ?? 0,
            u.output_tokens ?? 0,
          ),
        });
        return { handled: true };
      }

      // Streaming SSE: translate Anthropic SSE events -> OpenAI SSE chunks in real time!
      res.writeHead(200, {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
        Connection: 'keep-alive',
      });

      const writeChunk = (delta: Record<string, unknown>, finishReason: string | null = null) => {
        if (res.writableEnded || res.destroyed) return;
        res.write(
          `data: ${JSON.stringify({
            id,
            object: 'chat.completion.chunk',
            created,
            model: displayModel,
            choices: [{ index: 0, delta, finish_reason: finishReason }],
          })}\n\n`,
        );
      };
      const writeUsage = (input: number, cacheRead: number, cacheCreate: number, output: number) => {
        if (res.writableEnded || res.destroyed) return;
        res.write(
          `data: ${JSON.stringify({
            id,
            object: 'chat.completion.chunk',
            created,
            model: displayModel,
            choices: [],
            usage: toOpenAiUsage(input, cacheRead, cacheCreate, output),
          })}\n\n`,
        );
      };

      writeChunk({ role: 'assistant', content: '' }, null);

      await new Promise<void>((resolve) => {
        let buf = '';
        let inputTokens = 0;
        let cacheReadTokens = 0;
        let cacheCreateTokens = 0;
        let outputTokens = 0;
        let finishReason: 'stop' | 'tool_calls' | 'length' = 'stop';
        let nextToolIdx = 0;
        const blockIdxToToolIdx = new Map<number, number>();
        let ended = false;

        const done = () => {
          if (ended) return;
          ended = true;
          if (!res.writableEnded && !res.destroyed) {
            writeChunk({}, finishReason);
            writeUsage(inputTokens, cacheReadTokens, cacheCreateTokens, outputTokens);
            res.write('data: [DONE]\n\n');
            res.end();
          }
          resolve();
        };

        const handleEvent = (dataRaw: string) => {
          if (!dataRaw || dataRaw === '[DONE]') return;
          let ev: Record<string, unknown>;
          try {
            ev = JSON.parse(dataRaw) as Record<string, unknown>;
          } catch {
            return;
          }
          const type = ev.type;
          if (type === 'message_start') {
            const msg = ev.message as { usage?: Record<string, unknown> } | undefined;
            const u = msg?.usage;
            if (u) {
              if (typeof u.input_tokens === 'number') inputTokens = u.input_tokens;
              if (typeof u.cache_read_input_tokens === 'number') cacheReadTokens = u.cache_read_input_tokens;
              if (typeof u.cache_creation_input_tokens === 'number') cacheCreateTokens = u.cache_creation_input_tokens;
              if (typeof u.output_tokens === 'number') outputTokens = u.output_tokens;
            }
            return;
          }
          if (type === 'content_block_start') {
            const idx = typeof ev.index === 'number' ? ev.index : -1;
            const cb = ev.content_block as { type?: string; id?: string; name?: string } | undefined;
            if (cb?.type === 'tool_use' && cb.name) {
              const tIdx = nextToolIdx++;
              blockIdxToToolIdx.set(idx, tIdx);
              writeChunk(
                {
                  tool_calls: [
                    {
                      index: tIdx,
                      id: cb.id || `toolu_${crypto.randomUUID().slice(0, 12)}`,
                      type: 'function',
                      function: { name: cb.name, arguments: '' },
                    },
                  ],
                },
                null,
              );
            }
            return;
          }
          if (type === 'content_block_delta') {
            const idx = typeof ev.index === 'number' ? ev.index : -1;
            const d = ev.delta as { type?: string; text?: string; thinking?: string; partial_json?: string } | undefined;
            if (!d) return;
            if (d.type === 'text_delta' && typeof d.text === 'string') {
              writeChunk({ content: d.text }, null);
            } else if (d.type === 'thinking_delta' && typeof d.thinking === 'string') {
              writeChunk({ reasoning_content: d.thinking }, null);
            } else if (d.type === 'input_json_delta' && typeof d.partial_json === 'string') {
              const tIdx = blockIdxToToolIdx.get(idx);
              if (tIdx !== undefined) {
                writeChunk(
                  {
                    tool_calls: [{ index: tIdx, function: { arguments: d.partial_json } }],
                  },
                  null,
                );
              }
            }
            return;
          }
          if (type === 'message_delta') {
            const d = ev.delta as { stop_reason?: string } | undefined;
            if (d?.stop_reason) finishReason = mapStopReason(d.stop_reason);
            const u = ev.usage as { output_tokens?: number } | undefined;
            if (typeof u?.output_tokens === 'number') outputTokens = u.output_tokens;
            return;
          }
          if (type === 'message_stop') {
            done();
          }
        };

        const onAbort = () => {
          upstream.abort();
          if (!ended) {
            ended = true;
            resolve();
          }
        };
        signal.addEventListener('abort', onAbort, { once: true });

        upstream.stream.on('data', (chunk: Buffer | string) => {
          buf += typeof chunk === 'string' ? chunk : chunk.toString('utf8');
          let nl = buf.indexOf('\n');
          while (nl >= 0) {
            const line = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (line.startsWith('data:')) {
              handleEvent(line.slice(5).trim());
            }
            nl = buf.indexOf('\n');
          }
        });
        upstream.stream.on('end', () => {
          signal.removeEventListener('abort', onAbort);
          if (buf.trim().startsWith('data:')) handleEvent(buf.trim().slice(5).trim());
          done();
        });
        upstream.stream.on('error', () => {
          signal.removeEventListener('abort', onAbort);
          done();
        });
      });

      return { handled: true };
    }

    return { handled: false, fallbackReason: 'Exhausted retry attempts.' };
  }
}
