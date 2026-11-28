import type { Context } from '@deepseek-ai/cordis'
import {
  createUserMessage,
  type LlmReasoningEffortInfo,
  type ReasoningEffortId,
} from '@deepseek-ai/dsh-llm'
import { PLUGIN_ID, type AgentRoute } from './types.ts'

const LOWEST_EFFORT_KEYWORDS = ['off', 'none', 'disabled', 'minimal', 'low', 'lowest', 'fast']

export type SidecarJsonResult<T> =
  | { ok: true; data: T }
  | { ok: false; reason: string }

/**
 * 从模型支持的推理档位列表中挑出最低档，确保旁路复用同一模型时不跑长思维链。
 * 若找不到明确的关闭/低档标识，返回 undefined 交给适配器默认处理。
 */
export function selectLowestReasoningEffort(
  efforts: readonly LlmReasoningEffortInfo[] | undefined,
): ReasoningEffortId | undefined {
  if (!Array.isArray(efforts) || efforts.length === 0) return undefined

  for (const keyword of LOWEST_EFFORT_KEYWORDS) {
    const matched = efforts.find(item => {
      const id = String(item.id).toLowerCase()
      const name = String(item.name || '').toLowerCase()
      return id === keyword || id.includes(keyword) || name === keyword
    })
    if (matched) return matched.id
  }

  return undefined
}

/** 在不破坏字符串字面量的前提下移除 JSON 尾逗号。 */
function stripTrailingCommasOutsideStrings(text: string): string {
  let out = ''
  let inString = false
  let escape = false
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (escape) {
      out += ch
      escape = false
      continue
    }
    if (ch === '\\' && inString) {
      out += ch
      escape = true
      continue
    }
    if (ch === '"') {
      inString = !inString
      out += ch
      continue
    }
    if (!inString && ch === ',') {
      let j = i + 1
      while (j < text.length && /\s/.test(text[j])) j++
      if (text[j] === '}' || text[j] === ']') continue
    }
    out += ch
  }
  return out
}

/** 从模型输出文本中容错提取并解析 JSON 对象。 */
export function extractJsonObject<T = Record<string, unknown>>(rawText: string): T | null {
  if (!rawText || typeof rawText !== 'string') return null
  let text = rawText
    .replace(/<think>[\s\S]*?<\/think>/gi, '')
    .trim()

  const fenceMatch = text.match(/```(?:json)?\s*([\s\S]*?)\s*```/i)
  if (fenceMatch?.[1]) {
    text = fenceMatch[1].trim()
  }

  const firstBrace = text.indexOf('{')
  const lastBrace = text.lastIndexOf('}')
  if (firstBrace < 0 || lastBrace <= firstBrace) return null

  const candidate = stripTrailingCommasOutsideStrings(text.slice(firstBrace, lastBrace + 1))
  try {
    const parsed = JSON.parse(candidate)
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      return parsed as T
    }
    return null
  } catch {
    return null
  }
}

export interface RunSidecarJsonOptions {
  system: string
  userPrompt: string
  maxTokens: number
  timeoutMs: number
  signal?: AbortSignal
}

/**
 * 以单次无工具 One-shot 方式调用当前模型的低推理旁路并解析 JSON 结果。
 * 任何超时、取消或模型异常都会转化为 `{ ok: false }`，绝不抛出阻塞主循环。
 */
export class SidecarLlmRunner {
  private readonly effortCache = new Map<string, ReasoningEffortId | null>()

  constructor(private readonly ctx: Context) {}

  private async resolveLowestEffort(
    route: AgentRoute,
    signal: AbortSignal,
  ): Promise<ReasoningEffortId | undefined> {
    const key = `${route.provider}::${route.model}`
    if (this.effortCache.has(key)) {
      const cached = this.effortCache.get(key)
      return cached ?? undefined
    }

    try {
      const info = await this.ctx.llm.resolveModelInfo(route.provider, route.model, signal)
      const lowest = selectLowestReasoningEffort(info.reasoning?.efforts)
      this.effortCache.set(key, lowest ?? null)
      return lowest
    } catch {
      return undefined
    }
  }

  async runJson<T>(
    route: AgentRoute,
    options: RunSidecarJsonOptions,
  ): Promise<SidecarJsonResult<T>> {
    const timeoutSignal = AbortSignal.timeout(Math.max(1000, options.timeoutMs))
    const combinedSignal = options.signal
      ? AbortSignal.any([options.signal, timeoutSignal])
      : timeoutSignal

    if (combinedSignal.aborted) {
      return { ok: false, reason: 'aborted' }
    }

    try {
      const lowestEffort = await this.resolveLowestEffort(route, combinedSignal)
      if (combinedSignal.aborted) {
        return { ok: false, reason: 'aborted' }
      }

      const maxTokens = Math.max(100, Math.min(1024, options.maxTokens))
      const stream = this.ctx.llm.stream({
        provider: route.provider,
        model: route.model,
        ...(lowestEffort !== undefined ? { reasoningEffort: lowestEffort } : {}),
        system: options.system,
        messages: [
          createUserMessage({
            content: [{ type: 'text', text: options.userPrompt }],
            source: { kind: 'plugin', plugin: PLUGIN_ID },
          }),
        ],
        temperature: 0,
        maxTokens,
        signal: combinedSignal,
      })

      let text = ''
      for await (const chunk of stream) {
        if (chunk.type === 'text-delta') {
          text += chunk.text
          continue
        }
        if (chunk.type === 'finish') {
          if (chunk.reason.kind === 'error' || chunk.reason.kind === 'aborted') {
            return { ok: false, reason: `${chunk.reason.kind}:${chunk.reason.failure.code}` }
          }
        }
      }

      const parsed = extractJsonObject<T>(text)
      if (!parsed) {
        return { ok: false, reason: 'invalid_json' }
      }
      return { ok: true, data: parsed }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      return { ok: false, reason: message }
    }
  }
}
