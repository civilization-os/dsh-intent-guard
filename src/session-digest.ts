import type { ContentBlock, UserMessage } from '@deepseek-ai/dsh-llm'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import type { ToolCallDigest, TurnDigest } from './types.ts'

const MAX_ARGS_CHARS = 160
const MAX_RESULT_CHARS = 220
const MAX_ASSISTANT_CHARS = 1400
const MAX_ASSISTANT_HEAD_CHARS = 400
const MAX_TOOL_DIGESTS = 20

/** 将文本压缩为紧凑片段并按上限截断，避免旁路输入过长。 */
export function truncateText(input: string, maxChars: number): string {
  const normalized = input.replace(/\r\n/g, '\n').trim()
  if (normalized.length <= maxChars) return normalized
  return `${normalized.slice(0, Math.max(0, maxChars - 1)).trimEnd()}…`
}

/**
 * 对助手长回复保留首尾内容（默认前 400 字 + 末尾约 950 字），
 * 确保旁路既不吃太多 token，也不会截断文末的关键结论与汇总。
 */
export function truncateHeadTail(
  input: string,
  maxChars = MAX_ASSISTANT_CHARS,
  headChars = MAX_ASSISTANT_HEAD_CHARS,
): string {
  const normalized = input.replace(/\r\n/g, '\n').trim()
  if (normalized.length <= maxChars) return normalized
  const safeHead = Math.min(headChars, Math.floor(maxChars * 0.35))
  const markerReserve = 24
  const tailChars = Math.max(100, maxChars - safeHead - markerReserve)
  const omitted = normalized.length - safeHead - tailChars
  if (omitted <= 0) return normalized
  return `${normalized.slice(0, safeHead).trimEnd()}\n…（省略中间 ${omitted} 字）…\n${normalized.slice(-tailChars).trimStart()}`
}

/** 提取 ContentBlock[] 中的全部可见文本块。 */
export function extractTextFromBlocks(blocks: readonly ContentBlock[] | undefined): string {
  if (!Array.isArray(blocks) || blocks.length === 0) return ''
  const parts: string[] = []
  for (const block of blocks) {
    if (block && block.type === 'text' && typeof block.text === 'string') {
      const trimmed = block.text.trim()
      if (trimmed) parts.push(trimmed)
    }
  }
  return parts.join('\n')
}

/** 从入步的 UserMessage[] 中提取真实人类用户输入（排除插件/工具注入消息）。 */
export function extractHumanUserText(messages: readonly UserMessage[]): string {
  const texts: string[] = []
  for (const msg of messages) {
    if (msg?.source?.kind !== 'user') continue
    const text = extractTextFromBlocks(msg.content)
    if (text) texts.push(text)
  }
  return texts.join('\n\n').trim()
}

const COMPACT_TEAM_SIGNAL_RE =
  /(\bteam\b|多代理|多专家|协作|小队|团队|并行|并发|分头|交叉对比|全面审查|端到端|(?:重构|改造|迁移|全栈|前后端).{0,10}(?:测试|单测|审查|验证)|对比.{0,12}(?:方案|架构|差异|插件|模块))/i

/**
 * 判断输入是否为无需 LLM 解析的简短确认词或普通短问答；
 * 若长度不足阈值但包含明确协作/并行/跨阶段改造信号词（>= 6 字符），则破格进入意图解析。
 */
export function isTrivialInput(
  text: string,
  minPromptLength: number,
  bypassInputs: readonly string[],
): boolean {
  const normalized = text.trim()
  if (!normalized) return true
  const stripped = normalized.toLowerCase().replace(/[。！!？?.,，\s]+$/g, '')
  if (bypassInputs.some(item => item.trim().toLowerCase() === stripped)) {
    return true
  }
  if (normalized.length >= minPromptLength) {
    return false
  }
  return !(normalized.length >= 6 && COMPACT_TEAM_SIGNAL_RE.test(normalized))
}

/**
 * 从会话事件流中提取指定 Turn 的脱水摘要：
 * 只保留最后一个对应 `turn/start` 之后的用户输入、工具调用摘要与最终助手文本。
 */
export function extractTurnDigest(events: readonly SessionEvent[], turn: number): TurnDigest {
  let startIndex = -1
  for (let i = events.length - 1; i >= 0; i--) {
    const ev = events[i]
    if (ev.type === 'turn/start' && ev.data.turn === turn) {
      startIndex = i + 1
      break
    }
  }

  const slice = startIndex >= 0 ? events.slice(startIndex) : events
  const userTexts: string[] = []
  const callMap = new Map<string, ToolCallDigest>()
  const callOrder: ToolCallDigest[] = []
  let finalAssistantText = ''

  for (const ev of slice) {
    if (ev.type === 'user/message') {
      if (ev.data.source.kind === 'user') {
        const text = extractTextFromBlocks(ev.data.content)
        if (text) userTexts.push(truncateText(text, 600))
      }
      continue
    }

    if (ev.type === 'tool/call') {
      if (ev.data.turn !== turn) continue
      const entry: ToolCallDigest = {
        callId: String(ev.data.callId),
        name: ev.data.name,
        argsPreview: truncateText(ev.data.arguments || '{}', MAX_ARGS_CHARS),
        completed: false,
        isError: false,
        resultPreview: '',
      }
      callMap.set(entry.callId, entry)
      callOrder.push(entry)
      continue
    }

    if (ev.type === 'tool/result') {
      if (ev.data.turn !== turn) continue
      const msg = ev.data.message as unknown as {
        toolCallId?: string
        isError?: boolean
        content?: readonly ContentBlock[]
      }
      const firstBlock = msg.content?.[0] as unknown as {
        type?: string
        toolCallId?: string
        isError?: boolean
        content?: readonly ContentBlock[]
      } | undefined
      const callId = String(msg.toolCallId || firstBlock?.toolCallId || '')
      const resultText = firstBlock?.type === 'tool-result'
        ? extractTextFromBlocks(firstBlock.content)
        : extractTextFromBlocks(msg.content)
      const isError = Boolean(msg.isError || firstBlock?.isError || ev.data.error)
      const existing = callId ? callMap.get(callId) : undefined
      if (existing) {
        existing.completed = true
        existing.isError = isError
        existing.resultPreview = truncateText(resultText || (isError ? '执行失败' : '完成'), MAX_RESULT_CHARS)
      } else {
        callOrder.push({
          callId: callId || `unmatched-${callOrder.length}`,
          name: 'unknown_tool',
          argsPreview: '{}',
          completed: true,
          isError,
          resultPreview: truncateText(resultText || (isError ? '执行失败' : '完成'), MAX_RESULT_CHARS),
        })
      }
      continue
    }

    if (ev.type === 'assistant/message') {
      if (ev.data.turn !== turn) continue
      const text = extractTextFromBlocks(ev.data.message.content)
      if (text) {
        finalAssistantText = truncateHeadTail(text, MAX_ASSISTANT_CHARS)
      }
    }
  }

  const omittedToolCalls = Math.max(0, callOrder.length - MAX_TOOL_DIGESTS)
  const toolCalls = omittedToolCalls > 0 ? callOrder.slice(-MAX_TOOL_DIGESTS) : callOrder

  return {
    turn,
    userTexts,
    toolCalls,
    omittedToolCalls,
    finalAssistantText,
    hasToolCalls: callOrder.length > 0,
  }
}
