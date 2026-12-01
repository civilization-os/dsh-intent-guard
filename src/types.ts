import Schema from '@deepseek-ai/schemastery'

export const PLUGIN_ID = '@civilization/dsh-intent-guard'

export interface IntentGuardConfig {
  enabled: boolean
  guardSubagents: boolean
  parseIntentOnStart: boolean
  verifyGoalOnStop: boolean
  requireToolCallsForVerify: boolean
  minPromptLengthForParse: number
  maxRetriesPerTurn: number
  maxOutputTokens: number
  timeoutMs: number
  bypassInputs: string[]
  debugLog: boolean
}

export const Config: Schema<Partial<IntentGuardConfig>, IntentGuardConfig> = Schema.object({
  enabled: Schema.boolean()
    .default(true)
    .description('是否启用意图解析与目标一致性校验守卫'),
  guardSubagents: Schema.boolean()
    .default(false)
    .description('是否对 Subagent 子代理会话也独立运行意图守卫（默认 false，仅守护根 Lead 会话）'),
  parseIntentOnStart: Schema.boolean()
    .default(true)
    .description('是否在 Turn 开始时用低推理旁路提炼用户意图与核验清单'),
  verifyGoalOnStop: Schema.boolean()
    .default(true)
    .description('是否在 Turn 结束前核验实际行为是否与用户目标一致'),
  requireToolCallsForVerify: Schema.boolean()
    .default(true)
    .description('仅当本轮产生过工具调用时才执行收尾校验（纯文本问答跳过以实现零额外延迟）'),
  minPromptLengthForParse: Schema.natural()
    .default(20)
    .description('触发开头 LLM 意图解析的最小用户输入字符数（命中多模块重构/并行调研等协作信号词的短重指令会自动破格解析）'),
  maxRetriesPerTurn: Schema.natural()
    .default(1)
    .description('同一个 Turn 内校验未通过时的最大自动纠偏次数（上限 5，防止死循环）'),
  maxOutputTokens: Schema.natural()
    .default(320)
    .description('旁路单次调用的最大输出 Token 数（建议 200~500，防止深度校验跑长）'),
  timeoutMs: Schema.natural()
    .default(8000)
    .description('旁路单次调用超时时间（毫秒），超时自动放行避免阻塞主对话'),
  bypassInputs: Schema.array(Schema.string())
    .default(['继续', '好的', '好', 'ok', 'yes', 'continue', '收到', '谢谢', '明白', '你好', '您好', 'hello', 'hi', '在吗'])
    .description('匹配这些简短寒暄或确认词时直接跳过意图解析'),
  debugLog: Schema.boolean()
    .default(false)
    .description('是否在控制台输出意图解析与一致性校验的调试日志'),
}) as unknown as Schema<Partial<IntentGuardConfig>, IntentGuardConfig>

export interface AgentRoute {
  provider: string
  model: string
}

export type TeamAdviceMode = 'single' | 'team'

export type TeamSuggestedPreset = 'dev-squad' | 'research-team' | 'custom'

export interface ParsedIntent {
  goal: string
  checks: string[]
  rawUserText: string
  parsedByLlm: boolean
  teamAdvice?: TeamAdviceMode
  suggestedPreset?: TeamSuggestedPreset
  teamReason?: string
}

export interface GoalCheckItem {
  item: string
  pass: boolean
}

export interface VerificationResult {
  aligned: boolean
  checks: GoalCheckItem[]
  gap: string
}

export interface ToolCallDigest {
  callId: string
  name: string
  argsPreview: string
  completed: boolean
  isError: boolean
  resultPreview: string
}

export interface TurnDigest {
  turn: number
  userTexts: string[]
  toolCalls: ToolCallDigest[]
  omittedToolCalls: number
  finalAssistantText: string
  hasToolCalls: boolean
}

export type IntentGuardPhase =
  | 'idle'
  | 'parsing'
  | 'running'
  | 'verifying'
  | 'passed'
  | 'steering'
  | 'skipped'

export interface IntentGuardSnapshot {
  agentId: string
  turn: number
  phase: IntentGuardPhase
  intent?: ParsedIntent
  verification?: VerificationResult
  retries: number
  updatedAt: number
}

export interface IntentGuardService {
  getLatestSnapshot(agentId: string): IntentGuardSnapshot | undefined
  getTurnSnapshot(agentId: string, turn: number): IntentGuardSnapshot | undefined
}

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    'intent-guard': {
      kind: 'intent-guard'
      plugin: string
      form: 'notice'
      summary: string
    }
  }
}

declare module '@deepseek-ai/cordis' {
  interface Context {
    intentGuard?: IntentGuardService
  }
  interface Events {
    'intent-guard/updated'(snapshot: IntentGuardSnapshot): void
  }
}
