import type { Context } from '@deepseek-ai/cordis'
import type { Agent, PreStepDecision } from '@deepseek-ai/dsh-agent'
import {
  boundContextSummary,
  createUserMessage,
  type LlmCallConfig,
} from '@deepseek-ai/dsh-llm'
import { foldRequestHeader } from '@deepseek-ai/dsh-session'
import { extractJsonObject, type SidecarLlmRunner } from './llm-runner.ts'
import {
  extractHumanUserText,
  extractTurnDigest,
  isTrivialInput,
  truncateText,
} from './session-digest.ts'
import {
  PLUGIN_ID,
  type AgentRoute,
  type GoalCheckItem,
  type IntentGuardConfig,
  type IntentGuardPhase,
  type IntentGuardSnapshot,
  type ParsedIntent,
  type TeamAdviceMode,
  type TeamSuggestedPreset,
  type TurnDigest,
  type VerificationResult,
} from './types.ts'

const MAX_RETAINED_TURNS_PER_AGENT = 20

interface TurnRuntimeState {
  intent?: ParsedIntent
  verification?: VerificationResult
  phase: IntentGuardPhase
  retries: number
  verifiedPassed: boolean
  updatedAt: number
}

export class IntentGuardState {
  private readonly routes = new Map<string, AgentRoute>()
  private readonly turns = new Map<string, TurnRuntimeState>()
  private readonly latestTurn = new Map<string, number>()

  private turnKey(agentId: string, turn: number): string {
    return `${agentId}::${turn}`
  }

  setRoute(agentId: string, route: AgentRoute): void {
    this.routes.set(agentId, route)
  }

  getRoute(agentId: string): AgentRoute | undefined {
    return this.routes.get(agentId)
  }

  getTurn(agentId: string, turn: number): TurnRuntimeState | undefined {
    return this.turns.get(this.turnKey(agentId, turn))
  }

  ensureTurn(agentId: string, turn: number): TurnRuntimeState {
    const key = this.turnKey(agentId, turn)
    let entry = this.turns.get(key)
    if (!entry) {
      entry = { phase: 'idle', retries: 0, verifiedPassed: false, updatedAt: Date.now() }
      this.turns.set(key, entry)
      this.latestTurn.set(agentId, turn)
      this.pruneOldTurns(agentId)
    }
    return entry
  }

  getTurnSnapshot(agentId: string, turn: number): IntentGuardSnapshot | undefined {
    const entry = this.turns.get(this.turnKey(agentId, turn))
    if (!entry) return undefined
    return {
      agentId,
      turn,
      phase: entry.phase,
      ...(entry.intent ? { intent: entry.intent } : {}),
      ...(entry.verification ? { verification: entry.verification } : {}),
      retries: entry.retries,
      updatedAt: entry.updatedAt,
    }
  }

  getLatestSnapshot(agentId: string): IntentGuardSnapshot | undefined {
    const turn = this.latestTurn.get(agentId)
    if (turn === undefined) return undefined
    return this.getTurnSnapshot(agentId, turn)
  }

  clearAgent(agentId: string): void {
    this.routes.delete(agentId)
    this.latestTurn.delete(agentId)
    const prefix = `${agentId}::`
    for (const key of this.turns.keys()) {
      if (key.startsWith(prefix)) {
        this.turns.delete(key)
      }
    }
  }

  private pruneOldTurns(agentId: string): void {
    const prefix = `${agentId}::`
    const keys: string[] = []
    for (const key of this.turns.keys()) {
      if (key.startsWith(prefix)) keys.push(key)
    }
    while (keys.length > MAX_RETAINED_TURNS_PER_AGENT) {
      const oldest = keys.shift()
      if (oldest) this.turns.delete(oldest)
    }
  }
}

/** 按优先级解析当前 Agent 所使用的模型路由。 */
export function resolveAgentRoute(agent: Agent, state: IntentGuardState): AgentRoute | undefined {
  const cached = state.getRoute(String(agent.id))
  if (cached?.provider && cached?.model) return cached

  try {
    const header = foldRequestHeader(agent.session.snapshotEvents())
    if (header?.config?.provider && header?.config?.model) {
      return {
        provider: header.config.provider,
        model: header.config.model,
      }
    }
  } catch {
    // 忽略异常回退到 agent.options
  }

  if (agent.options?.provider && agent.options?.model) {
    return {
      provider: agent.options.provider,
      model: agent.options.model,
    }
  }

  return undefined
}

const INTENT_PARSE_SYSTEM = [
  '你是用户的意图提炼与协作路由器。只输出一个紧凑 JSON 对象，禁止输出任何解释、Markdown 或多余文字。',
  'JSON 结构：{"goal":"不超过60字的一句话核心目标","checks":["最多5条具体可核验的子目标或约束"],"teamAdvice":"single或team","suggestedPreset":"dev-squad或research-team或custom","teamReason":"不超过24字原因"}',
  '规则：',
  '1. 只提炼用户明确提出的目标与约束，不擅自脑补；简单问答 checks 为 []。',
  '2. teamAdvice 必须保守（宁缺毋滥）：闲聊、概念问答、单文件局部修改、查单一报错一律填 "single"；仅当明确需要跨多模块实现并验证闭环（suggestedPreset="dev-squad"）或需要并发多路检索对比方案（suggestedPreset="research-team"），或用户明确要求多代理团队协作时才填 "team"。',
].join('\n')

const VALID_PRESETS = new Set<TeamSuggestedPreset>(['dev-squad', 'research-team', 'custom'])

export function normalizeParsedIntent(raw: unknown, rawUserText: string): ParsedIntent {
  const obj = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  const goal = typeof obj.goal === 'string' && obj.goal.trim()
    ? truncateText(obj.goal.trim(), 160)
    : truncateText(rawUserText, 240)

  const checks = Array.isArray(obj.checks)
    ? obj.checks
        .filter((x): x is string => typeof x === 'string' && x.trim().length > 0)
        .slice(0, 5)
        .map(x => truncateText(x.trim(), 100))
    : []

  const rawAdvice = typeof obj.teamAdvice === 'string' ? obj.teamAdvice.trim().toLowerCase() : ''
  const teamAdvice: TeamAdviceMode = rawAdvice === 'team' ? 'team' : 'single'
  const rawPreset = typeof obj.suggestedPreset === 'string' ? obj.suggestedPreset.trim() : ''
  const suggestedPreset: TeamSuggestedPreset | undefined = teamAdvice === 'team'
    ? (VALID_PRESETS.has(rawPreset as TeamSuggestedPreset) ? (rawPreset as TeamSuggestedPreset) : 'dev-squad')
    : undefined
  const teamReason = typeof obj.teamReason === 'string' && obj.teamReason.trim()
    ? truncateText(obj.teamReason.trim(), 48)
    : undefined

  return {
    goal,
    checks,
    rawUserText,
    parsedByLlm: true,
    teamAdvice,
    ...(suggestedPreset ? { suggestedPreset } : {}),
    ...(teamReason ? { teamReason } : {}),
  }
}

const GOAL_VERIFY_SYSTEM = [
  '你是冷静客观的交付核验器。根据「用户目标」和「本轮实际执行摘要」判断是否达成目标。',
  '只输出一个紧凑 JSON 对象，禁止输出任何分析过程或 Markdown 包装。',
  'JSON 结构：{"checks":[{"item":"核验项","pass":true}],"aligned":true,"gap":"若aligned为false，用不超过80字指出具体遗漏或偏差；否则空字符串"}',
  '严格判准：',
  '1. 只依据给出的工具结果与最终回复判定，不臆测未发生的事。',
  '2. 若用户要求已实质完成，或模型已如实说明客观阻塞且未虚假宣称完成，aligned 必须为 true。',
  '3. 仅当明显遗漏用户明确要求的关键步骤、或未实际修改/验证却声称已完成时，aligned 才为 false。',
].join('\n')

export function buildVerifyPrompt(intent: ParsedIntent, digest: TurnDigest): string {
  const lines: string[] = [
    `【用户核心目标】${intent.goal}`,
  ]

  if (intent.checks.length > 0) {
    lines.push('【核验清单】')
    intent.checks.forEach((c, idx) => lines.push(`${idx + 1}. ${c}`))
  } else {
    lines.push(`【原始指令】${truncateText(intent.rawUserText, 400)}`)
  }

  lines.push('')
  lines.push('【本轮工具执行摘要】')
  if (digest.omittedToolCalls > 0) {
    lines.push(`（已省略更早的 ${digest.omittedToolCalls} 次工具调用）`)
  }
  if (digest.toolCalls.length === 0) {
    lines.push('（无工具调用）')
  } else {
    for (const call of digest.toolCalls) {
      const status = !call.completed ? '未完成' : call.isError ? '失败' : '成功'
      lines.push(`- ${call.name}(${call.argsPreview}) -> [${status}] ${call.resultPreview}`)
    }
  }

  lines.push('')
  lines.push(`【助手最终回复摘要】\n${digest.finalAssistantText || '（无文本回复）'}`)
  return lines.join('\n')
}

export function normalizeVerificationResult(raw: unknown): VerificationResult {
  const obj = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  const checks: GoalCheckItem[] = Array.isArray(obj.checks)
    ? obj.checks
        .filter((x): x is Record<string, unknown> => Boolean(x) && typeof x === 'object')
        .slice(0, 6)
        .map(x => ({
          item: typeof x.item === 'string' ? truncateText(x.item, 100) : '',
          pass: Boolean(x.pass),
        }))
        .filter(x => x.item.length > 0)
    : []

  const aligned = typeof obj.aligned === 'boolean' ? obj.aligned : true
  const gap = typeof obj.gap === 'string' ? truncateText(obj.gap.trim(), 200) : ''

  return {
    aligned,
    checks,
    gap,
  }
}

function formatSteerMessage(intent: ParsedIntent, result: VerificationResult): string {
  const failedItems = result.checks.filter(c => !c.pass).map(c => c.item)
  const parts: string[] = [
    `[意图一致性自动核验] 本轮结果与用户目标存在偏差，请补充或修正后再结束。`,
    `用户目标：${intent.goal}`,
  ]
  if (result.gap) {
    parts.push(`核验差距：${result.gap}`)
  }
  if (failedItems.length > 0) {
    parts.push(`未通过项：\n- ${failedItems.join('\n- ')}`)
  }
  return parts.join('\n')
}

export interface IntentGuardHandlers {
  onRequest: (
    payload: { agent: Agent; turn: number; step: number; signal: AbortSignal },
    next: () => Promise<LlmCallConfig>,
  ) => Promise<LlmCallConfig>
  onPreStep: (
    payload: {
      agent: Agent
      messages: import('@deepseek-ai/dsh-llm').UserMessage[]
      turn: number
      step: number
      signal: AbortSignal
    },
    next: () => Promise<PreStepDecision>,
  ) => Promise<PreStepDecision>
  onTurnStopping: (payload: {
    agent: Agent
    turn: number
    signal: AbortSignal
  }) => Promise<void>
  onDisposed: (payload: { agent: Agent }) => void
}

export function createIntentGuardHandlers(
  ctx: Context,
  config: IntentGuardConfig,
  runner: SidecarLlmRunner,
  state = new IntentGuardState(),
): IntentGuardHandlers {
  const log = (...args: unknown[]) => {
    if (config.debugLog) {
      console.info('[dsh-intent-guard]', ...args)
    }
  }

  const isSubagent = (agent: Agent): boolean => {
    return agent.session?.header?.origin === 'subagent'
  }

  const emitUpdate = (agentId: string, turn: number): void => {
    const snapshot = state.getTurnSnapshot(agentId, turn)
    if (!snapshot) return
    try {
      ;(ctx as { emit?: (event: string, payload: unknown) => void }).emit?.('intent-guard/updated', snapshot)
    } catch {
      // 忽略监听器异常
    }
  }

  return {
    async onRequest(payload, next) {
      const resolved = await next()
      if (resolved?.provider && resolved?.model) {
        state.setRoute(String(payload.agent.id), {
          provider: resolved.provider,
          model: resolved.model,
        })
      }
      return resolved
    },

    async onPreStep(payload, next) {
      if (!config.enabled || payload.signal.aborted) {
        return next()
      }
      if (!config.guardSubagents && isSubagent(payload.agent)) {
        return next()
      }

      const humanText = extractHumanUserText(payload.messages)
      if (!humanText) {
        return next()
      }

      const agentId = String(payload.agent.id)
      const turnState = state.ensureTurn(agentId, payload.turn)
      // 同一 Turn 收到新的真人补充指令时，重置验证态并更新目标
      turnState.verifiedPassed = false
      turnState.verification = undefined
      turnState.phase = 'parsing'
      turnState.updatedAt = Date.now()
      emitUpdate(agentId, payload.turn)

      if (
        !config.parseIntentOnStart ||
        isTrivialInput(humanText, config.minPromptLengthForParse, config.bypassInputs)
      ) {
        turnState.intent = {
          goal: truncateText(humanText, 240),
          checks: [],
          rawUserText: humanText,
          parsedByLlm: false,
          teamAdvice: 'single',
        }
        turnState.phase = 'running'
        turnState.updatedAt = Date.now()
        emitUpdate(agentId, payload.turn)
        return next()
      }

      const route = resolveAgentRoute(payload.agent, state)
      if (!route) {
        turnState.intent = {
          goal: truncateText(humanText, 240),
          checks: [],
          rawUserText: humanText,
          parsedByLlm: false,
          teamAdvice: 'single',
        }
        turnState.phase = 'running'
        turnState.updatedAt = Date.now()
        emitUpdate(agentId, payload.turn)
        return next()
      }

      const res = await runner.runJson(route, {
        system: INTENT_PARSE_SYSTEM,
        userPrompt: `用户输入：\n${truncateText(humanText, 1200)}`,
        maxTokens: Math.min(300, config.maxOutputTokens),
        timeoutMs: config.timeoutMs,
        signal: payload.signal,
      })

      if (res.ok) {
        turnState.intent = normalizeParsedIntent(res.data, humanText)
        log(`turn=${payload.turn} parsed intent:`, turnState.intent)
      } else {
        turnState.intent = {
          goal: truncateText(humanText, 240),
          checks: [],
          rawUserText: humanText,
          parsedByLlm: false,
          teamAdvice: 'single',
        }
        log(`turn=${payload.turn} fallback intent (${res.reason})`)
      }

      turnState.phase = 'running'
      turnState.updatedAt = Date.now()
      emitUpdate(agentId, payload.turn)
      return next()
    },

    async onTurnStopping(payload) {
      if (!config.enabled || !config.verifyGoalOnStop || payload.signal.aborted) {
        return
      }
      if (!config.guardSubagents && isSubagent(payload.agent)) {
        return
      }

      const agentId = String(payload.agent.id)
      const turnState = state.getTurn(agentId, payload.turn)
      if (!turnState?.intent) return
      if (turnState.verifiedPassed) return

      const maxRetries = Math.min(5, Math.max(0, config.maxRetriesPerTurn))
      if (turnState.retries >= maxRetries) {
        log(`turn=${payload.turn} reached maxRetries=${maxRetries}, allow stop`)
        turnState.phase = 'skipped'
        turnState.updatedAt = Date.now()
        emitUpdate(agentId, payload.turn)
        return
      }

      const digest = extractTurnDigest(payload.agent.session.snapshotEvents(), payload.turn)
      if (config.requireToolCallsForVerify && !digest.hasToolCalls) {
        turnState.phase = 'skipped'
        turnState.updatedAt = Date.now()
        emitUpdate(agentId, payload.turn)
        return
      }

      const route = resolveAgentRoute(payload.agent, state)
      if (!route) return

      turnState.phase = 'verifying'
      turnState.updatedAt = Date.now()
      emitUpdate(agentId, payload.turn)

      const verifyRes = await runner.runJson(route, {
        system: GOAL_VERIFY_SYSTEM,
        userPrompt: buildVerifyPrompt(turnState.intent, digest),
        maxTokens: config.maxOutputTokens,
        timeoutMs: config.timeoutMs,
        signal: payload.signal,
      })

      if (!verifyRes.ok) {
        log(`turn=${payload.turn} verify skipped (${verifyRes.reason})`)
        turnState.phase = 'skipped'
        turnState.updatedAt = Date.now()
        emitUpdate(agentId, payload.turn)
        return
      }

      const normalized = normalizeVerificationResult(verifyRes.data)
      turnState.verification = normalized
      log(`turn=${payload.turn} verify result:`, normalized)

      if (normalized.aligned) {
        turnState.verifiedPassed = true
        turnState.phase = 'passed'
        turnState.updatedAt = Date.now()
        emitUpdate(agentId, payload.turn)
        return
      }

      turnState.retries += 1
      turnState.phase = 'steering'
      turnState.updatedAt = Date.now()
      emitUpdate(agentId, payload.turn)
      const steerText = formatSteerMessage(turnState.intent, normalized)
      payload.agent.steer(
        createUserMessage({
          content: [{ type: 'text', text: steerText }],
          source: {
            kind: 'intent-guard',
            plugin: PLUGIN_ID,
            form: 'notice',
            summary: boundContextSummary(normalized.gap || '目标一致性校验未通过，继续补齐遗漏项'),
          },
        }),
      )
    },

    onDisposed(payload) {
      state.clearAgent(String(payload.agent.id))
    },
  }
}

export { extractJsonObject }
