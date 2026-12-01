import { describe, expect, it, vi } from 'vitest'
import { createUserMessage, type GenerateOptions, type StreamChunk, type UserMessage } from '@deepseek-ai/dsh-llm'
import type { Agent, PreStepDecision } from '@deepseek-ai/dsh-agent'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import {
  Config,
  IntentGuardState,
  SidecarLlmRunner,
  apply,
  createIntentGuardHandlers,
  extractJsonObject,
  extractTurnDigest,
  isTrivialInput,
  normalizeParsedIntent,
  selectLowestReasoningEffort,
  truncateHeadTail,
} from '../src/index.ts'

function createMockAgent(
  id: string,
  events: SessionEvent[] = [],
  options: { provider?: string; model?: string } = { provider: 'deepseek', model: 'deepseek-reasoner' },
) {
  const steered: UserMessage[] = []
  const agent = {
    id,
    options,
    session: {
      snapshotEvents: () => events,
    },
    steer: (msg: UserMessage) => {
      steered.push(msg)
    },
  } as unknown as Agent

  return { agent, steered }
}

function makeTextStream(text: string): AsyncIterable<StreamChunk> {
  return {
    async *[Symbol.asyncIterator]() {
      yield { type: 'block-start', index: 0, blockType: 'text' }
      yield { type: 'text-delta', index: 0, text }
      yield { type: 'finish', reason: { kind: 'stop' } }
    },
  }
}

describe('selectLowestReasoningEffort', () => {
  it('picks lowest effort when none/low/minimal exist', () => {
    expect(
      selectLowestReasoningEffort([
        { id: 'high' as never, name: 'High' },
        { id: 'low' as never, name: 'Low' },
        { id: 'none' as never, name: 'None' },
      ]),
    ).toBe('none')

    expect(
      selectLowestReasoningEffort([
        { id: 'medium' as never, name: 'Medium' },
        { id: 'low' as never, name: 'Low' },
      ]),
    ).toBe('low')
  })

  it('returns undefined when efforts are absent or unrecognized', () => {
    expect(selectLowestReasoningEffort(undefined)).toBeUndefined()
    expect(selectLowestReasoningEffort([])).toBeUndefined()
    expect(selectLowestReasoningEffort([{ id: 'custom-x' as never, name: 'Custom' }])).toBeUndefined()
  })
})

describe('extractJsonObject', () => {
  it('parses plain JSON, fenced JSON, and strips think tags and trailing commas', () => {
    expect(extractJsonObject('{"aligned":true,"gap":""}')).toEqual({ aligned: true, gap: '' })
    expect(
      extractJsonObject('<think>long reasoning...</think>\n```json\n{"goal":"fix bug","checks":["run test",],}\n```'),
    ).toEqual({ goal: 'fix bug', checks: ['run test'] })
    expect(extractJsonObject('not json at all')).toBeNull()
  })
})

describe('extractTurnDigest', () => {
  it('extracts only the requested turn events and pairs tool call & result', () => {
    const events = [
      { type: 'turn/start', seq: 1, time: 1, data: { turn: 1 } },
      {
        type: 'tool/call',
        seq: 2,
        time: 2,
        data: { turn: 1, step: 0, callId: 'c0', name: 'old_tool', arguments: '{}' },
      },
      { type: 'turn/start', seq: 3, time: 3, data: { turn: 2 } },
      {
        type: 'user/message',
        seq: 4,
        time: 4,
        surfaceOp: 'append',
        data: createUserMessage({ content: [{ type: 'text', text: '修复超时配置并运行测试' }], source: { kind: 'user' } }),
      },
      {
        type: 'tool/call',
        seq: 5,
        time: 5,
        data: { turn: 2, step: 0, callId: 'c1', name: 'edit_file', arguments: '{"path":"a.ts"}' },
      },
      {
        type: 'tool/result',
        seq: 6,
        time: 6,
        surfaceOp: 'append',
        data: {
          turn: 2,
          step: 0,
          message: {
            id: 'm1',
            role: 'user',
            source: { kind: 'tool', callId: 'c1' },
            content: [
              {
                type: 'tool-result',
                toolCallId: 'c1',
                isError: false,
                content: [{ type: 'text', text: 'updated a.ts successfully' }],
              },
            ],
          },
        },
      },
      {
        type: 'assistant/message',
        seq: 7,
        time: 7,
        surfaceOp: 'append',
        data: {
          turn: 2,
          step: 1,
          stream: [],
          message: {
            id: 'a1',
            role: 'assistant',
            source: { kind: 'model', provider: 'deepseek', model: 'deepseek-reasoner' },
            content: [{ type: 'text', text: '我已经修改了 a.ts 的超时配置。' }],
          },
        },
      },
    ] as unknown as SessionEvent[]

    const digest = extractTurnDigest(events, 2)
    expect(digest.hasToolCalls).toBe(true)
    expect(digest.toolCalls).toHaveLength(1)
    expect(digest.toolCalls[0]).toMatchObject({
      callId: 'c1',
      name: 'edit_file',
      completed: true,
      isError: false,
      resultPreview: 'updated a.ts successfully',
    })
    expect(digest.finalAssistantText).toContain('我已经修改了 a.ts')
  })

  it('preserves head and tail for long assistant messages', () => {
    const longText = `开头摘要：已完成扫描。${'中间细节内容'.repeat(400)}末尾结论：全部 12 项检查均通过。`
    const digested = truncateHeadTail(longText, 1400, 400)
    expect(digested.length).toBeLessThanOrEqual(1420)
    expect(digested).toContain('开头摘要：已完成扫描。')
    expect(digested).toContain('末尾结论：全部 12 项检查均通过。')
    expect(digested).toContain('省略中间')
  })
})

describe('intent guard lifecycle handlers', () => {
  it('parses intent with lowest reasoning effort and steers once when misaligned', async () => {
    const streamCalls: GenerateOptions[] = []
    const mockCtx = {
      llm: {
        resolveModelInfo: vi.fn(async () => ({
          provider: 'deepseek',
          id: 'deepseek-reasoner',
          name: 'DeepSeek Reasoner',
          reasoning: {
            efforts: [
              { id: 'low', name: 'Low' },
              { id: 'high', name: 'High' },
            ],
          },
        })),
        stream: vi.fn((opts: GenerateOptions) => {
          streamCalls.push(opts)
          if (streamCalls.length === 1) {
            return makeTextStream(
              '{"goal":"修改超时配置并运行测试验证","checks":["修改超时配置","运行测试并确认通过"]}',
            )
          }
          if (streamCalls.length === 2) {
            return makeTextStream(
              '{"checks":[{"item":"修改超时配置","pass":true},{"item":"运行测试并确认通过","pass":false}],"aligned":false,"gap":"未运行测试，请补充执行测试验证"}',
            )
          }
          return makeTextStream(
            '{"checks":[{"item":"修改超时配置","pass":true},{"item":"运行测试并确认通过","pass":true}],"aligned":true,"gap":""}',
          )
        }),
      },
    } as never

    const config = Config({ maxRetriesPerTurn: 1 })
    const state = new IntentGuardState()
    const runner = new SidecarLlmRunner(mockCtx)
    const handlers = createIntentGuardHandlers(mockCtx, config, runner, state)

    const events = [
      { type: 'turn/start', seq: 1, time: 1, data: { turn: 1 } },
      {
        type: 'tool/call',
        seq: 2,
        time: 2,
        data: { turn: 1, step: 0, callId: 'c1', name: 'edit_file', arguments: '{}' },
      },
      {
        type: 'assistant/message',
        seq: 3,
        time: 3,
        surfaceOp: 'append',
        data: {
          turn: 1,
          step: 0,
          stream: [],
          message: {
            id: 'a1',
            role: 'assistant',
            source: { kind: 'model', provider: 'deepseek', model: 'deepseek-reasoner' },
            content: [{ type: 'text', text: '已修改超时配置。' }],
          },
        },
      },
    ] as unknown as SessionEvent[]

    const { agent, steered } = createMockAgent('agent-1', events)
    const controller = new AbortController()
    const userMsg = createUserMessage({
      content: [{ type: 'text', text: '帮我修改配置文件里的超时参数并运行全部单元测试确认通过' }],
      source: { kind: 'user' },
    })

    const nextDecision: PreStepDecision = { kind: 'enter', messages: [userMsg] }
    const preDecision = await handlers.onPreStep(
      { agent, messages: [userMsg], turn: 1, step: 0, signal: controller.signal },
      async () => nextDecision,
    )
    expect(preDecision).toBe(nextDecision)

    await handlers.onRequest(
      { agent, turn: 1, step: 0, signal: controller.signal },
      async () => ({ provider: 'deepseek', model: 'deepseek-reasoner' }),
    )

    // 第一次停止：校验不通过，触发一次 steer
    await handlers.onTurnStopping({ agent, turn: 1, signal: controller.signal })
    expect(steered).toHaveLength(1)
    expect((steered[0].content[0] as { text: string }).text).toContain('未运行测试')
    expect(streamCalls[0].reasoningEffort).toBe('low')
    expect(streamCalls[0].tools).toBeUndefined()

    // 第二次停止：已达 maxRetriesPerTurn=1，直接放行不再无限循环
    await handlers.onTurnStopping({ agent, turn: 1, signal: controller.signal })
    expect(steered).toHaveLength(1)
    expect(streamCalls).toHaveLength(2)
  })

  it('skips LLM parsing for trivial inputs and skips stop verification when no tool calls occurred', async () => {
    const streamFn = vi.fn()
    const mockCtx = {
      llm: {
        resolveModelInfo: vi.fn(),
        stream: streamFn,
      },
    } as never

    const config = Config({})
    const handlers = createIntentGuardHandlers(mockCtx, config, new SidecarLlmRunner(mockCtx))
    const { agent, steered } = createMockAgent('agent-2', [
      { type: 'turn/start', seq: 1, time: 1, data: { turn: 1 } },
    ] as unknown as SessionEvent[])

    const controller = new AbortController()
    const msg = createUserMessage({
      content: [{ type: 'text', text: '用一句话解释什么是热重载' }],
      source: { kind: 'user' },
    })

    await handlers.onPreStep(
      { agent, messages: [msg], turn: 1, step: 0, signal: controller.signal },
      async () => ({ kind: 'enter', messages: [msg] }),
    )
    await handlers.onTurnStopping({ agent, turn: 1, signal: controller.signal })

    expect(streamFn).not.toHaveBeenCalled()
    expect(steered).toHaveLength(0)
  })

  it('does not steer when user aborted the signal', async () => {
    const streamFn = vi.fn()
    const mockCtx = { llm: { resolveModelInfo: vi.fn(), stream: streamFn } } as never
    const config = Config({})
    const state = new IntentGuardState()
    const handlers = createIntentGuardHandlers(mockCtx, config, new SidecarLlmRunner(mockCtx), state)
    const { agent, steered } = createMockAgent('agent-3', [])
    const controller = new AbortController()
    controller.abort()

    await handlers.onTurnStopping({ agent, turn: 1, signal: controller.signal })
    expect(streamFn).not.toHaveBeenCalled()
    expect(steered).toHaveLength(0)
  })

  it('supports parseIntentOnStart=false while still verifying goal on stop, and fails open on invalid JSON', async () => {
    let callCount = 0
    const mockCtx = {
      llm: {
        resolveModelInfo: vi.fn(async () => ({ provider: 'deepseek', id: 'deepseek-chat', name: 'Chat' })),
        stream: vi.fn(() => {
          callCount += 1
          if (callCount === 1) {
            return makeTextStream('{"checks":[{"item":"删除临时文件","pass":false}],"aligned":false,"gap":"尚未删除临时文件"}')
          }
          return makeTextStream('broken non-json output')
        }),
      },
    } as never

    const config = Config({ parseIntentOnStart: false, maxRetriesPerTurn: 2 })
    const state = new IntentGuardState()
    const handlers = createIntentGuardHandlers(mockCtx, config, new SidecarLlmRunner(mockCtx), state)

    const events = [
      { type: 'turn/start', seq: 1, time: 1, data: { turn: 1 } },
      { type: 'tool/call', seq: 2, time: 2, data: { turn: 1, step: 0, callId: 'c1', name: 'list_dir', arguments: '{}' } },
    ] as unknown as SessionEvent[]
    const { agent, steered } = createMockAgent('agent-4', events)
    const controller = new AbortController()
    const msg = createUserMessage({
      content: [{ type: 'text', text: '帮我清理工作区中的多余临时文件并汇报结果' }],
      source: { kind: 'user' },
    })

    await handlers.onPreStep(
      { agent, messages: [msg], turn: 1, step: 0, signal: controller.signal },
      async () => ({ kind: 'enter', messages: [msg] }),
    )
    expect(callCount).toBe(0)
    expect(state.getTurn('agent-4', 1)?.intent?.parsedByLlm).toBe(false)

    // 第一次校验未通过 -> 触发 steer
    await handlers.onTurnStopping({ agent, turn: 1, signal: controller.signal })
    expect(callCount).toBe(1)
    expect(steered).toHaveLength(1)

    // 第二次校验返回非法 JSON -> 安全放行（fail-open），不抛出异常也不再 steer
    await handlers.onTurnStopping({ agent, turn: 1, signal: controller.signal })
    expect(callCount).toBe(2)
    expect(steered).toHaveLength(1)

    // agent 销毁后清理缓存
    handlers.onDisposed({ agent })
    expect(state.getTurn('agent-4', 1)).toBeUndefined()
  })

  it('registers all four lifecycle hooks and intentGuard service via ctx.effect in apply()', () => {
    const events: string[] = []
    const provideFn = vi.fn(() => () => {})
    const mockCtx = {
      effect: vi.fn((fn: () => unknown) => fn()),
      provide: provideFn,
      on: vi.fn((eventName: string) => {
        events.push(eventName)
        return () => {}
      }),
    } as never

    apply(mockCtx, {})
    expect(provideFn).toHaveBeenCalledWith('intentGuard', expect.objectContaining({
      getLatestSnapshot: expect.any(Function),
      getTurnSnapshot: expect.any(Function),
    }))
    expect(events).toEqual(['agent/request', 'agent/pre-step', 'agent/turn-stopping', 'agent/disposed'])
  })

  it('skips subagent sessions by default when guardSubagents=false and emits snapshots for root agent', async () => {
    const streamFn = vi.fn(() =>
      makeTextStream('{"goal":"验证子代理过滤与快照推送","checks":["跳过子代理","推送快照"]}'),
    )
    const emitted: unknown[] = []
    const mockCtx = {
      emit: vi.fn((_ev: string, payload: unknown) => emitted.push(payload)),
      llm: {
        resolveModelInfo: vi.fn(async () => ({ provider: 'deepseek', id: 'deepseek-chat', name: 'Chat' })),
        stream: streamFn,
      },
    } as never

    const config = Config({})
    const state = new IntentGuardState()
    const handlers = createIntentGuardHandlers(mockCtx, config, new SidecarLlmRunner(mockCtx), state)
    const subMsg = createUserMessage({
      content: [{ type: 'text', text: '这是一条派发给子代理执行的长任务说明文本' }],
      source: { kind: 'user' },
    })

    const subAgent = {
      id: 'sub-1',
      options: { provider: 'deepseek', model: 'deepseek-chat' },
      session: {
        header: { origin: 'subagent' },
        snapshotEvents: () => [],
      },
      steer: vi.fn(),
    } as unknown as Agent

    await handlers.onPreStep(
      { agent: subAgent, messages: [subMsg], turn: 1, step: 0, signal: new AbortController().signal },
      async () => ({ kind: 'enter', messages: [subMsg] }),
    )
    expect(streamFn).not.toHaveBeenCalled()
    expect(state.getLatestSnapshot('sub-1')).toBeUndefined()

    const { agent: rootAgent } = createMockAgent('root-1', [])
    await handlers.onPreStep(
      { agent: rootAgent, messages: [subMsg], turn: 1, step: 0, signal: new AbortController().signal },
      async () => ({ kind: 'enter', messages: [subMsg] }),
    )
    expect(streamFn).toHaveBeenCalledTimes(1)
    expect(state.getLatestSnapshot('root-1')?.phase).toBe('running')
    expect(emitted.length).toBeGreaterThanOrEqual(2)
  })
})

describe('IntentGuardState retained-turn pruning', () => {
  it('keeps exactly the newest 20 turns and evicts only the oldest on the 21st', () => {
    const state = new IntentGuardState()

    // 恰好 20 轮：位于上限，不触发淘汰，最旧一轮仍在
    for (let turn = 1; turn <= 20; turn += 1) {
      state.ensureTurn('agent-prune', turn)
    }
    expect(state.getTurn('agent-prune', 1)).toBeDefined()
    expect(state.getTurn('agent-prune', 20)).toBeDefined()

    // 第 21 轮：跨过上限一个，仅最旧的 turn=1 被淘汰
    state.ensureTurn('agent-prune', 21)
    expect(state.getTurn('agent-prune', 1)).toBeUndefined()
    expect(state.getTurn('agent-prune', 2)).toBeDefined()
    expect(state.getTurn('agent-prune', 21)).toBeDefined()

    const retained = Array.from({ length: 21 }, (_, idx) => idx + 1)
      .filter(turn => state.getTurn('agent-prune', turn) !== undefined)
    expect(retained).toHaveLength(20)
    expect(retained[0]).toBe(2)
    expect(retained[19]).toBe(21)
    expect(state.getLatestSnapshot('agent-prune')?.turn).toBe(21)

    // 淘汰按 agent 前缀隔离：另一 agent 的轮次不会被本 agent 的淘汰波及
    state.ensureTurn('agent-other', 1)
    state.ensureTurn('agent-prune', 22)
    expect(state.getTurn('agent-other', 1)).toBeDefined()
    expect(state.getTurn('agent-prune', 2)).toBeUndefined()
    expect(state.getTurn('agent-prune', 22)).toBeDefined()
  })
})

describe('normalizeParsedIntent team routing advice', () => {
  it('defaults teamAdvice to single and preserves valid team suggestion fields', () => {
    const simple = normalizeParsedIntent({ goal: '解释报错原因', checks: [] }, '为什么报空指针')
    expect(simple.teamAdvice).toBe('single')
    expect(simple.suggestedPreset).toBeUndefined()

    const complex = normalizeParsedIntent(
      {
        goal: '重构认证与授权并补充全量测试',
        checks: ['后端会话校验', '前端登录页', '单测通过'],
        teamAdvice: 'team',
        suggestedPreset: 'dev-squad',
        teamReason: '需跨前后端改造与测试验证',
      },
      '重构认证与授权并补充全量测试',
    )
    expect(complex.teamAdvice).toBe('team')
    expect(complex.suggestedPreset).toBe('dev-squad')
    expect(complex.teamReason).toBe('需跨前后端改造与测试验证')

    const fallbackPreset = normalizeParsedIntent(
      { goal: '对比方案', checks: [], teamAdvice: 'TEAM', suggestedPreset: 'unknown-role' },
      '对比三个架构方案差异',
    )
    expect(fallbackPreset.teamAdvice).toBe('team')
    expect(fallbackPreset.suggestedPreset).toBe('dev-squad')
  })

  it('keeps standard short Q&A trivial while routing compact heavy/team tasks through LLM parsing', () => {
    const cfg = Config({})
    expect(cfg.minPromptLengthForParse).toBe(20)
    expect(isTrivialInput('你好！', cfg.minPromptLengthForParse, cfg.bypassInputs)).toBe(true)
    expect(isTrivialInput('ok.', cfg.minPromptLengthForParse, cfg.bypassInputs)).toBe(true)
    expect(isTrivialInput('用一句话解释什么是热重载', cfg.minPromptLengthForParse, cfg.bypassInputs)).toBe(true)
    expect(isTrivialInput('重构登录模块并补测试', cfg.minPromptLengthForParse, cfg.bypassInputs)).toBe(false)
    expect(isTrivialInput('并发对比四个插件', cfg.minPromptLengthForParse, cfg.bypassInputs)).toBe(false)
  })
})
// 回归用例：确认 20 轮保留上限与按 agent 前缀隔离的淘汰行为不被破坏
