import type { Context } from '@deepseek-ai/cordis'
import { createIntentGuardHandlers, IntentGuardState } from './intent-guard.ts'
import { SidecarLlmRunner } from './llm-runner.ts'
import { Config, PLUGIN_ID, type IntentGuardConfig } from './types.ts'

export * from './types.ts'
export * from './session-digest.ts'
export * from './llm-runner.ts'
export * from './intent-guard.ts'

export const name = PLUGIN_ID
export const inject = ['agents', 'llm']
export { Config }

export function apply(ctx: Context, rawConfig: Partial<IntentGuardConfig> = {}): void {
  const config: IntentGuardConfig = Config(rawConfig)
  const state = new IntentGuardState()
  const runner = new SidecarLlmRunner(ctx)
  const handlers = createIntentGuardHandlers(ctx, config, runner, state)

  ctx.effect(() => ctx.on('agent/request', handlers.onRequest), 'intent-guard: agent/request')
  ctx.effect(() => ctx.on('agent/pre-step', handlers.onPreStep), 'intent-guard: agent/pre-step')
  ctx.effect(() => ctx.on('agent/turn-stopping', handlers.onTurnStopping), 'intent-guard: agent/turn-stopping')
  ctx.effect(() => ctx.on('agent/disposed', handlers.onDisposed), 'intent-guard: agent/disposed')
}
