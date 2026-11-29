# `@civilization/dsh-intent-guard`

DeepSeek Harness (DSH) 轻量旁路**意图解析与目标一致性校验**插件。

在**复用当前 Agent 正在使用的同一模型**前提下，通过独立低推理旁路完成闭环守卫：
- **开始阶段（`agent/pre-step`）**：提炼本轮用户核心目标与最多 5 条可核验 Checklist（对主对话流零侵入、界面干净）。
- **结束阶段（`agent/turn-stopping`）**：在 Turn 即将关闭前，抽取本轮脱水后的工具执行摘要与最终回复，核验实际行为是否与用户目标一致；若存在明显遗漏或偏差，通过 `agent.steer(...)` 自动拉回补齐。

---

## ✨ 设计亮点（解决旁路“跑很长一串”问题）

1. **同模型自动降档推理强度**：通过 `ctx.llm.resolveModelInfo()` 读取当前模型支持的 `reasoning.efforts`，自动挑选最低档（优先 `off` / `none` / `minimal` / `low`），避免继承主对话的高推理长思维链。
2. **One-shot 物理封顶**：旁路请求**不挂载 `tools`**、`temperature: 0`、限制 `maxOutputTokens`（默认 `320`），并带独立 `AbortSignal.timeout` 超时熔断（默认 `8000ms`），超时或异常一律安全放行（fail-open），绝不阻塞主对话。
3. **事件流脱水输入**：只读取当前 Turn 最后一个 `turn/start` 之后的用户输入、最近 20 条工具调用/结果截断摘要及最终回复首尾摘要（超长回复保留开头 400 字与末尾结论部分），不把全量历史和大段文件内容塞进旁路。
4. **分级按需触发**：
   - 简短确认词（如 `继续`、`好的`、`ok`）或短句直接跳过开头 LLM 解析；
   - 默认仅在**本轮产生过工具调用**时才执行收尾校验（`requireToolCallsForVerify: true`），纯文本问答零额外延迟。
5. **防死循环上限**：同一 Turn 最多自动纠偏 `maxRetriesPerTurn` 次（默认 `1` 次），且响应用户 `AbortSignal` 取消。

---

## ⚙️ 配置项说明

| 配置项 | 类型 | 默认值 | 说明 |
| :--- | :--- | :---: | :--- |
| `enabled` | `boolean` | `true` | 是否启用意图解析与目标一致性校验守卫 |
| `guardSubagents` | `boolean` | `false` | 是否对 Subagent 子代理会话也独立运行意图守卫（默认仅守护根 Lead） |
| `parseIntentOnStart` | `boolean` | `true` | 是否在 Turn 开始时调用旁路提炼结构化目标与核验清单（关闭时直接使用原句作为目标） |
| `verifyGoalOnStop` | `boolean` | `true` | 是否在 Turn 结束前核验实际行为是否与用户目标一致 |
| `requireToolCallsForVerify` | `boolean` | `true` | 仅当本轮产生过工具调用时才执行收尾校验 |
| `minPromptLengthForParse` | `number` | `20` | 触发开头 LLM 意图解析的最小字符数，短于该值直接保留原文作为目标 |
| `maxRetriesPerTurn` | `number` | `1` | 同一个 Turn 内校验未通过时的最大自动纠偏次数（上限 `5`） |
| `maxOutputTokens` | `number` | `320` | 旁路单次最大输出 Token 数（代码内钳位在 `100~1024`） |
| `timeoutMs` | `number` | `8000` | 旁路单次调用超时时间（毫秒） |
| `bypassInputs` | `string[]` | `["继续", "好的", ...]` | 匹配这些简短确认词时直接跳过意图解析 |
| `debugLog` | `boolean` | `false` | 是否在控制台打印意图解析与一致性校验日志 |

---

## 🛠️ 构建、测试与本地挂载

```powershell
# 1. 进入插件目录
cd d:\project\dsh-plugins\dsh-intent-guard

# 2. 类型检查、运行单元测试并构建
pnpm typecheck
pnpm test
pnpm build
```

如需在本地 DSH `web` Profile 中启用，可在 `C:\Users\14724\.dsh\profiles\web\package.json` 的 `dependencies` 与 `dsh.profile.bundles` 中挂载 `@civilization/dsh-intent-guard`（参考仓库根目录 `README.md`）。
