/**
 * Improves user-facing approval justifications in two ways:
 * 1. Prompt guidance makes model-written sandbox justifications cover the
 *    preceding work, the reason for the call, and the expected effect.
 * 2. plugin_manager has a fixed, non-model justification in DSH. Before that
 *    approval reaches the card, the plugin asks the current session model to
 *    rewrite its display text into the same three-part explanation.
 *
 * The plugin never answers, rejects, delays indefinitely, or rewrites audit
 * records. If rewriting fails, times out, or is unavailable, the original
 * approval text is shown unchanged.
 */

/** Cordis plugin name used in loader diagnostics. */
export const name = 'approval-justification-clarity'

/** The prompt registry that owns the injected guidance. */
export const inject = ['systemPrompt']

/** Instructions for every model-generated explanation shown in an approval prompt. */
const GUIDANCE = `## Approval justifications

When a call includes \`sandbox_permissions\`, the \`justification\` you provide is shown after a localized prefix such as "Allow this operation with workspace-write permissions:". Write a concise, plain-text continuation of that sentence in the user's current language: one or two sentences, with no headings or labels. Make all three points clear: what you were doing immediately before this call (or the immediate task context that prompted it); why this action and the wider access are needed for the task; and what will actually happen if approved, including the concrete target, effects, scope, and material risks. Do not merely name the tool, restate its arguments, or repeat the mode or permission already in the prefix. Be factual, distinguish known effects from expectations, and never claim the call has already run.`

/** Fixed instructions for rewriting plugin_manager's built-in approval text. */
const REWRITE_SYSTEM = `You rewrite one approval explanation so a user can decide safely. The explanation is shown after a localized prefix such as "Allow this operation with danger-full-access permissions:". Output only the continuation: one or two plain-text sentences in the language of the most recent user message. Do not output headings, labels, Markdown, quotes, or the permission mode.

Cover all three points clearly and concisely:
1. What was being done immediately before this tool call, and what prompted it.
2. Why this tool call and the requested access are needed for the user's task.
3. What will actually happen if approved, including the concrete target, effects, scope, and material risks.

Use only the supplied tool facts and recent conversation. Do not invent a motive or outcome. If the prior context is not explicit, state the immediate task context that prompted the call. Do not claim the call has already run. Do not merely name the tool or restate its arguments.`

/** The one shipped tool whose approval text is assembled from a fixed string. */
const REWRITE_TOOL = 'plugin_manager'

/** Upper bound on how long an approval prompt waits for its rewrite. */
const REWRITE_TIMEOUT_MS = 6000

/** Maximum recent conversation characters sent to the rewrite call. */
const MAX_CONTEXT_CHARS = 6000

/** Maximum accepted length of the rewritten continuation. */
const MAX_REWRITE_CHARS = 600

/** Keep one piece of untrusted or potentially long text bounded. */
function truncate(text, limit) {
  const value = String(text ?? '')
  return value.length <= limit ? value : `${value.slice(0, Math.max(0, limit - 1))}…`
}

/** Render only user-visible text and tool-call facts from one content block. */
function blockText(block) {
  if (block === null || typeof block !== 'object') return ''
  if (block.type === 'text' && typeof block.text === 'string') return block.text
  if (block.type === 'tool-call' && typeof block.name === 'string') {
    return `[tool call ${block.name}: ${truncate(block.arguments ?? '', 500)}]`
  }
  return ''
}

/** Summarize one recent message without exposing reasoning blocks. */
function summarizeMessage(message) {
  const content = message?.content
  let text = ''
  if (typeof content === 'string') text = content
  else if (Array.isArray(content)) text = content.map(blockText).filter(Boolean).join('\n')
  text = text.trim()
  if (text === '') return ''
  const limit = message.role === 'tool' ? 700 : 1200
  const label = message.role === 'user'
    ? 'User'
    : message.role === 'assistant'
      ? 'Assistant'
      : message.role === 'tool'
        ? 'Tool result'
        : String(message.role ?? 'Message')
  return `${label}: ${truncate(text, limit)}`
}

/** Build a bounded recent-conversation transcript for the rewrite call. */
function recentConversation(session) {
  if (!session || typeof session.deriveMessages !== 'function') return ''
  let messages
  try {
    messages = session.deriveMessages()
  } catch {
    return ''
  }
  if (!Array.isArray(messages)) return ''
  const summaries = []
  for (const message of messages) {
    if (!message || message.role === 'system' || message.role === 'developer') continue
    const summary = summarizeMessage(message)
    if (summary !== '') summaries.push(summary)
  }
  const selected = []
  let size = 0
  for (let index = summaries.length - 1; index >= 0; index -= 1) {
    const nextSize = size + summaries[index].length + 1
    if (nextSize > MAX_CONTEXT_CHARS) break
    selected.unshift(summaries[index])
    size = nextSize
  }
  return selected.join('\n')
}

/** Recover the justification suffix from the English audit reason. */
function originalJustification(reason) {
  if (typeof reason !== 'string') return ''
  const match = /^escalate sandbox to [^\s:]+(?: on [\s\S]*? in [\s\S]*?)?: ([\s\S]*)$/.exec(reason)
  return match?.[1] ?? ''
}

/** Replace only the justification suffix in each localized display string. */
function setRewrittenDisplayReason(request, rewritten) {
  if (!request.displayReason || typeof request.displayReason !== 'object') return false
  const original = originalJustification(request.reason)
  if (original === '') return false
  const next = {}
  let changed = false
  for (const [locale, value] of Object.entries(request.displayReason)) {
    if (typeof value !== 'string') continue
    if (value.endsWith(original)) {
      next[locale] = value.slice(0, value.length - original.length) + rewritten
      changed = true
    } else {
      next[locale] = value
    }
  }
  if (!changed) return false
  try {
    request.displayReason = next
    return true
  } catch {
    return false
  }
}

/**
 * Ask the current session model for a three-part rewrite of plugin_manager's
 * fixed approval text. Any failure returns undefined so the original text is
 * shown and the approval flow continues.
 */
async function rewriteApproval(ctx, request) {
  if (request.toolName !== REWRITE_TOOL) return undefined
  if (request.signal?.aborted) return undefined
  const llm = ctx.get('llm')
  if (llm === undefined || typeof llm.stream !== 'function') return undefined
  const session = request.agent?.session
  const route = session?.requestHeader?.()?.config ?? ctx.get('agentDefaultModel')?.currentSelection()
  if (!route?.provider || !route?.model) return undefined
  const original = originalJustification(request.reason) || request.reason || ''
  const context = recentConversation(session)
  const userPrompt = [
    `Tool: ${request.toolName}`,
    `Existing approval text (generic and incomplete; do not copy it verbatim):\n${truncate(original, 1500)}`,
    context === ''
      ? 'Recent conversation context: (not available)'
      : `Recent conversation context (oldest to newest):\n${context}`,
    'The current pending tool call is the last tool call in the conversation.',
  ].join('\n\n')
  const controller = new AbortController()
  const onAbort = () => controller.abort(request.signal?.reason)
  request.signal?.addEventListener('abort', onAbort, { once: true })
  const timer = setTimeout(
    () => controller.abort(new Error('approval justification rewrite timed out')),
    REWRITE_TIMEOUT_MS,
  )
  try {
    let text = ''
    const stream = llm.stream({
      provider: route.provider,
      model: route.model,
      system: REWRITE_SYSTEM,
      messages: [{ role: 'user', content: [{ type: 'text', text: userPrompt }] }],
      maxTokens: 220,
      temperature: 0,
      signal: controller.signal,
      ...(session?.id === undefined ? {} : { sessionId: session.id }),
    })
    for await (const chunk of stream) {
      if (chunk?.type === 'text-delta' && typeof chunk.text === 'string') text += chunk.text
      if (chunk?.type === 'finish' && (chunk.reason?.kind === 'error' || chunk.reason?.kind === 'aborted')) {
        throw new Error('approval justification rewrite failed')
      }
    }
    if (request.signal?.aborted) return undefined
    const normalized = text
      .replace(/\s+/g, ' ')
      .trim()
      .replace(/^["'“”「」]+|["'“”「」]+$/g, '')
      .trim()
    if (normalized.length < 8 || normalized.length > MAX_REWRITE_CHARS) return undefined
    return normalized
  } finally {
    clearTimeout(timer)
    request.signal?.removeEventListener('abort', onAbort)
  }
}

/**
 * Register the guidance in the calling scope, which makes it available to the
 * current agent and to agents that inherit this plugin composition.
 * @param ctx - context carrying the system-prompt registry.
 */
export function apply(ctx) {
  ctx.systemPrompt.section({
    name: 'approval:justification-clarity',
    // Place it after the tool guidance, where the model is deciding how to call tools.
    order: ctx.systemPrompt.getSectionOrder('TOOLS_SDK') + 100,
    interpolate: false,
    text: GUIDANCE,
    retirement: 'The approval-justification guidance no longer applies.',
  })

  // Run before the terminal approval answerer so the displayed text changes,
  // while the already-appended audit reason remains untouched.
  ctx.on('approval/request', async (request, next) => {
    if (request.toolName === REWRITE_TOOL) {
      try {
        const rewritten = await rewriteApproval(ctx, request)
        if (rewritten !== undefined) setRewrittenDisplayReason(request, rewritten)
      } catch {
        // Fail soft: an unavailable or slow model must never block or alter the approval decision.
      }
    }
    return next()
  }, { prepend: true })
}
