export type ToolCall = {
  name: string
  arguments: Record<string, unknown>
  duration_ms: number
  error: string | null
  result: unknown
}

export type Source = { id: string; type: string; label: string; cited: boolean }

export type AskResponse = {
  question: string
  answer: string
  kind: "tools" | "workflow" | "stub" | "decline"
  route: string | null
  route_score: number | null
  route_scores: Record<string, number>
  tools_offered: string[]
  tool_calls: ToolCall[]
  sources: Source[]
  citations: string[]
  removed_citations: string[]
  llm_steps: number
  prompt_tokens: number
  completion_tokens: number
  latency_ms: number
}

export type Health = {
  llm: { model: string; url: string; ok: boolean }
  embeddings: { model: string; ok: boolean }
}

export type Example = { label: string; q: string }

/** Progress events from POST /api/ask/stream, one JSON object per line. `t_ms` = time since the request began. */
export type StreamEvent = { t_ms: number } & (
  | { type: "route_start" }
  | { type: "route_end"; route: string | null; score: number | null; kind: AskResponse["kind"]; tools: string[] }
  | { type: "llm_start"; step: number; tools_offered: boolean }
  | { type: "llm_end"; step: number; tool_calls: number; completion_tokens: number }
  | { type: "tool_start"; name: string; arguments: Record<string, unknown> }
  | {
      type: "tool_end"
      name: string
      duration_ms: number
      error: string | null
      found: boolean
      source_ids: string[]
      sources: Omit<Source, "cited">[]
    }
  | { type: "verify_start" }
  | { type: "verify_end"; valid: string[]; removed: string[] }
  | { type: "done"; result: AskResponse }
  | { type: "error"; message: string }
)

async function askStream(question: string, onEvent: (e: StreamEvent) => void): Promise<AskResponse> {
  const res = await fetch("/api/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  })
  if (!res.ok || !res.body) throw new Error(`${res.status} ${res.statusText}: ${await res.text()}`)

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ""
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += value
    const lines = buffer.split("\n")
    buffer = lines.pop() ?? ""
    for (const line of lines) {
      if (!line.trim()) continue
      const event = JSON.parse(line) as StreamEvent
      if (event.type === "error") throw new Error(event.message)
      onEvent(event)
      if (event.type === "done") return event.result
    }
  }
  throw new Error("The answer stream ended early")
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}: ${await res.text()}`)
  return res.json() as Promise<T>
}

export const api = {
  health: () => fetch("/api/health").then((r) => json<Health>(r)),
  examples: () => fetch("/api/examples").then((r) => json<Example[]>(r)),
  ask: (question: string) =>
    fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    }).then((r) => json<AskResponse>(r)),
  askStream,
}
