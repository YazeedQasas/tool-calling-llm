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
}
