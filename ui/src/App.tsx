import { useEffect, useRef, useState } from "react"
import { ArrowUp, Scale } from "lucide-react"

import { AnswerCard } from "@/components/answer-card"
import { ThinkingTrace } from "@/components/thinking-trace"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Textarea } from "@/components/ui/textarea"
import { api, type AskResponse, type Example, type Health, type StreamEvent } from "@/lib/api"
import { cn } from "@/lib/utils"

type Turn = {
  id: number
  question: string
  startedAt: number
  events: StreamEvent[]
  response?: AskResponse
  error?: string
}

export default function App() {
  const [turns, setTurns] = useState<Turn[]>([])
  const [input, setInput] = useState("")
  const [busy, setBusy] = useState(false)
  const [health, setHealth] = useState<Health | null>(null)
  const [examples, setExamples] = useState<Example[]>([])
  const bottom = useRef<HTMLDivElement>(null)

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null))
    api.examples().then(setExamples).catch(() => setExamples([]))
  }, [])

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" })
  }, [turns])

  async function send(question: string) {
    const q = question.trim()
    if (!q || busy) return
    const id = Date.now()
    setTurns((t) => [...t, { id, question: q, startedAt: Date.now(), events: [] }])
    setInput("")
    setBusy(true)
    const update = (f: (turn: Turn) => Turn) => setTurns((t) => t.map((x) => (x.id === id ? f(x) : x)))
    try {
      const response = await api.askStream(q, (e) => update((x) => ({ ...x, events: [...x.events, e] })))
      setTurns((t) => t.map((x) => (x.id === id ? { ...x, response } : x)))
    } catch (e) {
      setTurns((t) => t.map((x) => (x.id === id ? { ...x, error: String(e) } : x)))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex min-h-svh flex-col bg-background">
      <header className="sticky top-0 z-10 border-b bg-background/90 backdrop-blur">
        <div className="mx-auto flex max-w-3xl items-center gap-3 px-4 py-3">
          <div className="flex size-8 items-center justify-center rounded-lg bg-primary text-primary-foreground">
            <Scale className="size-4" />
          </div>
          <div className="leading-tight">
            <h1 className="text-sm font-semibold">Local Legal Assistant</h1>
            <p className="text-xs text-muted-foreground">Intent-routed · runs fully on this machine</p>
          </div>
          <Badge variant="outline" className="ms-auto">Demo · synthetic data</Badge>
          <ModelStatus health={health} />
        </div>
      </header>

      <main className="mx-auto w-full max-w-3xl flex-1 space-y-6 px-4 py-6">
        {turns.length === 0 && <Welcome examples={examples} onPick={send} />}
        {turns.map((t) => (
          <div key={t.id} className="space-y-3">
            <div className="flex justify-end">
              <div dir="auto" className="max-w-[85%] rounded-2xl bg-primary px-4 py-2 text-[15px] text-primary-foreground">
                {t.question}
              </div>
            </div>
            {(t.events.length > 0 || !t.error) && (
              <ThinkingTrace
                events={t.events}
                running={!t.response && !t.error}
                startedAt={t.startedAt}
                totalMs={t.response?.latency_ms}
              />
            )}
            {t.response ? (
              <AnswerCard data={t.response} />
            ) : t.error ? (
              <Card className="border-destructive/50">
                <CardContent className="text-sm text-destructive">
                  Request failed: {t.error}. Is the backend running (python -m src.api) and LM Studio up?
                </CardContent>
              </Card>
            ) : null}
          </div>
        ))}
        <div ref={bottom} />
      </main>

      <footer className="sticky bottom-0 border-t bg-background/95 backdrop-blur">
        <form
          className="mx-auto max-w-3xl space-y-2 px-4 py-3"
          onSubmit={(e) => {
            e.preventDefault()
            send(input)
          }}
        >
          {turns.length > 0 && examples.length > 0 && (
            <div className="flex gap-1.5 overflow-x-auto pb-1">
              {examples.map((ex) => (
                <button
                  key={ex.q}
                  type="button"
                  disabled={busy}
                  onClick={() => send(ex.q)}
                  className="shrink-0 rounded-full border px-2.5 py-1 text-xs text-muted-foreground hover:bg-muted disabled:opacity-50"
                >
                  {ex.label}
                </button>
              ))}
            </div>
          )}
          <div className="relative">
            <Textarea
              dir="auto"
              rows={2}
              value={input}
              placeholder="اكتب سؤالك هنا… مثال: ما حالة القضية رقم 3؟"
              className="min-h-14 resize-none pe-12 text-[15px]"
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault()
                  send(input)
                }
              }}
            />
            <Button
              type="submit"
              size="icon"
              disabled={busy || !input.trim()}
              className="absolute end-2 bottom-2 size-8 rounded-full"
              aria-label="Send"
            >
              <ArrowUp />
            </Button>
          </div>
        </form>
      </footer>
    </div>
  )
}

function ModelStatus({ health }: { health: Health | null }) {
  const ok = health?.llm.ok && health?.embeddings.ok
  return (
    <div
      className="hidden items-center gap-1.5 text-xs text-muted-foreground sm:flex"
      title={health ? `${health.llm.url} · embeddings ${health.embeddings.model}` : "backend not reachable"}
    >
      <span className={cn("size-2 rounded-full", ok ? "bg-emerald-500" : "bg-red-500")} />
      {health ? health.llm.model : "offline"}
    </div>
  )
}

function Welcome({ examples, onPick }: { examples: Example[]; onPick: (q: string) => void }) {
  return (
    <div className="space-y-6 pt-8 text-center">
      <div className="space-y-2">
        <h2 className="text-xl font-semibold">Ask about the synthetic cases and laws</h2>
        <p className="mx-auto max-w-lg text-sm text-muted-foreground">
          Every question is classified first. The model only sees the tools for that category; dates, fees and
          admissibility are computed in code; every citation is checked against the tool results.
        </p>
      </div>
      <div className="grid gap-2 text-start sm:grid-cols-2">
        {examples.map((ex) => (
          <button
            key={ex.q}
            type="button"
            onClick={() => onPick(ex.q)}
            className="rounded-xl border p-3 transition-colors hover:bg-muted"
          >
            <div className="text-xs text-muted-foreground">{ex.label}</div>
            <div dir="rtl" className="mt-1 text-sm">
              {ex.q}
            </div>
          </button>
        ))}
      </div>
    </div>
  )
}
