import { useState } from "react"
import { AlertTriangle, ChevronDown, Clock, Hash, Route, Wrench } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Card, CardContent, CardFooter } from "@/components/ui/card"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Separator } from "@/components/ui/separator"
import { RichText } from "@/components/rich-text"
import type { AskResponse } from "@/lib/api"
import { cn } from "@/lib/utils"

const KIND_LABEL: Record<AskResponse["kind"], string> = {
  tools: "Tool loop",
  workflow: "Fixed workflow",
  stub: "Coming soon",
  decline: "Declined",
}

export function AnswerCard({ data }: { data: AskResponse }) {
  const [open, setOpen] = useState(false)
  const declined = data.kind === "decline"

  return (
    <Card className={cn("gap-0 py-0", declined && "border-dashed")}>
      <CardContent className="py-4">
        <div dir="rtl" lang="ar" className="text-[15px] leading-7">
          <RichText text={data.answer} sources={data.sources} />
        </div>
      </CardContent>

      <Collapsible open={open} onOpenChange={setOpen}>
        <CardFooter className="flex flex-wrap items-center gap-2 border-t py-2.5">
          <Badge variant={declined ? "outline" : "secondary"}>
            <Route /> {data.route ?? "no route"}
          </Badge>
          <Badge variant="outline">{KIND_LABEL[data.kind]}</Badge>
          <Badge variant="outline">
            <Clock /> {(data.latency_ms / 1000).toFixed(1)} s
          </Badge>
          {data.prompt_tokens > 0 && (
            <Badge variant="outline">
              <Hash /> {data.prompt_tokens.toLocaleString()} prompt tokens
            </Badge>
          )}
          {data.removed_citations.length > 0 && (
            <Badge variant="destructive">
              <AlertTriangle /> {data.removed_citations.length} citation removed
            </Badge>
          )}
          <CollapsibleTrigger className="ms-auto inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs text-muted-foreground hover:bg-muted">
            Details
            <ChevronDown className={cn("size-3.5 transition-transform", open && "rotate-180")} />
          </CollapsibleTrigger>
        </CardFooter>

        <CollapsibleContent>
          <div className="space-y-4 border-t bg-muted/30 px-6 py-4 text-sm">
            <Section title="Route">
              <RouteScores data={data} />
            </Section>

            {data.kind === "tools" && (
              <Section title={`Tools offered (${data.tools_offered.length})`}>
                <div className="flex flex-wrap gap-1.5">
                  {data.tools_offered.map((t) => (
                    <code key={t} className="rounded bg-background px-1.5 py-0.5 text-xs ring-1 ring-border">
                      {t}
                    </code>
                  ))}
                </div>
              </Section>
            )}

            <Section title={`Tools called (${data.tool_calls.length})`}>
              {data.tool_calls.length === 0 ? (
                <p className="text-muted-foreground">
                  {declined || data.kind === "stub" ? "None: fixed reply, no model call." : "None."}
                </p>
              ) : (
                <ol className="space-y-2">
                  {data.tool_calls.map((t, i) => (
                    <ToolCallRow key={i} index={i + 1} call={t} />
                  ))}
                </ol>
              )}
            </Section>

            {data.sources.length > 0 && (
              <Section title={`Sources returned by the tools (${data.sources.length})`}>
                <ul className="grid gap-1 sm:grid-cols-2">
                  {data.sources.map((s) => (
                    <li key={s.id} className="flex items-center gap-2">
                      <code dir="ltr" className={cn("text-xs", s.cited ? "font-semibold" : "text-muted-foreground")}>
                        {s.id}
                      </code>
                      <span className="truncate text-xs text-muted-foreground" dir="auto">
                        {s.type} · {s.label}
                      </span>
                      {s.cited && <Badge className="h-4 px-1.5 text-[10px]">cited</Badge>}
                    </li>
                  ))}
                </ul>
              </Section>
            )}

            {data.removed_citations.length > 0 && (
              <Section title="Removed by citation check">
                <p className="text-destructive">
                  {data.removed_citations.join(", ")}: not in any tool result for this question.
                </p>
              </Section>
            )}

            <Separator />
            <p className="text-xs text-muted-foreground">
              {data.llm_steps} model call{data.llm_steps === 1 ? "" : "s"} · {data.prompt_tokens.toLocaleString()} prompt
              / {data.completion_tokens.toLocaleString()} completion tokens · runs fully on this machine
            </p>
          </div>
        </CollapsibleContent>
      </Collapsible>
    </Card>
  )
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div>
      <h4 className="mb-1.5 text-xs font-medium tracking-wide text-muted-foreground uppercase">{title}</h4>
      {children}
    </div>
  )
}

function RouteScores({ data }: { data: AskResponse }) {
  const entries = Object.entries(data.route_scores).slice(0, 4)
  return (
    <div className="space-y-1">
      {entries.map(([name, score]) => (
        <div key={name} className="flex items-center gap-2">
          <span className={cn("w-28 text-xs", name === data.route ? "font-semibold" : "text-muted-foreground")}>
            {name}
          </span>
          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
            <div
              className={cn("h-full rounded-full", name === data.route ? "bg-primary" : "bg-muted-foreground/30")}
              style={{ width: `${Math.max(0, Math.min(1, score)) * 100}%` }}
            />
          </div>
          <span className="w-10 text-end font-mono text-xs tabular-nums">{score.toFixed(2)}</span>
        </div>
      ))}
      {data.kind === "decline" && (
        <p className="pt-1 text-xs text-muted-foreground">
          Declined by the router (below threshold or out of scope). The model was never called.
        </p>
      )}
    </div>
  )
}

function ToolCallRow({ index, call }: { index: number; call: AskResponse["tool_calls"][number] }) {
  const [open, setOpen] = useState(false)
  return (
    <li className="rounded-md bg-background ring-1 ring-border">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2 px-3 py-2 text-start"
      >
        <span className="text-xs text-muted-foreground tabular-nums">{index}.</span>
        <Wrench className="size-3.5 text-muted-foreground" />
        <code className="text-xs font-semibold">{call.name}</code>
        <code dir="ltr" className="truncate text-xs text-muted-foreground">
          {JSON.stringify(call.arguments)}
        </code>
        {call.error && <Badge variant="destructive">{call.error}</Badge>}
        <span className="ms-auto text-xs text-muted-foreground tabular-nums">{call.duration_ms.toFixed(0)} ms</span>
        <ChevronDown className={cn("size-3.5 text-muted-foreground transition-transform", open && "rotate-180")} />
      </button>
      {open && (
        <pre dir="ltr" className="max-h-72 overflow-auto border-t px-3 py-2 text-[11px] leading-relaxed">
          {JSON.stringify(call.result, null, 2)}
        </pre>
      )}
    </li>
  )
}
