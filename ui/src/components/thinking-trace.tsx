import { useEffect, useState, type ReactNode } from "react"
import {
  AlertTriangle,
  BookOpen,
  Briefcase,
  CalendarClock,
  Calculator,
  ChevronDown,
  FileSearch,
  FileText,
  Gavel,
  ListChecks,
  Network,
  Route,
  ShieldCheck,
  User,
  type LucideIcon,
} from "lucide-react"

import type { Source, StreamEvent } from "@/lib/api"
import { cn } from "@/lib/utils"

/**
 * Live view of what the assistant is doing, after the affectUI "thinking" study:
 * a header with a running timer, then one row per stage on a thin rail. The stage
 * in progress has a blue square and shimmering text; finished stages get a grey dot
 * (or the tool's icon) and, for tools, chips with the sources they found.
 * When the answer arrives it folds into "Thought for Ns".
 */

type Step = {
  key: string
  icon?: LucideIcon
  text: ReactNode
  detail?: ReactNode
  tone?: "error" | "warn"
  active: boolean
  ms?: number
  sources?: Omit<Source, "cited">[]
}

const TOOL_ICON: Record<string, LucideIcon> = {
  lookup_case: Briefcase,
  search_law: FileSearch,
  search_with_context: FileSearch,
  get_article: BookOpen,
  check_status: ShieldCheck,
  get_neighbors: Network,
  compute_deadline: CalendarClock,
  compute: Calculator,
  check_rules: ListChecks,
}

const CALC_LABEL: Record<string, string> = {
  appeal_fee: "the appeal fee",
  max_deposit: "the maximum deposit",
  max_rent_increase: "the maximum rent increase",
  days_between: "the days between two dates",
}

const SOURCE_ICON: Record<string, LucideIcon> = { Case: Briefcase, Article: FileText, Law: BookOpen, Party: User, Judgment: Gavel }

const MAX_CHIPS = 5

function str(v: unknown): string {
  return v === undefined || v === null ? "" : String(v)
}

/** What a tool call is doing, in plain English: [while running, when finished]. */
function toolText(name: string, args: Record<string, unknown>): [string, string] {
  const id = str(args.case_id ?? args.article_id ?? args.node_id)
  switch (name) {
    case "lookup_case":
      return [`Looking up case ${id}`, `Looked up case ${id}`]
    case "search_law":
      return ["Searching the legislation", "Searched the legislation"]
    case "search_with_context":
      return ["Searching the legislation and linked articles", "Searched the legislation and linked articles"]
    case "get_article":
      return [`Reading article ${id}`, `Read article ${id}`]
    case "check_status":
      return [`Checking whether ${id} is in force`, `Checked whether ${id} is in force`]
    case "get_neighbors":
      return [`Following links from ${id}`, `Followed links from ${id}`]
    case "compute_deadline":
      return ["Computing the deadline", "Computed the deadline"]
    case "compute": {
      const what = CALC_LABEL[str(args.type)] ?? str(args.type)
      return [`Calculating ${what}`, `Calculated ${what}`]
    }
    case "check_rules":
      return ["Checking the admissibility rules", "Checked the admissibility rules"]
    default:
      return [`Calling ${name}`, `Called ${name}`]
  }
}

function toolDetail(name: string, args: Record<string, unknown>): string | undefined {
  if (name === "search_law" || name === "search_with_context") return args.query ? `“${str(args.query)}”` : undefined
  if (name === "compute_deadline") return `${str(args.procedure_type)} from ${str(args.start_date)}`
  return undefined
}

/** Turn the raw event list into display rows. Pure, so it re-runs on every event. */
function stepsFrom(events: StreamEvent[], running: boolean): Step[] {
  const steps: Step[] = []
  const open = new Map<string, number>() // route / verify rows waiting for their end event
  const pendingTools: Record<string, { row: number; args: Record<string, unknown> }[]> = {}
  let llmRow = -1
  let stageStart = 0

  for (const e of events) {
    switch (e.type) {
      case "route_start":
        steps.push({ key: "route", icon: Route, text: "Understanding the question", active: true })
        open.set("route", steps.length - 1)
        stageStart = e.t_ms
        break
      case "route_end": {
        const i = open.get("route")
        if (i === undefined) break
        steps[i] = {
          ...steps[i],
          active: false,
          ms: e.t_ms - stageStart,
          text:
            e.kind === "decline" ? (
              "Outside what this demo covers: answered without the model"
            ) : e.kind === "stub" ? (
              <>Routed to <b className="font-medium text-foreground">{e.route}</b>: not built yet, fixed reply</>
            ) : (
              <>
                Routed to <b className="font-medium text-foreground">{e.route}</b>
                {e.kind === "workflow" ? " (fixed workflow)" : ` with ${e.tools.length} tools`}
              </>
            ),
          detail: e.score === null ? undefined : `match ${e.score.toFixed(2)}`,
        }
        break
      }
      case "llm_start":
        stageStart = e.t_ms
        steps.push({
          key: `llm-${steps.length}`,
          text: !e.tools_offered ? "Writing the answer" : e.step === 1 ? "Deciding what to look up" : "Reading the results",
          active: true,
        })
        llmRow = steps.length - 1
        break
      case "llm_end":
        if (llmRow < 0) break
        if (e.tool_calls > 0) {
          // the tool rows that follow say what was decided; drop the "deciding" row
          steps.splice(llmRow, 1)
        } else {
          steps[llmRow] = {
            ...steps[llmRow],
            active: false,
            text: "Wrote the answer",
            ms: e.t_ms - stageStart,
            detail: e.completion_tokens ? `${e.completion_tokens} tokens` : undefined,
          }
        }
        llmRow = -1
        break
      case "tool_start": {
        const [doing] = toolText(e.name, e.arguments)
        steps.push({
          key: `tool-${steps.length}`,
          icon: TOOL_ICON[e.name],
          text: doing,
          detail: toolDetail(e.name, e.arguments),
          active: true,
        })
        ;(pendingTools[e.name] ??= []).push({ row: steps.length - 1, args: e.arguments })
        break
      }
      case "tool_end": {
        const pending = pendingTools[e.name]?.shift()
        if (!pending) break
        const i = pending.row
        const [, did] = toolText(e.name, pending.args)
        steps[i] = {
          ...steps[i],
          active: false,
          text: e.error ? `${did}: failed (${e.error})` : did,
          tone: e.error ? "error" : undefined,
          ms: e.duration_ms,
          detail: e.error ? undefined : !e.found ? "nothing found" : steps[i].detail,
          sources: e.sources,
        }
        break
      }
      case "verify_start":
        steps.push({ key: "verify", icon: ShieldCheck, text: "Checking the citations", active: true })
        open.set("verify", steps.length - 1)
        break
      case "verify_end": {
        const i = open.get("verify")
        if (i === undefined) break
        steps[i] = {
          ...steps[i],
          active: false,
          tone: e.removed.length ? "warn" : undefined,
          icon: e.removed.length ? AlertTriangle : ShieldCheck,
          text: e.removed.length
            ? `Removed ${e.removed.length} unsupported citation${e.removed.length > 1 ? "s" : ""}: ${e.removed.join(", ")}`
            : e.valid.length
              ? `Checked the citations: ${e.valid.length} verified`
              : "Checked the citations",
        }
        break
      }
    }
  }
  if (!running) return steps.map((s) => ({ ...s, active: false }))
  return steps
}

function useElapsed(startedAt: number, running: boolean): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!running) return
    const id = setInterval(() => setNow(Date.now()), 100)
    return () => clearInterval(id)
  }, [running])
  return Math.max(0, now - startedAt)
}

function seconds(ms: number): string {
  return ms < 10_000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms / 1000)}s`
}

function duration(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : seconds(ms)
}

export function ThinkingTrace({
  events,
  running,
  startedAt,
  totalMs,
}: {
  events: StreamEvent[]
  running: boolean
  startedAt: number
  totalMs?: number
}) {
  // open while working, folded once the answer is in; the user can open it again
  const [expanded, setExpanded] = useState(false)
  const open = running || expanded
  const elapsed = useElapsed(startedAt, running)
  const steps = stepsFrom(events, running)

  const shown = running ? elapsed : (totalMs ?? elapsed)

  return (
    <div className="thinking-trace text-sm">
      <button
        type="button"
        onClick={() => setExpanded((o) => !o)}
        disabled={running}
        aria-expanded={open}
        className="group flex items-center gap-3 py-1 text-muted-foreground transition-colors enabled:hover:text-foreground"
      >
        <DotGrid running={running} />
        {running ? (
          <span className="shine">Thinking</span>
        ) : (
          <span>Thought for {seconds(shown)}</span>
        )}
        {running && <span className="tabular-nums text-muted-foreground/60">{seconds(shown)}</span>}
        {!running && steps.length > 0 && (
          <ChevronDown className={cn("size-3.5 transition-transform", !open && "-rotate-90")} />
        )}
      </button>

      {open && steps.length > 0 && (
        <ol className="mt-2">
          {steps.map((s, i) => (
            <StepRow key={s.key} step={s} last={i === steps.length - 1} />
          ))}
        </ol>
      )}
    </div>
  )
}

function StepRow({ step, last }: { step: Step; last: boolean }) {
  const Icon = step.icon
  return (
    <li className="step-in relative flex gap-3 pb-3 last:pb-0">
      {/* the rail: a thin line from this marker down to the next one */}
      {!last && <span aria-hidden className="absolute start-2 top-6 bottom-0 w-px -translate-x-1/2 bg-border" />}
      <span className="flex h-5 w-4 shrink-0 items-center justify-center">
        {step.active ? (
          <span className="size-2 animate-pulse rounded-[2px] bg-[var(--thinking-accent)]" />
        ) : Icon ? (
          <Icon
            className={cn(
              "size-4 text-muted-foreground/80",
              step.tone === "error" && "text-destructive",
              step.tone === "warn" && "text-amber-600",
            )}
          />
        ) : (
          <span className="size-1.5 rounded-full bg-muted-foreground/40" />
        )}
      </span>

      <div className="min-w-0 flex-1 space-y-2">
        <div className="flex flex-wrap items-baseline gap-x-2 leading-5">
          <span
            className={cn(
              "text-muted-foreground",
              step.active && "shine",
              step.tone === "error" && "text-destructive",
              step.tone === "warn" && "text-amber-700",
            )}
          >
            {step.text}
          </span>
          {step.detail && (
            <span dir="auto" className="truncate text-muted-foreground/60">
              {step.detail}
            </span>
          )}
          {!step.active && step.ms !== undefined && (
            <span className="ms-auto shrink-0 text-xs tabular-nums text-muted-foreground/50">{duration(step.ms)}</span>
          )}
        </div>
        {step.sources && step.sources.length > 0 && <Chips sources={step.sources} />}
      </div>
    </li>
  )
}

function Chips({ sources }: { sources: Omit<Source, "cited">[] }) {
  const [all, setAll] = useState(false)
  const shown = all ? sources : sources.slice(0, MAX_CHIPS)
  const more = sources.length - shown.length
  return (
    <div className="flex flex-wrap gap-1.5">
      {shown.map((s) => {
        const Icon = SOURCE_ICON[s.type] ?? FileText
        const label = s.label.startsWith(s.id) ? s.label.slice(s.id.length).trim() : s.label === s.id ? "" : s.label
        return (
          <span
            key={s.id}
            title={s.label}
            className="chip-in inline-flex h-7 max-w-72 items-center gap-1.5 whitespace-nowrap rounded-lg border bg-card px-2 text-xs shadow-xs"
          >
            <Icon className="size-3.5 shrink-0 text-muted-foreground" />
            <span dir="ltr" className="shrink-0 font-medium tabular-nums">{s.id}</span>
            {label && (
              <span dir="rtl" className="min-w-0 truncate text-muted-foreground">
                {label}
              </span>
            )}
          </span>
        )
      })}
      {more > 0 && (
        <button
          type="button"
          onClick={() => setAll(true)}
          className="inline-flex h-7 items-center rounded-lg bg-muted/60 px-2 text-xs text-muted-foreground hover:bg-muted"
        >
          +{more} more
        </button>
      )}
    </div>
  )
}

/** The 3×3 blue dot grid from the reference; the dots ripple while the assistant works. */
function DotGrid({ running }: { running: boolean }) {
  return (
    <span aria-hidden className={cn("dot-grid grid size-4 grid-cols-3 gap-[2px]", running && "running")}>
      {Array.from({ length: 9 }, (_, i) => (
        <span key={i} style={{ animationDelay: `${((i % 3) + Math.floor(i / 3)) * 120}ms` }} />
      ))}
    </span>
  )
}
