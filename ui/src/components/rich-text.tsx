import { Fragment, type ReactNode } from "react"

import type { Source } from "@/lib/api"

/**
 * Minimal renderer for the model's answers: paragraphs, "-"/"*" bullets,
 * **bold** and [ID] citations (shown as small chips with the source name on hover).
 * No HTML from the model is ever injected.
 */
export function RichText({ text, sources }: { text: string; sources: Source[] }) {
  const byId = new Map(sources.map((s) => [s.id, s]))
  const blocks: ReactNode[] = []
  let bullets: string[] = []

  const flush = () => {
    if (bullets.length) {
      blocks.push(
        <ul key={`ul-${blocks.length}`} className="my-2 list-disc space-y-1 ps-5">
          {bullets.map((b, i) => (
            <li key={i}>{inline(b, byId)}</li>
          ))}
        </ul>,
      )
      bullets = []
    }
  }

  for (const raw of text.split("\n")) {
    const line = raw.trimEnd()
    const bullet = line.match(/^\s*[-*•]\s+(.*)$/)
    if (bullet) {
      bullets.push(bullet[1])
      continue
    }
    flush()
    if (line.trim()) {
      blocks.push(
        <p key={`p-${blocks.length}`} className="my-1.5">
          {inline(line, byId)}
        </p>,
      )
    }
  }
  flush()
  return <>{blocks}</>
}

function inline(text: string, byId: Map<string, Source>): ReactNode[] {
  // split on **bold** and [ID, ID] citations, keep the delimiters
  const parts = text.split(/(\*\*[^*]+\*\*|\[[A-Z]{1,5}-\d+(?:\s*[,،]\s*[A-Z]{1,5}-\d+)*\])/g)
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={i}>{part.slice(2, -2)}</strong>
    }
    const cite = part.match(/^\[(.*)\]$/)
    if (cite && /[A-Z]{1,5}-\d+/.test(cite[1])) {
      const ids = cite[1].split(/\s*[,،]\s*/)
      return (
        <Fragment key={i}>
          {ids.map((id) => (
            <span
              key={id}
              title={byId.get(id)?.label ?? id}
              className="mx-0.5 inline-flex items-center rounded-md border bg-muted px-1.5 py-px align-middle font-mono text-[11px] text-muted-foreground"
              dir="ltr"
            >
              {id}
            </span>
          ))}
        </Fragment>
      )
    }
    return <Fragment key={i}>{part}</Fragment>
  })
}
