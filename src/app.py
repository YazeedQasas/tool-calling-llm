"""Main entry: question -> answer.

    python -m src.app "ما حالة القضية رقم 3؟"

Pipeline: route (embeddings, no LLM) -> decline / stub / fixed workflow
(admissibility) / tool loop with only the route's tools -> verify citations
-> answer.
"""

from __future__ import annotations

import sys
import time
from dataclasses import asdict, dataclass, field

from src.llm import EventFn, LoopResult, ToolCallLog, _noop, run_tool_loop
from src.router import RouteDecision, route
from src.tools.verify import verify_citations
from src.workflows import admissibility


@dataclass
class Answer:
    question: str
    answer: str
    kind: str                            # tools | workflow | stub | decline
    route: str | None
    route_score: float | None
    tools_offered: list[str] = field(default_factory=list)
    tool_calls: list[ToolCallLog] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)
    llm_steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    route_scores: dict[str, float] = field(default_factory=dict)
    citations: list[str] = field(default_factory=list)          # valid citations in the final answer
    removed_citations: list[str] = field(default_factory=list)  # unsupported, removed by verification

    def to_dict(self) -> dict:
        return asdict(self)


def _from_loop(question: str, decision: RouteDecision, loop: LoopResult, kind: str = "tools") -> Answer:
    return Answer(
        question=question, answer=loop.answer, kind=kind, route=decision.route, route_score=decision.score,
        tools_offered=decision.tools, tool_calls=loop.tool_calls, source_ids=loop.source_ids,
        llm_steps=loop.steps, prompt_tokens=loop.prompt_tokens, completion_tokens=loop.completion_tokens,
        route_scores=decision.scores,
    )


def answer(question: str, on_event: EventFn | None = None) -> Answer:
    """Answer one question. `on_event` receives progress events (see src.api /api/ask/stream)."""
    start = time.perf_counter()
    emit = on_event or _noop
    emit({"type": "route_start"})
    decision = route(question)
    workflow = decision.kind == "tools" and decision.route == "admissibility"
    emit({"type": "route_end", "route": decision.route, "score": decision.score,
          "kind": "workflow" if workflow else decision.kind, "tools": [] if workflow else decision.tools})

    if decision.kind in ("decline", "stub"):  # fixed reply, no LLM call
        result = Answer(question=question, answer=decision.reply, kind=decision.kind, route=decision.route,
                        route_score=decision.score, route_scores=decision.scores)
    elif workflow:                            # admissibility: a fixed workflow, not a free agent
        wf = admissibility.run(question, on_event=emit)
        result = Answer(question=question, answer=wf.answer, kind="workflow", route=decision.route,
                        route_score=decision.score, tools_offered=[], tool_calls=wf.tool_calls,
                        source_ids=wf.source_ids, llm_steps=wf.llm_steps, prompt_tokens=wf.prompt_tokens,
                        completion_tokens=wf.completion_tokens, route_scores=decision.scores)
    else:
        result = _from_loop(question, decision, run_tool_loop(question, tool_names=decision.tools, on_event=emit))

    if result.kind in ("tools", "workflow"):  # every model-written answer is checked
        emit({"type": "verify_start"})
        checked = verify_citations(result.answer, result.source_ids)
        result.answer = checked["answer"]
        result.citations = checked["valid"]
        result.removed_citations = checked["removed"]
        emit({"type": "verify_end", "valid": checked["valid"], "removed": checked["removed"]})

    result.latency_ms = round((time.perf_counter() - start) * 1000, 1)
    return result


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "ما حالة القضية رقم 3؟"
    a = answer(q)
    print(f"Route: {a.route or '-'} ({a.kind}, score {a.route_score})  tools offered: {a.tools_offered}")
    for t in a.tool_calls:
        print(f"  {t.name}({t.arguments}) {t.duration_ms:.0f}ms{' ERROR ' + t.error if t.error else ''}")
    if a.removed_citations:
        print(f"  Removed unsupported citations: {a.removed_citations}")
    print(f"\n{a.answer}\n\nSources: {a.source_ids}  |  {a.latency_ms / 1000:.1f}s, {a.prompt_tokens} prompt tokens")
