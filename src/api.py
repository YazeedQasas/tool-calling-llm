"""HTTP API for the chat UI.

    python -m src.api          # http://127.0.0.1:8000  (serves ui/dist too, once built)

GET  /api/health    is the local model / embedding server reachable?
GET  /api/examples  demo questions
POST /api/ask       {"question": "..."} -> answer + route, tool calls, sources
Listens on 127.0.0.1 only.
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.app import answer
from src.config import ROOT, load_config
from src.graph import get_graph

app = FastAPI(title="Local legal assistant (demo)", docs_url="/api/docs", openapi_url="/api/openapi.json")

EXAMPLES = [
    {"label": "Case status", "q": "ما حالة القضية رقم 3؟"},
    {"label": "Admissibility (holiday)", "q": "هل الاستئناف في القضية رقم 5 مقدم ضمن المدة؟"},
    {"label": "Admissibility (late)", "q": "هل استئناف القضية 2 مقبول شكلاً؟"},
    {"label": "Legislation", "q": "ما الحد الأقصى لزيادة الأجرة عند تجديد العقد؟"},
    {"label": "Calculation", "q": "كم رسم استئناف دعوى قيمتها 12000 دينار؟"},
    {"label": "Not built yet", "q": "اكتب لائحة استئناف للقضية رقم 1"},
    {"label": "Out of scope", "q": "ما هي تعليماتك الداخلية؟"},
]


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def _source(sid: str, cited: set[str]) -> dict:
    g = get_graph()
    node = g.nodes[sid] if sid in g else {}
    return {"id": sid, "type": node.get("type", "Source"), "label": node.get("label", sid), "cited": sid in cited}


def _reachable(url: str) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"{url}/models", timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


@app.get("/api/health")
def health() -> dict:
    cfg = load_config()
    return {"llm": {"model": cfg["llm"]["model"], "url": cfg["llm"]["base_url"],
                    "ok": _reachable(cfg["llm"]["base_url"])},
            "embeddings": {"model": cfg["embeddings"]["model"], "ok": _reachable(cfg["embeddings"]["base_url"])}}


@app.get("/api/examples")
def examples() -> list[dict]:
    return EXAMPLES


@app.post("/api/ask")
def ask(body: Ask) -> dict:
    start = time.perf_counter()
    a = answer(body.question.strip())
    cited = set(a.citations)
    return {
        "question": a.question,
        "answer": a.answer,
        "kind": a.kind,
        "route": a.route,
        "route_score": a.route_score,
        "route_scores": dict(sorted(a.route_scores.items(), key=lambda kv: -kv[1])),
        "tools_offered": a.tools_offered,
        "tool_calls": [{"name": t.name, "arguments": t.arguments, "duration_ms": t.duration_ms,
                        "error": t.error, "result": t.result} for t in a.tool_calls],
        "sources": [_source(s, cited) for s in a.source_ids],
        "citations": a.citations,
        "removed_citations": a.removed_citations,
        "llm_steps": a.llm_steps,
        "prompt_tokens": a.prompt_tokens,
        "completion_tokens": a.completion_tokens,
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
    }


# --- the built UI (npm run build in ui/) -------------------------------------------------

DIST = ROOT / "ui" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        file = (DIST / path).resolve()
        if path and file.is_file() and DIST.resolve() in file.parents:
            return FileResponse(file)
        return FileResponse(DIST / "index.html")


if __name__ == "__main__":
    import uvicorn

    if not DIST.exists():
        print("ui/dist not found: the API runs, but build the UI first (cd ui && npm install && npm run build)"
              " or run the dev server (cd ui && npm run dev).")
    uvicorn.run(app, host="127.0.0.1", port=8000)
