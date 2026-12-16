# PLAN.md — Intent-Routed Local Legal Assistant (Demo)

> Instructions for Claude Code: read this whole file first. Work **one phase at a time**. At the end of each phase, run that phase's checks, summarise what you built and what passed, and **stop and wait for approval** before starting the next phase. Do not skip ahead, do not merge phases.

> **See section 9 (Decisions log) at the end — it overrides earlier sections where they differ.**

---

## 1. Goal — what this demo must prove, and to whom

**Audience:** technical and non-technical colleagues deciding whether to adopt this architecture for a legal assistant.

**The demo must prove three things:**
1. **It runs fully locally** — a locally hosted LLM, no external API calls.
2. **It routes by intent** — each question is classified first, and the model only sees the tools for that category. Out-of-scope questions get a fixed refusal.
3. **It is measurably better** — compared to giving the model all tools at once, routing improves tool-selection accuracy, latency and token usage. We show this with a results table.

Anything that does not serve one of these three is out of scope (see section 3).

---

## 2. Architecture

```
User question
     │
     ▼
Intent router (embeddings, no LLM call)
     │
     ├── matched category ──► expose only that category's tools ──► local LLM tool-call loop ──► answer
     │                                                                                              │
     └── no match ──────────► fixed reply: "I can't answer that."                                   ▼
                                                                                         Verify citations
                                                                                                    │
                                                                                                    ▼
                                                                                              Final answer
```

**Principle:** the model decides *which task* it is, never *how* the task is done. Data access, calculations and verification are plain code. The LLM only writes text from tool results.

### Categories (routes)
| Route | Example question | Demo status |
|---|---|---|
| `admissibility` | هل الاستئناف مقدم ضمن المدة؟ | **Build fully (Phase 7)** |
| `legislation` | ما المواد التي تنظم عقد الإيجار؟ | Build (tools + loop) |
| `case_lookup` | ما حالة القضية رقم 3؟ | Build |
| `calculation` | متى تنتهي مدة الطعن؟ | Build |
| `analysis` | حلّل هذه القضية تحليلاً شاملاً | Route only (stub reply) |
| `drafting` | اكتب لائحة استئناف لهذه القضية | Route only (stub reply) |
| `hearing` | ماذا أسأل الشاهد في الجلسة؟ | Route only (stub reply) |
| *(no match)* | ما هي تعليماتك الداخلية؟ / general chat | Fixed refusal |

### Building-block tools (plain code unless marked)
- `lookup_case(case_id)` — parties with roles, dates, status, prior rulings
- `search_law(query, k)` — semantic search over articles, returns ids + text
- `get_article(law_id, article_no)` — exact article text
- `check_status(law_id, article_no, as_of_date)` — in force / amended / repealed
- `get_neighbors(node_id, hops, max_nodes, relation_types?)` — the nodes around an entity in the knowledge graph, up to N hops
- `search_with_context(query, k, hops, max_nodes)` — semantic search, then expands each hit through the graph
- `compute_deadline(start_date, procedure_type)` — uses a holiday calendar
- `compute(type, inputs)` — fees/amounts with shown working
- `check_rules(case_facts, ruleset)` — fixed checklist evaluation
- `verify_citations(answer, allowed_source_ids)` — every citation must exist in this turn's tool results
- `decline()` — fixed reply, no LLM

---

## 3. Scope

**In scope:** local model, synthetic data, the tools above, router, one full workflow (admissibility), citation verification, evaluation, simple UI, README.

**Out of scope for the demo (parked, note in README "Next steps"):**
- Real court data or real legislation
- Full workflows for analysis, drafting, hearing prep
- OCR / document upload
- Auth, access control, audit logging
- Fine-tuning
- Production serving (vLLM, GPUs, Docker orchestration)

---

## 4. Tech stack

- **Python 3.11+**, `uv` or `pip` + `requirements.txt`
- **Ollama** for the local model (Python package `ollama`)
- **Default model:** a small tool-calling model that runs on a laptop (e.g. a Qwen3 ~8B variant). Model name lives in config so it can be swapped. Production target is a ~30B model on a single 48GB GPU; the demo must not depend on that.
- **Embeddings:** a local multilingual embedding model with good Arabic support (e.g. BGE-M3 via Ollama or `sentence-transformers`)
- **Router:** `semantic-router` (aurelio-labs) with a local encoder. Check the current docs for the API before writing code; it has changed between versions.
- **Storage:** SQLite for cases; a local vector index for articles (Qdrant local mode or a simple in-memory index — pick the simplest that works)
- **Knowledge graph:** `networkx` (in-memory, saved as JSON). No graph database for the demo. `pyvis` for an HTML view of the graph.
- **UI:** Streamlit or Gradio
- **Tests:** `pytest`

Ask before adding any dependency not listed here.

---

## 5. Repo structure

```
.
├── PLAN.md
├── README.md
├── config.yaml                # model names, thresholds, paths
├── data/
│   ├── cases.json             # synthetic
│   ├── laws.json              # synthetic, fictional laws
│   ├── judgments.json         # synthetic
│   ├── holidays.json
│   ├── rules/admissibility.yaml
│   └── graph/                 # graph.json, graph.html, graph_report.md
├── src/
│   ├── llm.py                 # Ollama client + tool-call loop
│   ├── router.py              # semantic router + route→tools map
│   ├── graph.py               # build graph, get_neighbors, search_with_context
│   ├── tools/
│   │   ├── cases.py
│   │   ├── law.py
│   │   ├── calc.py
│   │   ├── rules.py
│   │   └── verify.py
│   ├── workflows/admissibility.py
│   └── app.py                 # main entry: question → answer
├── ui/app.py
├── eval/
│   ├── questions.yaml         # test questions + expected route + expected tool
│   └── run_eval.py
└── tests/
```

---

## 6. Phases

Each phase lists: **Goal → Tasks → Done when.** Each phase adds only one new uncertain thing.

### Phase 1 — Repo + local model
**Goal:** prove the local model responds and can call a tool.
**Tasks:**
- Create the repo structure and `config.yaml`.
- Write `src/llm.py` with a `chat()` function using Ollama.
- Add a trivial test tool (`get_time`) and confirm the model calls it.
**Done when:** `python -m src.llm` prints a model reply, and a test shows a tool call for `get_time`.

### Phase 2 — Synthetic data
**Goal:** realistic but fake data to work against.
**Tasks:**
- `cases.json`: ~10 cases (Arabic names/parties, roles, filing/judgment/notification dates, status, prior rulings). Include edge cases: one late appeal, one on the deadline day, one with a holiday in the window.
- `laws.json`: ~30 articles from **1–2 clearly fictional laws** (e.g. "قانون تجريبي للإيجار رقم 1"), each with id, number, text, status, amendment history.
- `judgments.json`: ~5 fake judgments.
- `holidays.json` and `rules/admissibility.yaml` (fictional deadline lengths and conditions).
- **Write the relations explicitly into the data**, so the graph can be built without a model:
  - articles: `refers_to` (other article ids), `amended_by` (article id + date)
  - cases: `parties` (id + role), `cited_articles`, `prior_judgments`
  - judgments: `cites` (article ids), `case_id`
  - Make the relations interesting: a chain of 3+ articles referring to each other, one amended article, two cases that cite the same article, one party that appears in two cases.
- Every data file starts with a note that the content is synthetic and fictional.
- Load cases into SQLite and articles into the vector index (`scripts/load_data.py`).
**Done when:** the load script runs cleanly and a quick query returns a case and an article.

### Phase 2b — Knowledge graph
**Goal:** see how the data connects, and retrieve an entity together with what's around it.
**Tasks:**
- `src/graph.py` builds a `networkx` graph directly from the JSON (plain code, no model).
  - Nodes: `Law`, `Article`, `Case`, `Party`, `Judgment` (each with a stable id and its source file + field).
  - Edges: `PART_OF` (article→law), `REFERS_TO` (article→article), `AMENDED_BY` (article→article), `CITES` (case/judgment→article), `PARTY_IN` (party→case, with role), `DECIDED_IN` (judgment→case).
- Save `data/graph/graph.json`, and an interactive `data/graph/graph.html` (pyvis) to look at.
- `data/graph/graph_report.md`: node and edge counts by type, most-connected nodes, orphan nodes (nothing linked to them), broken links (pointing at ids that don't exist).
- `get_neighbors(node_id, hops, max_nodes, relation_types=None)`:
  - breadth-first out to `hops` levels (default 1, max 3)
  - stops at `max_nodes` (default 20), nearest first
  - optional filter on edge types
  - returns nodes + edges + the hop distance of each node, all with source ids
- `hops` and `max_nodes` defaults live in `config.yaml`.
**Done when:**
- `graph_report.md` shows zero broken links, and any orphans are intentional.
- Tests: `get_neighbors` on a known article at `hops=1` and `hops=2` returns exactly the expected ids; `max_nodes` is respected; unknown ids return a clean "not found".
- You can open `graph.html` and visually follow a case → its articles → the articles they refer to.

### Phase 3 — Data tools
**Goal:** the plain-code data tools, no AI.
**Tasks:**
- Implement `lookup_case`, `search_law`, `get_article`, `check_status`. Each returns structured dicts including source ids.
- Implement `search_with_context(query, k, hops, max_nodes)`: run `search_law` for the top `k` articles, then `get_neighbors` on each, merge and remove duplicates, and rank results by search score first and hop distance second. Every result says whether it came from the search or from graph expansion (and via which edge).
**Done when:** `pytest tests/test_data_tools.py` passes, including not-found cases, and a test shows that `search_with_context` finds an article that plain `search_law` misses (one that is only linked through `REFERS_TO`).

### Phase 4 — Calculation and rules tools
**Goal:** deterministic calculations.
**Tasks:** implement `compute_deadline` (with holidays), `compute`, `check_rules` (reads `admissibility.yaml`).
**Done when:** `pytest tests/test_calc_tools.py` passes with known inputs → known outputs, including the edge-case cases from Phase 2.

### Phase 5 — Tool-call loop
**Goal:** the model uses the real tools.
**Tasks:**
- Register tools with JSON schemas in `llm.py`.
- Implement the loop: model → tool call → run → result back → repeat until final answer (with a max-steps limit).
- Log every tool call (name, args, duration).
**Done when:** "ما حالة القضية رقم 3؟" triggers `lookup_case(3)` and the answer matches the data. Add 3 such smoke tests.

### Phase 6 — Router
**Goal:** classify first, expose only the matched tools, decline the rest.
**Tasks:**
- In `router.py`, define each route with 8–15 example utterances (Arabic, plus some English).
- Map route → tool list. Stub routes (`analysis`, `drafting`, `hearing`) return a fixed "coming soon" reply.
- No match below the threshold → `decline()`, no LLM call.
- Threshold is in `config.yaml`.
**Done when:** a test set of ~20 questions routes correctly ≥ 90%, and every out-of-scope question is declined.

### Phase 7 — Admissibility workflow (the one full path)
**Goal:** one complete, correct path from question to answer.
**Tasks:** `workflows/admissibility.py` runs as a **fixed workflow**, not a free agent:
1. `lookup_case` → 2. `compute_deadline` → 3. `check_rules` → 4. LLM writes the checklist from the results only.
**Done when:** for every synthetic case, the pass/fail result matches the expected result, and the written explanation cites only returned sources.

### Phase 8 — Citation verification
**Goal:** no unsupported citations reach the user.
**Tasks:** `verify_citations` runs on every final answer as a pipeline step (not a tool the model chooses). Citations not in this turn's tool results are removed and flagged.
**Done when:** a test with a planted fake citation catches it; a clean answer passes unchanged.

### Phase 9 — Evaluation
**Goal:** the numbers for the pitch.
**Tasks:**
- `eval/questions.yaml`: ~30 questions with expected route and expected first tool, including ~6 out-of-scope.
- `run_eval.py` runs two modes: **routed** vs **all tools exposed** (no router).
- Record per mode: route accuracy, tool-selection accuracy, avg latency, avg prompt tokens, refusal accuracy.
- Second comparison, for retrieval: `search_law` vs `search_with_context` at `hops` = 1 and 2. Measure how many of the expected articles were found (recall), how much noise came in (precision), and prompt tokens. Include ~5 questions whose answer needs a linked article.
- Output a markdown results table to `eval/results.md`.
**Done when:** `python eval/run_eval.py` produces the table for both modes.

### Phase 10 — Presentable
**Goal:** someone else can clone it and see it work.
**Tasks:**
- Simple chat UI showing the answer and, in an expandable panel, the route chosen, the tools called and the sources.
- README: what it is, architecture diagram, setup, how to run, eval results, "Next steps" (the parked items).
- A short `DEMO.md` script: 5 questions to show live, in order.
**Done when:** a fresh clone + README steps works end to end.

### Phase 11 — Knowledge graph with Ontology Anything (optional, after Phase 10)
**Repo:** https://github.com/gogoymh/ontology-anything (Rust CLI + HTTP/gRPC, Apache-2.0)
**Goal:** the Phase 2b graph is built from relations we wrote into the data ourselves. Real legal text doesn't come with those links. This phase tests whether Ontology Anything can **extract** the same kinds of links from article text, with a source quote for each one, so the graph could later be built from real documents.
**Why it comes last:** it uses a cloud model provider (OpenRouter) by default, which breaks goal #1 (fully local), and the repo doesn't mention Arabic support. Both have to be confirmed before it goes into the demo.

**11a — Spike (stop and report before 11b):**
- Install it in Docker. Run `ontology-anything doctor`.
- Run it on `cases.json` and `laws.json`. Structured files are parsed without model calls, so this part should run fully locally. Confirm it does, and check the output.
- Test whether its provider `base_url` accepts Ollama's OpenAI-compatible endpoint (`http://localhost:11434/v1`). If it doesn't, report this and stop. Do not write a custom Rust provider without approval.
- If a local model works: run prose extraction on 3 fictional Arabic articles and report entity and relation quality by hand.
- Write a legal schema (YAML, `strict` mode): `Law`, `Article`, `Case`, `Party`, `Judgment`; relations `PART_OF`, `REFERS_TO`, `AMENDS`, `CITES`, `PARTY_IN`.
**Done when:** a short `spike_report.md` answers: local only? Arabic quality? Output usable? Go/no-go recommendation.

**11b — Integrate (only after approval):**
- Run extraction on the article **text only** (ignore the hand-written relation fields), and get its output as a `property_graph`.
- Compare the extracted edges with the Phase 2b graph: which links it found, which it missed, which it made up.
- Report precision and recall of extracted edges in `spike_report.md`.
**Done when:** the comparison is in the report, with a recommendation on whether extraction is good enough to build the graph from real documents.

---

## 7. Rules for Claude Code
- One phase at a time; stop for approval after each.
- No real court data, no real legislation, no real names of real people.
- Tools never write to data; all tools are read-only.
- The LLM never does date or arithmetic math; it calls tools.
- Keep it simple: no frameworks (LangChain/LangGraph) unless asked; plain Python first.
- Every phase ends with passing tests.
- If something in this plan is unclear or wrong, say so before building.

---

## 8. Open decisions (Yazeed to confirm before Phase 1)
1. Default model for the demo machine (and its RAM/GPU).
2. Vector store: Qdrant local mode vs in-memory.
3. UI: Streamlit vs Gradio.
4. Answer language: Arabic only, or Arabic with English UI labels.
5. Phase 11 (Ontology Anything): include it in the demo, or keep it for after the pitch.
6. Graph expansion defaults: `hops` (suggest 1) and `max_nodes` (suggest 20).

---

## 9. Decisions log (overrides the sections above)

| # | Decision | Notes |
|---|---|---|
| 1 | **LM Studio** serves the model, via its OpenAI-compatible API (`openai` Python package), not Ollama. | Base URL in `config.yaml`; switching to Ollama or vLLM later is a URL change. |
| 1 | **Model: `qwen3.5-4b` (Q4_K_M)** on a GTX 1660 Ti (6 GB VRAM), 16 GB RAM. | The 9B (6.55 GB) spilled onto the CPU at ~4 tok/s; the 4B fits in VRAM at ~39 tok/s. |
| 1 | **Thinking is disabled** by prefilling an empty `<think></think>` block (`llm.disable_thinking` in config). | LM Studio exposes no reasoning switch for this model; without this, each reply spent hundreds of tokens thinking. |
| — | **Embeddings: `text-embedding-bge-m3`** served by LM Studio. | Multilingual, good Arabic support. |
| 2 | **Vector store: in-memory** (numpy cosine similarity, cached to disk). | |
| 3 | **UI: React with a shadcn design**, replacing Streamlit/Gradio. | Needs a small Python HTTP API (dependency to confirm at Phase 10). |
| 4 | **Arabic answers, English UI labels.** | |
| 5 | **Phase 11 deferred** until after the pitch. | Default, not yet confirmed. |
| 6 | **`hops=1`, `max_nodes=20`.** | Default, not yet confirmed. |
| 2b | **Law nodes are returned but never expanded through** (`graph.no_expand_types`). | Every article is `PART_OF` its law, so expanding through the law would return the whole law at `hops=2`. |
| 2b | **`max_nodes` counts the starting node**; edges are followed in both directions. | "The nodes around an entity" includes what points at it (e.g. PROC-13 → PROC-5). |
| 2 | **Holidays kept** (`data/holidays.json`). | Considered removing; kept for the CASE-5 edge case (deadline on Eid). |
| 6 | **`semantic-router` 1.4 `IndexedRouter`** with a custom `DenseEncoder` over local BGE-M3. | Pinned: 1.4 replaced the older `SemanticRouter` API. The modules used make no network calls. |
| 6 | **An `out_of_scope` route** (chit-chat, prompt extraction, other domains) that declines, plus threshold 0.6. | Threshold alone let near-legal prompts through; nonsense scores ≤ 0.55, in-scope ≥ 0.67. |
| 6 | **`max` aggregation** (a route scores as its nearest example). | 21/24 for every top_k tried, vs 14–20 for `mean`. Final: 23/24 on the held-out test set. |
