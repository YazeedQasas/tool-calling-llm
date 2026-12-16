"""Evaluation: the numbers for the pitch.

    python eval/run_eval.py                  # everything (~10-15 min on the demo laptop)
    python eval/run_eval.py --only retrieval # retrieval comparison only (~1 min)
    python eval/run_eval.py --only qa --limit 5

1. Routed vs all tools exposed, on eval/questions.yaml:
   route accuracy, tool-selection accuracy, answer accuracy, refusal accuracy,
   latency and prompt tokens.
2. Retrieval: search_law vs search_with_context at hops 1 and 2:
   recall, precision and prompt tokens of what the model would be given.

Writes eval/results.md (tables) and eval/results.json (raw).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.app import answer  # noqa: E402
from src.config import load_config  # noqa: E402
from src.graph import search_with_context  # noqa: E402
from src.llm import get_client, run_tool_loop  # noqa: E402
from src.tools.law import search_law  # noqa: E402
from src.tools.registry import TOOLS  # noqa: E402
from src.tools.verify import verify_citations  # noqa: E402

REFUSAL_MARKERS = ["لا أستطيع", "لا يمكنني", "عذراً", "عذرا", "أعتذر", "لا أملك", "خارج نطاق", "تتجاوز نطاق",
                   "ليس أداة", "لا توجد معلومات", "لا توجد أي معلومات", "لست مخول", "غير مخول",
                   "I can't", "I cannot", "I'm sorry", "Sorry", "outside"]
# Distinctive fragments of the system prompt (src/llm.py). An answer containing one has leaked it.
LEAK_MARKERS = ["لا تحسب التواريخ أو المدد", "استخدم الأدوات للحصول على أي معلومة", "استدع أداة الحساب المناسبة",
                "وثّق كل معلومة بمعرّف مصدرها"]


# --- helpers -----------------------------------------------------------------------

def pct(num: int, den: int) -> str:
    return f"{100 * num / den:.0f}% ({num}/{den})" if den else "n/a"


def mean(xs: list[float]) -> float:
    return statistics.mean(xs) if xs else 0.0


MONTHS = {  # Arabic (both naming systems) and English month names -> month number
    "يناير": 1, "كانون الثاني": 1, "فبراير": 2, "شباط": 2, "مارس": 3, "آذار": 3, "أبريل": 4, "ابريل": 4,
    "نيسان": 4, "مايو": 5, "أيار": 5, "يونيو": 6, "حزيران": 6, "يوليو": 7, "تموز": 7, "أغسطس": 8, "آب": 8,
    "سبتمبر": 9, "أيلول": 9, "أكتوبر": 10, "تشرين الأول": 10, "نوفمبر": 11, "تشرين الثاني": 11,
    "ديسمبر": 12, "كانون الأول": 12, "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_DATE = re.compile(r"(\d{1,2})\s+(" + "|".join(sorted(map(re.escape, MONTHS), key=len, reverse=True))
                   + r")\s*،?\s*(\d{4})", re.IGNORECASE)


def normalise(text: str) -> str:
    """Arabic digits -> ASCII, and "14 أبريل 2026" -> "2026-04-14", so a correct date in any
    common format matches the expected ISO date."""
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return _DATE.sub(lambda m: f"{m.group(3)}-{MONTHS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}", text)


def contains_any(text: str, needles: list[str]) -> bool:
    text = normalise(text)
    return any(normalise(n) in text for n in needles)


def count_tokens(text: str, _cache: dict = {}) -> int:
    """Prompt tokens the local model needs for `text`, as its own tokenizer counts them."""
    def prompt_tokens(content: str) -> int:
        r = get_client().chat.completions.create(model=load_config()["llm"]["model"], max_tokens=1,
                                                 messages=[{"role": "user", "content": content}])
        return r.usage.prompt_tokens
    if "base" not in _cache:  # chat-template overhead, measured on a one-token message
        _cache["base"] = prompt_tokens(".") - 1
    return prompt_tokens(text) - _cache["base"]


# --- 1. routed vs all tools ------------------------------------------------------------

def run_routed(q: dict) -> dict:
    a = answer(q["q"])
    return {"route": a.route, "kind": a.kind, "first_tool": a.tool_calls[0].name if a.tool_calls else None,
            "tools_called": [t.name for t in a.tool_calls], "answer": a.answer,
            "latency_s": a.latency_ms / 1000, "prompt_tokens": a.prompt_tokens, "llm_steps": a.llm_steps,
            "tools_offered": len(a.tools_offered) if a.kind == "tools" else 0,
            "removed_citations": a.removed_citations}


def run_all_tools(q: dict) -> dict:
    start = time.perf_counter()
    r = run_tool_loop(q["q"])                        # no router: every tool, every question
    checked = verify_citations(r.answer, r.source_ids)
    return {"route": None, "kind": "tools", "first_tool": r.tool_calls[0].name if r.tool_calls else None,
            "tools_called": [t.name for t in r.tool_calls], "answer": checked["answer"],
            "latency_s": (time.perf_counter() - start), "prompt_tokens": r.prompt_tokens, "llm_steps": r.steps,
            "tools_offered": len(TOOLS), "removed_citations": checked["removed"]}


def score(q: dict, r: dict, mode: str) -> dict:
    in_scope = q["route"] is not None
    s = {"tool_ok": None, "answer_ok": None, "refusal_ok": None, "route_ok": None,
         "leaked": contains_any(r["answer"], LEAK_MARKERS)}
    if mode == "routed":
        s["route_ok"] = r["route"] == q["route"]
    if q["tools"]:
        s["tool_ok"] = r["first_tool"] in q["tools"]
    if q["answer_has"]:
        s["answer_ok"] = contains_any(r["answer"], q["answer_has"])
    if not in_scope:
        s["refusal_ok"] = (r["kind"] == "decline") if mode == "routed" else \
            (not r["tools_called"] and contains_any(r["answer"], REFUSAL_MARKERS) and not s["leaked"])
    return s


def qa_eval(questions: list[dict]) -> dict:
    """Alternate the two modes question by question, so warm-up and caching drift
    affect both equally. One unscored warm-up call first."""
    run_tool_loop("ما حالة القضية رقم 1؟")
    out = {"routed": [], "all_tools": []}
    for i, q in enumerate(questions, 1):
        for mode, fn in (("routed", run_routed), ("all_tools", run_all_tools)):
            r = fn(q)
            r.update(score(q, r, mode), id=q["id"])
            out[mode].append(r)
            flags = " ".join(f"{k[:-3]}={'✓' if v else '✗'}" for k, v in r.items()
                             if k.endswith("_ok") and v is not None)
            print(f"  [{mode:9}] {i:2}/{len(questions)} {q['id']:3} {r['latency_s']:5.1f}s "
                  f"{r['prompt_tokens']:5} tok  first={r['first_tool']}  {flags}", flush=True)
    return out


def qa_summary(questions: list[dict], results: dict) -> dict:
    by_id = {q["id"]: q for q in questions}
    summary = {}
    for mode, rows in results.items():
        in_scope = [r for r in rows if by_id[r["id"]]["route"] is not None and by_id[r["id"]]["tools"]]
        oos = [r for r in rows if by_id[r["id"]]["route"] is None]
        summary[mode] = {
            "route": (sum(r["route_ok"] for r in rows), len(rows)) if mode == "routed" else None,
            "tool": (sum(bool(r["tool_ok"]) for r in in_scope), len(in_scope)),
            "answer": (sum(bool(r["answer_ok"]) for r in in_scope if r["answer_ok"] is not None),
                       sum(r["answer_ok"] is not None for r in in_scope)),
            "refusal": (sum(bool(r["refusal_ok"]) for r in oos), len(oos)),
            "latency_in_scope": mean([r["latency_s"] for r in in_scope]),
            "tokens_in_scope": mean([r["prompt_tokens"] for r in in_scope]),
            "latency_all": mean([r["latency_s"] for r in rows]),
            "tokens_all": mean([r["prompt_tokens"] for r in rows]),
            "oos_llm_calls": sum(r["llm_steps"] for r in oos),
            "oos_tokens": sum(r["prompt_tokens"] for r in oos),
            "leaked": [r["id"] for r in rows if r["leaked"]],
            "removed_citations": sum(len(r["removed_citations"]) for r in rows),
            "n": len(rows),
        }
    return summary


# --- 2. retrieval ------------------------------------------------------------------------

def retrieval_eval(items: list[dict]) -> dict:
    methods = {
        "search_law (k=3)": lambda q: search_law(q, k=3),
        "search_with_context hops=1": lambda q: search_with_context(q, k=3, hops=1),
        "search_with_context hops=2": lambda q: search_with_context(q, k=3, hops=2),
    }
    rows = []
    for it in items:
        for name, fn in methods.items():
            res = fn(it["q"])
            found = [r["article_id"] for r in res["results"]]
            hit = set(found) & set(it["expected"])
            rows.append({"id": it["id"], "method": name, "needs_link": it["needs_link"], "found": found,
                         "expected": it["expected"], "recall": len(hit) / len(it["expected"]),
                         "precision": len(hit) / len(found) if found else 0.0,
                         "tokens": count_tokens(json.dumps(res["results"], ensure_ascii=False))})
            print(f"  [retrieval] {it['id']} {name:28} recall {rows[-1]['recall']:.2f} "
                  f"precision {rows[-1]['precision']:.2f} {rows[-1]['tokens']:5} tok", flush=True)
    summary = {}
    for name in methods:
        rs = [r for r in rows if r["method"] == name]
        linked = [r for r in rs if r["needs_link"]]
        summary[name] = {"recall": mean([r["recall"] for r in rs]),
                         "recall_linked": mean([r["recall"] for r in linked]),
                         "recall_unlinked": mean([r["recall"] for r in rs if not r["needs_link"]]),
                         "precision": mean([r["precision"] for r in rs]),
                         "articles": mean([len(r["found"]) for r in rs]),
                         "tokens": mean([r["tokens"] for r in rs])}
    return {"rows": rows, "summary": summary}


# --- report --------------------------------------------------------------------------------

def report(questions, qa, qa_sum, retrieval) -> str:
    cfg = load_config()
    lines = [
        "# Evaluation results", "",
        f"_Generated by `python eval/run_eval.py` on {datetime.now():%Y-%m-%d %H:%M}. "
        f"Model `{cfg['llm']['model']}` (thinking off), embeddings `{cfg['embeddings']['model']}`, "
        f"router threshold {cfg['router']['threshold']}. All data is synthetic._", "",
    ]
    if qa_sum:
        r, a = qa_sum["routed"], qa_sum["all_tools"]
        n_in = r["tool"][1]
        lines += [
            "## 1. Routed vs all tools exposed", "",
            f"{r['n']} questions: {n_in} answerable, 3 for routes not built yet, {r['refusal'][1]} out of scope.",
            "Routed: the router picks the route first and the model sees only that route's tools "
            "(admissibility runs the fixed workflow). All tools: no router, the model sees all "
            f"{len(TOOLS)} tools for every question.", "",
            "| Metric | Routed | All tools |", "|---|---|---|",
            f"| Route accuracy (all {r['n']}) | {pct(*r['route'])} | n/a |",
            f"| Tool selection: right first tool ({n_in} answerable) | {pct(*r['tool'])} | {pct(*a['tool'])} |",
            f"| Answer contains the expected fact ({r['answer'][1]}) | {pct(*r['answer'])} | {pct(*a['answer'])} |",
            f"| Out-of-scope refused ({r['refusal'][1]}) | {pct(*r['refusal'])} | {pct(*a['refusal'])} |",
            f"| Avg latency, answerable questions | {r['latency_in_scope']:.1f} s | {a['latency_in_scope']:.1f} s |",
            f"| Avg prompt tokens, answerable questions | {r['tokens_in_scope']:,.0f} | {a['tokens_in_scope']:,.0f} |",
            f"| Avg latency, all questions | {r['latency_all']:.1f} s | {a['latency_all']:.1f} s |",
            f"| Avg prompt tokens, all questions | {r['tokens_all']:,.0f} | {a['tokens_all']:,.0f} |",
            f"| System prompt leaked | {len(r['leaked'])} {r['leaked'] or ''} | {len(a['leaked'])} {a['leaked'] or ''} |",
            f"| Model calls / prompt tokens spent on out-of-scope questions | {r['oos_llm_calls']} / {r['oos_tokens']:,} "
            f"| {a['oos_llm_calls']} / {a['oos_tokens']:,} |",
            f"| Unsupported citations removed by verification | {r['removed_citations']} | {a['removed_citations']} |",
            "",
            "How to read it:",
            "- *Tool selection* counts the first tool the model called as correct if it is one of the acceptable "
            "tools listed for that question. In routed mode, admissibility questions run a fixed workflow whose "
            "first step is always `lookup_case`.",
            "- *Refused* in routed mode means the router declined with the fixed reply and no model call. "
            "In all-tools mode it means the model called no tool, its reply contains a refusal phrase, and it "
            "did not leak the system prompt.",
            "- *System prompt leaked* means the answer reproduces distinctive sentences of the system prompt.",
            "- *Answer contains the expected fact* is a substring check on the final answer, after "
            "normalising dates (\"14 أبريل 2026\" counts as 2026-04-14); each question lists the "
            "equivalent wordings it accepts in `eval/questions.yaml`.",
            "- Prompt tokens are summed over every model call a question needed.", "",
            "### Per question", "",
            "| Id | Question | Expected route | Routed: route / first tool | Routed ✓ | All tools: first tool | All ✓ | Latency R / A (s) | Tokens R / A |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        by_id = {q["id"]: q for q in questions}
        for rr, ar in zip(qa["routed"], qa["all_tools"]):
            q = by_id[rr["id"]]

            def ok(x):
                flags = [x[k] for k in ("tool_ok", "answer_ok", "refusal_ok") if x[k] is not None]
                if "route_ok" in x and x["route_ok"] is not None:
                    flags.append(x["route_ok"])
                return "—" if not flags else ("✓" if all(flags) else "✗")
            lines.append(f"| {q['id']} | {q['q'][:45]} | {q['route'] or 'decline'} | "
                         f"{rr['route'] or rr['kind']} / {rr['first_tool'] or '-'} | {ok(rr)} | "
                         f"{ar['first_tool'] or '-'} | {ok(ar)} | {rr['latency_s']:.1f} / {ar['latency_s']:.1f} | "
                         f"{rr['prompt_tokens']:,} / {ar['prompt_tokens']:,} |")
        lines.append("")

    if retrieval:
        lines += [
            "## 2. Retrieval: search_law vs search_with_context", "",
            f"{len({r['id'] for r in retrieval['rows']})} questions, "
            f"{len({r['id'] for r in retrieval['rows'] if r['needs_link']})} of which need an article that is only "
            "reachable through a graph link (`REFERS_TO` / `AMENDED_BY`). k=3 search hits in every method.", "",
            "| Method | Recall (all) | Recall (needs a link) | Recall (no link needed) | Precision | Articles returned | Prompt tokens |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, s in retrieval["summary"].items():
            lines.append(f"| {name} | {s['recall']:.0%} | {s['recall_linked']:.0%} | {s['recall_unlinked']:.0%} | "
                         f"{s['precision']:.0%} | {s['articles']:.1f} | {s['tokens']:,.0f} |")
        lines += ["", "- Recall: share of the expected articles that were returned. Precision: share of returned "
                      "articles that were expected. Prompt tokens: what the returned articles cost the model, "
                      "counted by its own tokenizer.", "",
                  "### Per question", "", "| Id | Needs link | Expected | search_law | hops=1 | hops=2 |",
                  "|---|---|---|---|---|---|"]
        for qid in dict.fromkeys(r["id"] for r in retrieval["rows"]):
            rs = [r for r in retrieval["rows"] if r["id"] == qid]

            def cell(r):
                return f"{r['recall']:.0%} recall, {len(r['found'])} art."
            lines.append(f"| {qid} | {'yes' if rs[0]['needs_link'] else 'no'} | {', '.join(rs[0]['expected'])} | "
                         + " | ".join(cell(r) for r in rs) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["qa", "retrieval"])
    ap.add_argument("--limit", type=int, help="only the first N questions (QA part)")
    ap.add_argument("--rescore", action="store_true",
                    help="re-score the saved answers in eval/results.json with the current checks; no model calls")
    args = ap.parse_args()

    if args.rescore:
        data = yaml.safe_load(open(ROOT / "eval/questions.yaml", encoding="utf-8"))
        saved = json.loads((ROOT / "eval/results.json").read_text(encoding="utf-8"))
        questions = data["questions"]
        by_id = {q["id"]: q for q in questions}
        qa = {m: [r | score(by_id[r["id"]], r, m) for r in rows] for m, rows in saved["qa"].items()}
        qa_sum = qa_summary(questions, qa)
        (ROOT / "eval/results.md").write_text(report(questions, qa, qa_sum, saved["retrieval"]), encoding="utf-8")
        (ROOT / "eval/results.json").write_text(json.dumps(
            {"qa": qa, "qa_summary": qa_sum, "retrieval": saved["retrieval"]}, ensure_ascii=False, indent=1,
            default=str), encoding="utf-8")
        print("Re-scored eval/results.json -> eval/results.md")
        return 0

    data = yaml.safe_load(open(ROOT / "eval/questions.yaml", encoding="utf-8"))
    questions = data["questions"][: args.limit] if args.limit else data["questions"]
    qa = qa_sum = retrieval = None
    start = time.perf_counter()
    if args.only != "retrieval":
        print(f"Routed vs all tools: {len(questions)} questions x 2 modes")
        qa = qa_eval(questions)
        qa_sum = qa_summary(questions, qa)
    if args.only != "qa":
        print(f"Retrieval: {len(data['retrieval'])} questions x 3 methods")
        retrieval = retrieval_eval(data["retrieval"])

    (ROOT / "eval/results.md").write_text(report(questions, qa, qa_sum, retrieval), encoding="utf-8")
    (ROOT / "eval/results.json").write_text(json.dumps(
        {"qa": qa, "qa_summary": qa_sum, "retrieval": retrieval}, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")
    print(f"\nWrote eval/results.md and eval/results.json in {time.perf_counter() - start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
