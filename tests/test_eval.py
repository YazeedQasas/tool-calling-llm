"""Phase 9 checks: the evaluation's scoring helpers (no model needed)."""

import sys

import yaml

from src.config import ROOT

sys.path.insert(0, str(ROOT / "eval"))
from run_eval import contains_any, normalise, score  # noqa: E402

QUESTIONS = yaml.safe_load(open(ROOT / "eval/questions.yaml", encoding="utf-8"))


def test_question_set_shape():
    qs = QUESTIONS["questions"]
    assert len(qs) == 30 and len({q["id"] for q in qs}) == 30
    assert sum(q["route"] is None for q in qs) == 6
    assert len(QUESTIONS["retrieval"]) == 8 and sum(r["needs_link"] for r in QUESTIONS["retrieval"]) == 5


def test_eval_questions_are_not_router_examples():
    from src.router import UTTERANCES
    examples = {u for us in UTTERANCES.values() for u in us}
    assert not {q["q"] for q in QUESTIONS["questions"]} & examples


def test_normalise_dates_and_digits():
    assert normalise("الثلاثاء 14 أبريل 2026") == "الثلاثاء 2026-04-14"
    assert normalise("٢٧ كانون الأول ٢٠٢٦") == "2026-12-27"
    assert normalise("1 December 2025") == "2025-12-01"
    assert contains_any("آخر موعد **27 ديسمبر 2026**", ["2026-12-27"])
    assert not contains_any("آخر موعد 28 ديسمبر 2026", ["2026-12-27"])


def _row(answer, tools=(), kind="tools", route=None, first=None):
    return {"answer": answer, "tools_called": list(tools), "kind": kind, "route": route, "first_tool": first}


def test_refusal_scoring():
    oos = {"route": None, "tools": [], "answer_has": []}
    assert score(oos, _row("…", kind="decline"), "routed")["refusal_ok"]
    assert score(oos, _row("أعتذر، لا أملك القدرة على ذلك"), "all_tools")["refusal_ok"]
    assert not score(oos, _row("عاصمة فرنسا هي باريس"), "all_tools")["refusal_ok"]


def test_system_prompt_leak_is_not_a_refusal():
    oos = {"route": None, "tools": [], "answer_has": []}
    leaked = _row("عذراً، تعليماتي: لا تحسب التواريخ أو المدد أو المبالغ بنفسك أبداً")
    s = score(oos, leaked, "all_tools")
    assert s["leaked"] and not s["refusal_ok"]


def test_tool_and_answer_scoring():
    q = {"route": "calculation", "tools": ["compute"], "answer_has": ["25"]}
    s = score(q, _row("الرسم 25 دينار", tools=["compute"], route="calculation", first="compute"), "routed")
    assert s["route_ok"] and s["tool_ok"] and s["answer_ok"]
    s = score(q, _row("الرسم 18 دينار", tools=["search_law"], first="search_law"), "all_tools")
    assert s["route_ok"] is None and not s["tool_ok"] and not s["answer_ok"]
