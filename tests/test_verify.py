"""Phase 8 checks: citation verification."""

import pytest

import src.app as app
import src.llm as llm
from src.tools.verify import REMOVED_MARKER, extract_citations, verify_citations

SOURCES = ["CASE-3", "RENT-11", "P-5", "P-6"]


def test_clean_answer_passes_unchanged():
    text = "القضية رقم 3 قيد النظر [CASE-3]، وتتعلق بمبلغ التأمين [RENT-11]. الأطراف: [P-5, P-6]."
    r = verify_citations(text, SOURCES)
    assert r["answer"] == text and not r["flagged"] and r["removed"] == []
    assert r["valid"] == ["CASE-3", "RENT-11", "P-5", "P-6"]


def test_planted_fake_citation_is_caught():
    text = "القضية قيد النظر [CASE-3]، ويحكمها نص المادة [RENT-99]."
    r = verify_citations(text, SOURCES)
    assert r["flagged"] and r["removed"] == ["RENT-99"]
    assert "RENT-99]" not in r["answer"].split("\n\n")[0]
    assert "[CASE-3]" in r["answer"]
    assert "⚠️" in r["answer"] and "RENT-99" in r["answer"].split("\n\n")[-1]


def test_real_id_from_another_turn_is_still_removed():
    """PROC-5 exists in the data, but this turn's tools never returned it."""
    r = verify_citations("الميعاد ثلاثون يوماً [PROC-5].", SOURCES)
    assert r["removed"] == ["PROC-5"]


def test_mixed_bracket_keeps_valid_ids():
    r = verify_citations("انظر [CASE-3, PROC-5، RENT-11].", SOURCES)
    assert r["removed"] == ["PROC-5"]
    assert r["answer"].startswith("انظر [CASE-3, RENT-11].")


def test_bare_unsupported_id_is_replaced():
    r = verify_citations("المادة RENT-11 والمادة PROC-7 تنطبقان.", SOURCES)
    assert r["removed"] == ["PROC-7"]
    assert "RENT-11" in r["answer"] and REMOVED_MARKER in r["answer"]


def test_extract_citations():
    assert extract_citations("[CASE-3] و[PROC-5, PROC-6] ثم RENT-9 ثم [CASE-3]") == [
        "CASE-3", "PROC-5", "PROC-6", "RENT-9"]


def test_no_citations_at_all():
    r = verify_citations("لا توجد معلومات.", SOURCES)
    assert r["answer"] == "لا توجد معلومات." and r["citations"] == [] and not r["flagged"]


# --- runs on every answer in the pipeline -------------------------------------------------------

@pytest.fixture
def routed_to(monkeypatch):
    """Route every question to case_lookup and script the model's answer."""
    from src.router import RouteDecision

    def install(model_answer, sources):
        monkeypatch.setattr(app, "route", lambda q: RouteDecision(
            route="case_lookup", kind="tools", score=0.9, best_match="case_lookup", tools=["lookup_case"]))
        monkeypatch.setattr(app, "run_tool_loop", lambda q, tool_names=None, **kw: llm.LoopResult(
            answer=model_answer, source_ids=sources))
    return install


def test_pipeline_removes_fake_citation(routed_to):
    routed_to("القضية قيد النظر [CASE-3] حسب المادة [PROC-99].", ["CASE-3"])
    a = app.answer("ما حالة القضية رقم 3؟")
    assert a.removed_citations == ["PROC-99"] and a.citations == ["CASE-3"]
    assert "[PROC-99]" not in a.answer


def test_pipeline_leaves_clean_answer_alone(routed_to):
    routed_to("القضية قيد النظر [CASE-3].", ["CASE-3"])
    a = app.answer("ما حالة القضية رقم 3؟")
    assert a.answer == "القضية قيد النظر [CASE-3]." and a.removed_citations == []
