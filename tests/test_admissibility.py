"""Phase 7 checks: the admissibility workflow.

Mechanics run with a fake model; the per-case check runs every synthetic case
through the real local model (skipped when it is not running).
"""

import re

import pytest
import yaml

import src.llm as llm
from src.config import ROOT
from src.llm import ChatResult
from src.workflows.admissibility import NEED_CASE_REPLY, extract_case_id, run
from tests.test_llm import needs_llm

EXPECTED = yaml.safe_load(open(ROOT / "tests/fixtures/expected_admissibility.yaml", encoding="utf-8"))
CITATION = re.compile(r"\[([A-Z]+-\d+)\]")


@pytest.fixture
def fake_writer(monkeypatch):
    sent = []

    def fake_chat(messages, tools=None, **kw):
        sent.append({"messages": messages, "tools": tools})
        return ChatResult(content="✅ قائمة التحقق [PROC-5]", prompt_tokens=500, completion_tokens=50)

    monkeypatch.setattr(llm, "chat", fake_chat)
    return sent


@pytest.mark.parametrize("question,expected", [
    ("هل الاستئناف في القضية رقم 5 مقدم ضمن المدة؟", "CASE-5"),
    ("هل استئناف القضية 12 مقبول؟", "CASE-12"),
    ("هل الطعن في القضية ٢ مقبول شكلاً؟", "CASE-2"),
    ("هل فات ميعاد الطعن في القضية الثانية؟", "CASE-2"),
    ("هل الاعتراض في الدعوى رقم 8 في وقته؟", "CASE-8"),
    ("Is the appeal in case 4 admissible?", "CASE-4"),
    ("هل الاستئناف مقدم ضمن المدة؟", None),
])
def test_extract_case_id(question, expected):
    assert extract_case_id(question) == expected


def test_steps_run_in_fixed_order_and_writer_gets_no_tools(fake_writer):
    r = run("هل استئناف القضية 5 مقبول؟")
    assert [t.name for t in r.tool_calls] == ["lookup_case", "compute_deadline", "check_rules"]
    assert r.verdict == "admissible" and r.llm_steps == 1
    assert len(fake_writer) == 1 and fake_writer[0]["tools"] is None
    # the writer sees the computed results, including the deadline working
    assert "2026-05-31" in fake_writer[0]["messages"][1]["content"]


def test_verdict_line_is_rendered_by_code(fake_writer):
    r = run("هل استئناف القضية 2 مقبول؟")
    first_line = r.answer.splitlines()[0]
    assert "مردود شكلاً" in first_line and "[CASE-2]" in first_line
    assert "2026-03-31" in r.answer.splitlines()[1]


def test_no_case_number_asks_for_one_without_llm(fake_writer):
    r = run("هل الاستئناف مقدم ضمن المدة؟")
    assert r.answer == NEED_CASE_REPLY and r.tool_calls == [] and fake_writer == []


def test_unknown_case_without_llm(fake_writer):
    r = run("هل استئناف القضية 99 مقبول؟")
    assert r.verdict is None and "99" in r.answer and fake_writer == []


def test_no_judgment_skips_deadline(fake_writer):
    r = run("هل يمكن استئناف القضية 3؟")
    assert [t.name for t in r.tool_calls] == ["lookup_case", "check_rules"]
    assert r.verdict == "not_applicable"


# --- every synthetic case, real model -------------------------------------------------------

@needs_llm
@pytest.mark.parametrize("cid", list(EXPECTED))
def test_every_case_with_real_model(cid):
    r = run(f"هل الطعن المقدم في القضية رقم {cid.split('-')[1]} مقبول شكلاً؟")
    exp = EXPECTED[cid]

    # pass/fail matches the expected result
    assert r.verdict == exp["result"] and r.failed == exp["failed"]

    # the explanation cites only sources the tools returned
    cited = set(CITATION.findall(r.answer))
    assert cited, r.answer
    assert cited <= set(r.source_ids), cited - set(r.source_ids)

    # each failed condition's source is mentioned in the explanation
    from src.tools.rules import check_rules
    failed_sources = {c["source"] for c in check_rules(cid)["conditions"] if c["passed"] is False}
    assert failed_sources <= cited, (failed_sources, r.answer)


def test_workflow_reports_progress_events(fake_writer):
    events = []
    run("هل استئناف القضية 2 مقبول شكلاً؟", on_event=events.append)
    names = [e.get("name", e["type"]) for e in events if e["type"] != "tool_end"]
    assert names == ["lookup_case", "compute_deadline", "check_rules", "llm_start", "llm_end"]
