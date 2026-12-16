"""Phase 5 checks: the tool-call loop.

The mechanics are tested with a scripted fake model (no server needed). The
smoke tests at the bottom use the real local model and are skipped without it.
"""

import json

import pytest

import src.llm as llm
from src.llm import ChatResult, ToolCall, execute_tool, run_tool_loop
from src.tools.registry import TOOLS, schemas
from tests.test_llm import needs_llm


class FakeModel:
    """Returns scripted replies in order and records what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, messages, tools=None, **kw):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        return self.replies.pop(0)


def call(name, **args):
    return ChatResult(content="", tool_calls=[ToolCall(id=f"c-{name}", name=name, arguments=args)],
                      prompt_tokens=100, completion_tokens=10)


def answer(text):
    return ChatResult(content=text, prompt_tokens=200, completion_tokens=20)


@pytest.fixture
def fake(monkeypatch):
    def install(*replies):
        model = FakeModel(replies)
        monkeypatch.setattr(llm, "chat", model)
        return model
    return install


# --- registry --------------------------------------------------------------------------

def test_every_tool_has_a_valid_schema():
    for s in schemas():
        f = s["function"]
        assert f["name"] in TOOLS and f["description"]
        assert f["parameters"]["type"] == "object"
        assert set(f["parameters"]["required"]) <= set(f["parameters"]["properties"])


def test_schemas_subset():
    assert [s["function"]["name"] for s in schemas(["compute", "lookup_case"])] == ["lookup_case", "compute"]


# --- loop mechanics (fake model) -----------------------------------------------------------

def test_loop_runs_tool_and_returns_answer(fake):
    model = fake(call("lookup_case", case_id="3"), answer("القضية قيد النظر [CASE-3]"))
    r = run_tool_loop("ما حالة القضية رقم 3؟")
    assert r.answer == "القضية قيد النظر [CASE-3]" and r.stopped == "answered" and r.steps == 2
    assert [(t.name, t.arguments) for t in r.tool_calls] == [("lookup_case", {"case_id": "3"})]
    assert r.tool_calls[0].result["case"]["status"] == "pending" and r.tool_calls[0].duration_ms >= 0
    assert r.source_ids == ["CASE-3", "RENT-11", "P-5", "P-6"]
    assert (r.prompt_tokens, r.completion_tokens) == (300, 30)

    # the tool result went back to the model, linked to its call id
    sent = model.calls[1]["messages"]
    assert sent[-2]["role"] == "assistant" and sent[-2]["tool_calls"][0]["id"] == "c-lookup_case"
    assert sent[-1]["role"] == "tool" and sent[-1]["tool_call_id"] == "c-lookup_case"
    assert json.loads(sent[-1]["content"])["case"]["id"] == "CASE-3"


def test_loop_sends_only_the_given_tools(fake):
    model = fake(answer("ok"))
    run_tool_loop("q", tool_names=["lookup_case"])
    assert [t["function"]["name"] for t in model.calls[0]["tools"]] == ["lookup_case"]


def test_loop_stops_at_max_steps(fake):
    model = fake(*[call("lookup_case", case_id="1")] * 3, answer("final"))
    r = run_tool_loop("q", max_steps=3)
    assert r.stopped == "max_steps" and r.answer == "final" and len(r.tool_calls) == 3
    assert model.calls[-1]["tools"] is None  # last request offers no tools


def test_loop_feeds_errors_back_instead_of_crashing(fake):
    model = fake(call("delete_everything"), answer("sorry"))
    r = run_tool_loop("q")
    assert r.tool_calls[0].error == "unknown_tool"
    assert json.loads(model.calls[1]["messages"][-1]["content"])["error"] == "unknown_tool"


def test_system_prompt_sets_rules(fake):
    model = fake(answer("ok"))
    run_tool_loop("q")
    system = model.calls[0]["messages"][0]
    assert system["role"] == "system" and "[CASE-3]" in system["content"] and "تاريخ اليوم" in system["content"]


# --- execute_tool --------------------------------------------------------------------------

def test_tool_not_allowed_on_this_route():
    assert execute_tool("compute", {"type": "appeal_fee", "inputs": {}}, allowed=["lookup_case"]).error == "unknown_tool"


def test_tool_bad_json_arguments():
    assert execute_tool("lookup_case", {"_raw": "{case_id: 3"}, None).error == "bad_arguments"


def test_tool_wrong_argument_names():
    r = execute_tool("lookup_case", {"case_number": 3}, None)
    assert r.error == "bad_arguments" and "case_number" in r.result["message"]


def test_tool_exception_is_caught(monkeypatch):
    import src.tools.registry as reg

    def boom(**kw):
        raise ValueError("kaboom")

    monkeypatch.setitem(reg.TOOLS, "lookup_case", reg.TOOLS["lookup_case"].__class__(
        "lookup_case", boom, "d", {"type": "object", "properties": {}, "required": []}))
    r = execute_tool("lookup_case", {}, None)
    assert r.error == "ValueError" and r.result["error"] == "tool_failed"


def test_tool_calls_are_logged(caplog):
    with caplog.at_level("INFO", logger="legal.tools"):
        execute_tool("lookup_case", {"case_id": "3"}, None)
    assert "tool lookup_case" in caplog.text and "ms" in caplog.text


# --- smoke tests with the real model --------------------------------------------------------

@needs_llm
def test_smoke_case_status():
    r = run_tool_loop("ما حالة القضية رقم 3؟")
    calls = [(t.name, t.arguments) for t in r.tool_calls]
    assert calls and calls[0][0] == "lookup_case"
    assert TOOLS["lookup_case"].fn(**calls[0][1])["case"]["id"] == "CASE-3"
    assert "قيد النظر" in r.answer


@needs_llm
def test_smoke_article_text():
    r = run_tool_loop("ما نص المادة 7 من قانون أصول المحاكمات المدنية التجريبي؟")
    assert ("get_article", {"law_id": "LAW-PROC", "article_no": 7}) in [(t.name, t.arguments) for t in r.tool_calls]
    assert "عطلة" in r.answer


@needs_llm
def test_smoke_deadline():
    r = run_tool_loop("تم تبليغ حكم في 2026-04-26، ما هو آخر موعد لتقديم الاستئناف؟")
    assert any(t.name == "compute_deadline" and t.arguments.get("start_date") == "2026-04-26" for t in r.tool_calls)
    assert "2026-05-31" in r.answer or "31" in r.answer


def test_loop_reports_progress_events(fake):
    fake(call("lookup_case", case_id="3"), answer("القضية رقم 3 [CASE-3]"))
    events = []
    run_tool_loop("ما حالة القضية رقم 3؟", tool_names=["lookup_case"], on_event=events.append)
    assert [e["type"] for e in events] == ["llm_start", "llm_end", "tool_start", "tool_end", "llm_start", "llm_end"]
    assert events[1]["tool_calls"] == 1 and events[5]["tool_calls"] == 0     # the last call wrote the answer
    assert events[2]["arguments"] == {"case_id": "3"}
    assert events[3]["found"] and "CASE-3" in events[3]["source_ids"] and "result" not in events[3]
