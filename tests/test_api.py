"""Phase 10 checks: the HTTP API the UI calls (pipeline stubbed, no model needed)."""

import pytest
from pydantic import ValidationError

import src.api as api
from src.app import Answer
from src.llm import ToolCallLog


@pytest.fixture
def stub_answer(monkeypatch):
    def fake(question, on_event=None):
        return Answer(
            question=question, answer="القضية قيد النظر [CASE-3].", kind="tools", route="case_lookup",
            route_score=0.91, tools_offered=["lookup_case", "get_neighbors"],
            tool_calls=[ToolCallLog("lookup_case", {"case_id": "3"}, 4.0, {"found": True})],
            source_ids=["CASE-3", "RENT-11", "P-5"], citations=["CASE-3"], prompt_tokens=1700,
            route_scores={"legislation": 0.5, "case_lookup": 0.91})
    monkeypatch.setattr(api, "answer", fake)


def test_ask_shape(stub_answer):
    r = api.ask(api.Ask(question="  ما حالة القضية رقم 3؟ "))
    assert r["question"] == "ما حالة القضية رقم 3؟"
    assert r["route"] == "case_lookup" and r["kind"] == "tools"
    assert list(r["route_scores"]) == ["case_lookup", "legislation"]          # best first
    assert r["tool_calls"][0] == {"name": "lookup_case", "arguments": {"case_id": "3"}, "duration_ms": 4.0,
                                  "error": None, "result": {"found": True}}


def test_sources_are_labelled_from_the_graph(stub_answer):
    sources = {s["id"]: s for s in api.ask(api.Ask(question="q"))["sources"]}
    assert sources["CASE-3"] == {"id": "CASE-3", "type": "Case", "label": "CASE-3 دعوى استرداد مبلغ التأمين",
                                 "cited": True}
    assert sources["RENT-11"]["type"] == "Article" and not sources["RENT-11"]["cited"]
    assert sources["P-5"]["label"] == "رنا إبراهيم الشامي"


def test_empty_question_rejected():
    with pytest.raises(ValidationError):
        api.Ask(question="")


def test_examples_cover_each_kind():
    labels = [e["label"] for e in api.examples()]
    assert {"Case status", "Out of scope", "Not built yet"} <= set(labels)


def test_health_reports_models(monkeypatch):
    monkeypatch.setattr(api, "_reachable", lambda url: True)
    h = api.health()
    assert h["llm"]["ok"] and h["llm"]["model"] == "qwen3.5-4b" and h["embeddings"]["ok"]


# --- streaming progress ------------------------------------------------------------------

def test_stream_emits_progress_then_done(monkeypatch):
    def fake(question, on_event):
        on_event({"type": "route_start"})
        on_event({"type": "route_end", "route": "case_lookup", "score": 0.9, "kind": "tools", "tools": []})
        on_event({"type": "tool_start", "name": "lookup_case", "arguments": {"case_id": "3"}})
        on_event({"type": "tool_end", "name": "lookup_case", "duration_ms": 3.0, "error": None, "found": True,
                  "source_ids": ["CASE-3", "P-5"]})
        return Answer(question=question, answer="x [CASE-3]", kind="tools", route="case_lookup", route_score=0.9,
                      source_ids=["CASE-3"], citations=["CASE-3"])
    monkeypatch.setattr(api, "answer", fake)
    events = list(api.ask_events("ما حالة القضية رقم 3؟"))
    assert [e["type"] for e in events] == ["route_start", "route_end", "tool_start", "tool_end", "done"]
    assert all("t_ms" in e for e in events)
    assert [s["type"] for s in events[3]["sources"]] == ["Case", "Party"]       # labelled for the chips
    assert events[-1]["result"]["answer"] == "x [CASE-3]"


def test_stream_reports_errors(monkeypatch):
    def boom(question, on_event):
        on_event({"type": "route_start"})
        raise ConnectionError("LM Studio is down")
    monkeypatch.setattr(api, "answer", boom)
    events = list(api.ask_events("q"))
    assert [e["type"] for e in events] == ["route_start", "error"]
    assert "LM Studio is down" in events[-1]["message"]


def test_stream_endpoint_is_ndjson(stub_answer):
    import asyncio
    import json

    r = api.ask_stream(api.Ask(question="q"))
    assert r.media_type == "application/x-ndjson"

    async def collect():
        return [chunk async for chunk in r.body_iterator]
    lines = "".join(asyncio.run(collect())).splitlines()
    assert json.loads(lines[-1])["type"] == "done"
