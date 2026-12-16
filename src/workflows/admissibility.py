"""Admissibility workflow: a fixed sequence, not a free agent.

    1. lookup_case  ->  2. compute_deadline  ->  3. check_rules  ->  4. LLM writes the checklist

Steps 1-3 are plain code, so the verdict never comes from the model. The model
only turns the results into readable Arabic, with no tools offered; the
verdict line itself is rendered by code.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from src import llm
from src.llm import EventFn, ToolCallLog, _noop, execute_tool, tool_end_event

ORDINALS = {
    "الأولى": 1, "الاولى": 1, "الأول": 1, "الثانية": 2, "الثاني": 2, "الثالثة": 3, "الثالث": 3,
    "الرابعة": 4, "الرابع": 4, "الخامسة": 5, "الخامس": 5, "السادسة": 6, "السادس": 6,
    "السابعة": 7, "السابع": 7, "الثامنة": 8, "الثامن": 8, "التاسعة": 9, "التاسع": 9,
    "العاشرة": 10, "العاشر": 10,
}

NEED_CASE_REPLY = "يرجى تحديد رقم القضية للتحقق من قبول الطعن شكلاً، مثل: هل الاستئناف في القضية رقم 2 مقبول شكلاً؟"

WRITER_PROMPT = """أنت مساعد قانوني تجريبي. ستصلك نتائج فحص قبول طعن محسوبة مسبقاً بواسطة النظام.
اكتب قائمة تحقق موجزة باللغة العربية اعتماداً على هذه النتائج فقط:
- سطر لكل شرط بالترتيب الوارد: ✅ إذا كان passed=true، ❌ إذا كان passed=false، ➖ إذا كان passed=null.
  بعد العلامة اكتب وصف الشرط ثم سبباً مختصراً من حقل detail، ثم معرّف المصدر بين قوسين معقوفين مثل [PROC-5].
- إذا وُجد ميعاد، اشرح باختصار كيف حُسب آخر موعد (من حقل deadline_steps) مع المصادر.
- لا تحسب أي تاريخ بنفسك، ولا تضف شروطاً أو معلومات غير موجودة، ولا تغيّر النتيجة.
- لا تكتب سطر النتيجة النهائية؛ النظام يضيفه."""

VERDICT_ICON = {"admissible": "✅", "inadmissible": "❌", "not_applicable": "➖"}


@dataclass
class WorkflowResult:
    case_id: str | None
    verdict: str | None                   # admissible | inadmissible | not_applicable | None
    verdict_ar: str | None
    failed: list[str]
    answer: str
    tool_calls: list[ToolCallLog] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)
    llm_steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


def extract_case_id(question: str) -> str | None:
    """Find the case number in the question, in plain code: digits, Arabic digits or ordinals."""
    q = question.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    m = re.search(r"(?i)(?:case[\s\-_#]*|القضي[ةه]\s*(?:رقم\s*)?|الدعوى\s*(?:رقم\s*)?|رقم\s*)(\d+)", q)
    if m:
        return f"CASE-{int(m.group(1))}"
    for word, n in ORDINALS.items():
        if re.search(rf"(?:القضي[ةه]|الدعوى)\s+{word}(?!\w)", q):
            return f"CASE-{n}"
    return None


def _facts_for_writer(case: dict, rules: dict, deadline: dict | None) -> dict:
    return {
        "case": {"id": case["id"], "title": case["title"], "claim_amount": case["claim_amount"],
                 "notification_date": case["notification_date"],
                 "appeal": case["appeal"] and {k: case["appeal"].get(k) for k in
                                               ("procedure_type", "filed_date", "appellant_name")}},
        "conditions": [{k: c[k] for k in ("description_ar", "passed", "detail", "source")} for c in rules["conditions"]],
        "deadline": deadline and {"deadline": deadline["deadline"], "raw_deadline": deadline["raw_deadline"],
                                  "extended": deadline["extended"], "source_ids": deadline["source_ids"]},
        "deadline_steps": deadline["steps"] if deadline else [],
    }


def run(question: str, on_event: EventFn | None = None) -> WorkflowResult:
    start = time.perf_counter()
    emit = on_event or _noop
    calls: list[ToolCallLog] = []
    sources: list[str] = []

    def step(name: str, **args) -> dict:
        emit({"type": "tool_start", "name": name, "arguments": args})
        entry = execute_tool(name, args, allowed=None)
        emit(tool_end_event(entry))
        calls.append(entry)
        for s in entry.result.get("source_ids", []):
            if s not in sources:
                sources.append(s)
        return entry.result

    def done(**kw) -> WorkflowResult:
        return WorkflowResult(tool_calls=calls, source_ids=sources,
                              latency_ms=round((time.perf_counter() - start) * 1000, 1), **kw)

    case_id = extract_case_id(question)
    if case_id is None:
        return done(case_id=None, verdict=None, verdict_ar=None, failed=[], answer=NEED_CASE_REPLY)

    # 1. lookup_case
    looked_up = step("lookup_case", case_id=case_id)
    if not looked_up["found"]:
        return done(case_id=case_id, verdict=None, verdict_ar=None, failed=[],
                    answer=f"لا توجد قضية بالرقم {case_id.split('-')[1]} في السجلات.")
    case = looked_up["case"]

    # 2. compute_deadline (only when there is a judgment and a filed appeal)
    deadline = None
    if case["notification_date"] and case["appeal"]:
        deadline = step("compute_deadline", start_date=case["notification_date"],
                        procedure_type=case["appeal"]["procedure_type"])
        deadline = deadline if deadline["found"] else None

    # 3. check_rules
    rules = step("check_rules", case_id=case_id)

    # 4. the model writes the checklist from the results only, no tools
    facts = _facts_for_writer(case, rules, deadline)
    emit({"type": "llm_start", "step": 1, "tools_offered": False})
    r = llm.chat([{"role": "system", "content": WRITER_PROMPT},
                  {"role": "user", "content": json.dumps(facts, ensure_ascii=False, indent=1)}])
    emit({"type": "llm_end", "step": 1, "tool_calls": 0, "completion_tokens": r.completion_tokens or 0})
    header = (f"{VERDICT_ICON[rules['result']]} **النتيجة: {rules['result_ar']}** "
              f"— {case['title']} [{case['id']}]")
    if deadline:
        header += f"\nآخر موعد للطعن: {deadline['deadline']} ({deadline['deadline_weekday_ar']})"
    return done(case_id=case_id, verdict=rules["result"], verdict_ar=rules["result_ar"], failed=rules["failed"],
                answer=f"{header}\n\n{r.content}", llm_steps=1,
                prompt_tokens=r.prompt_tokens or 0, completion_tokens=r.completion_tokens or 0)
