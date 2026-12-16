"""Fixed checklist evaluation (check_rules). Plain code: the verdict never comes
from the model. The ruleset file gives the order, parameters and sources of the
conditions; each condition id maps to one check function below.
"""

from __future__ import annotations

import re
from datetime import date

from src.tools.calc import compute_deadline, load_rules
from src.tools.cases import lookup_case


def _cond(c: dict, passed: bool | None, detail: str, source: str | None = None) -> dict:
    return {"id": c["id"], "description_ar": c["description_ar"], "passed": passed,
            "detail": detail, "source": source or c.get("source")}


def check_rules(case_facts, ruleset: str = "admissibility") -> dict:
    """Evaluate a ruleset against one case.

    `case_facts` is a case dict as returned by lookup_case()["case"], or a case
    number / id, which is looked up. Every condition is evaluated and reported.
    passed=None means the condition does not apply or cannot be checked.
    """
    if not re.fullmatch(r"[a-z_]+", str(ruleset)):
        return {"found": False, "error": "unknown_ruleset", "ruleset": ruleset,
                "message": f"Unknown ruleset '{ruleset}'."}
    if ruleset != "admissibility":
        return {"found": False, "error": "unknown_ruleset", "ruleset": ruleset,
                "message": f"Unknown ruleset '{ruleset}'. Valid: ['admissibility']."}

    if not isinstance(case_facts, dict):
        looked_up = lookup_case(case_facts)
        if not looked_up["found"]:
            return looked_up
        case_facts = looked_up["case"]

    rules = load_rules(ruleset)
    case = case_facts
    appeal = case.get("appeal")
    party_ids = {p.get("id") or p.get("party_id") for p in case.get("parties", [])}
    has_judgment = bool(case.get("judgment_date") and case.get("notification_date"))
    procedure = (appeal or {}).get("procedure_type")

    deadline = None
    if has_judgment and appeal and procedure in rules["procedures"]:
        deadline = compute_deadline(case["notification_date"], procedure)

    results = []
    for c in rules["conditions"]:
        cid = c["id"]
        if cid == "judgment_exists":
            results.append(_cond(c, has_judgment,
                                 f"صدر الحكم في {case['judgment_date']} وبلغ في {case['notification_date']}." if has_judgment
                                 else "لم يصدر حكم في الدعوى بعد، فلا يوجد ما يطعن فيه."))
        elif not has_judgment:
            results.append(_cond(c, None, "لا ينطبق: لا يوجد حكم."))
        elif appeal is None:
            results.append(_cond(c, None, "لا ينطبق: لم يقدم طعن."))
        elif cid == "appellant_is_party":
            ok = appeal["appellant_party_id"] in party_ids
            name = appeal.get("appellant_name") or appeal["appellant_party_id"]
            results.append(_cond(c, ok, f"الطاعن ({name}) {'طرف' if ok else 'ليس طرفاً'} في الدعوى."))
        elif cid == "appealable_amount":
            if procedure not in c.get("applies_to", [procedure]):
                results.append(_cond(c, None, f"لا ينطبق على {rules['procedures'][procedure]['name_ar']}."))
            else:
                ok = case["claim_amount"] >= c["min_claim_amount"]
                results.append(_cond(c, ok, f"قيمة الدعوى {case['claim_amount']:g} {'≥' if ok else '<'} "
                                            f"{c['min_claim_amount']}، فالحكم {'قابل للاستئناف' if ok else 'قطعي'}."))
        elif cid == "filed_within_deadline":
            source = c["source_by_procedure"].get(procedure)
            if deadline is None or not deadline["found"]:
                results.append(_cond(c, None, f"نوع الطعن غير معروف: {procedure}.", source))
            else:
                filed = date.fromisoformat(appeal["filed_date"])
                last = date.fromisoformat(deadline["deadline"])
                diff = (last - filed).days
                ok = diff >= 0
                when = ("في آخر يوم من الميعاد" if diff == 0 else
                        f"قبل انتهاء الميعاد بـ {diff} يوماً" if ok else f"بعد انتهاء الميعاد بـ {-diff} يوماً")
                results.append(_cond(c, ok, f"قدم الطعن في {appeal['filed_date']}، وآخر موعد {deadline['deadline']}: {when}.",
                                     source))
        elif cid == "grounds_stated":
            ok = bool(appeal.get("grounds_stated"))
            results.append(_cond(c, ok, "بينت أسباب الطعن." if ok else "لم تبين أسباب الطعن في اللائحة."))
        elif cid == "fee_paid":
            ok = bool(appeal.get("fee_paid"))
            results.append(_cond(c, ok, "دفع الرسم." if ok else "لم يدفع الرسم."))
        else:
            return {"found": False, "error": "unknown_condition", "condition": cid,
                    "message": f"Ruleset '{ruleset}' has a condition with no check: {cid}."}

    failed = [r["id"] for r in results if r["passed"] is False]
    if not has_judgment or appeal is None:
        verdict = "not_applicable"
    else:
        verdict = "inadmissible" if failed else "admissible"
    verdict_ar = {"admissible": "مقبول شكلاً", "inadmissible": "مردود شكلاً", "not_applicable": "لا ينطبق"}[verdict]

    sources = [case["id"]]
    for r in results:  # every article shown in the checklist can be cited, applicable or not
        if r["source"] and r["source"] not in sources:
            sources.append(r["source"])
    if deadline and deadline["found"]:
        sources += [s for s in deadline["source_ids"] if s not in sources]

    return {"found": True, "ruleset": ruleset, "case_id": case["id"], "result": verdict, "result_ar": verdict_ar,
            "failed": failed, "conditions": results,
            "deadline": deadline if deadline and deadline["found"] else None, "source_ids": sources}
