"""Phase 4 checks: compute_deadline, compute, check_rules. Known inputs -> known outputs."""

from datetime import date

import pytest
import yaml

from src.config import ROOT
from src.tools.calc import compute, compute_deadline
from src.tools.cases import lookup_case
from src.tools.rules import check_rules

EXPECTED = yaml.safe_load(open(ROOT / "tests/fixtures/expected_admissibility.yaml", encoding="utf-8"))
CASES_WITH_DEADLINE = [cid for cid, e in EXPECTED.items() if e["deadline"]]


@pytest.fixture(scope="module", autouse=True)
def cases_db():
    path = ROOT / "data/cases.db"
    if not path.exists():
        from scripts.load_data import build_db
        build_db(path)


# --- compute_deadline: every synthetic case ------------------------------------------

@pytest.mark.parametrize("cid", CASES_WITH_DEADLINE)
def test_deadline_matches_expected(cid):
    case = lookup_case(cid)["case"]
    r = compute_deadline(case["notification_date"], case["appeal"]["procedure_type"])
    assert r["found"]
    assert date.fromisoformat(r["raw_deadline"]) == EXPECTED[cid]["deadline_raw"]
    assert date.fromisoformat(r["deadline"]) == EXPECTED[cid]["deadline"]


def test_holiday_edge_case_case5():
    r = compute_deadline("2026-04-26", "appeal")
    assert (r["raw_deadline"], r["deadline"]) == ("2026-05-26", "2026-05-31")
    assert r["extended"] and [s["date"] for s in r["skipped_days"]] == [
        "2026-05-26", "2026-05-27", "2026-05-28", "2026-05-29", "2026-05-30"]
    assert "عيد الأضحى" in r["skipped_days"][0]["reason"] and "السبت" in r["skipped_days"][-1]["reason"]
    assert {"PROC-5", "PROC-6", "PROC-7", "PROC-8"} <= set(r["source_ids"])


# --- compute_deadline: general behaviour ------------------------------------------------

def test_start_day_not_counted():
    # notified Mon 1 June -> day 30 is Wed 1 July, a working day
    r = compute_deadline("2026-06-01", "appeal")
    assert r["deadline"] == "2026-07-01" and not r["extended"]
    assert "PROC-7" not in r["source_ids"]


def test_weekend_extension():
    # notified Wed 4 Feb -> day 30 is Fri 6 March -> Sat -> Sun 8 March
    r = compute_deadline("2026-02-04", "appeal")
    assert (r["raw_deadline"], r["deadline"]) == ("2026-03-06", "2026-03-08")
    assert len(r["skipped_days"]) == 2


def test_objection_is_ten_days():
    r = compute_deadline("2026-09-10", "objection")
    assert r["period_days"] == 10 and r["deadline"] == "2026-09-20"


def test_cassation_is_thirty_days():
    assert compute_deadline("2026-06-01", "cassation")["deadline"] == "2026-07-01"


def test_outside_calendar_warns():
    assert compute_deadline("2030-01-05", "appeal")["warning"]
    assert compute_deadline("2026-06-01", "appeal")["warning"] is None


def test_deadline_errors():
    assert compute_deadline("2026-06-01", "petition")["error"] == "unknown_procedure"
    assert compute_deadline("1/6/2026", "appeal")["error"] == "invalid_date"


def test_steps_are_shown():
    steps = compute_deadline("2026-04-26", "appeal")["steps"]
    assert steps[0].startswith("تاريخ التبليغ: 2026-04-26") and steps[-1].endswith("2026-05-31 (الأحد).")


# --- compute -----------------------------------------------------------------------------------

@pytest.mark.parametrize("claim,fee,note", [
    (4200, 84.0, None),          # 2% of 4200
    (800, 25.0, "الحد الأدنى"),   # 16 -> minimum 25
    (1250, 25.0, None),          # exactly 25
    (30000, 500.0, "الحد الأقصى"),  # 600 -> maximum 500
    (3333, 66.66, None),         # rounding
])
def test_appeal_fee(claim, fee, note):
    r = compute("appeal_fee", {"claim_amount": claim})
    assert r["found"] and r["result"] == fee and r["source_ids"] == ["PROC-12"]
    assert (note is None) or any(note in s for s in r["steps"])


def test_max_deposit():
    r = compute("max_deposit", {"monthly_rent": 450})
    assert r["result"] == 900.0 and r["source_ids"] == ["RENT-11"]


@pytest.mark.parametrize("renewal,rate,new_rent,sources", [
    ("2023-06-30", 0.05, 3150.0, ["RENT-8"]),
    ("2023-07-01", 0.07, 3210.0, ["RENT-8", "RENT-16"]),
])
def test_max_rent_increase_follows_amendment(renewal, rate, new_rent, sources):
    r = compute("max_rent_increase", {"annual_rent": 3000, "renewal_date": renewal})
    assert r["result"]["rate"] == rate and r["result"]["max_new_rent"] == new_rent
    assert r["source_ids"] == sources


def test_days_between():
    # CASE-2: filed 20 days after its deadline
    assert compute("days_between", {"from_date": "2026-03-31", "to_date": "2026-04-20"})["result"] == 20


@pytest.mark.parametrize("type_,inputs,error", [
    ("tax", {}, "unknown_type"),
    ("appeal_fee", {}, "invalid_inputs"),
    ("appeal_fee", {"claim_amount": "lots"}, "invalid_inputs"),
    ("appeal_fee", {"claim_amount": -5}, "invalid_inputs"),
    ("max_rent_increase", {"annual_rent": 1000, "renewal_date": "2019-01-01"}, "invalid_inputs"),
    ("appeal_fee", "4200", "invalid_inputs"),
])
def test_compute_errors(type_, inputs, error):
    r = compute(type_, inputs)
    assert r["found"] is False and r["error"] == error


# --- check_rules: every synthetic case ------------------------------------------------------

@pytest.mark.parametrize("cid", list(EXPECTED))
def test_check_rules_matches_expected(cid):
    r = check_rules(cid)
    assert r["found"]
    assert r["result"] == EXPECTED[cid]["result"], r["conditions"]
    assert r["failed"] == EXPECTED[cid]["failed"]


def test_check_rules_reports_every_condition():
    r = check_rules(2)
    assert [c["id"] for c in r["conditions"]] == [
        "judgment_exists", "appellant_is_party", "appealable_amount",
        "filed_within_deadline", "grounds_stated", "fee_paid"]
    late = next(c for c in r["conditions"] if c["id"] == "filed_within_deadline")
    assert late["passed"] is False and "20" in late["detail"] and late["source"] == "PROC-5"


def test_check_rules_amount_rule_not_applied_to_objection():
    r = check_rules(8)
    amount = next(c for c in r["conditions"] if c["id"] == "appealable_amount")
    deadline = next(c for c in r["conditions"] if c["id"] == "filed_within_deadline")
    assert amount["passed"] is None and deadline["source"] == "PROC-9"


def test_check_rules_no_judgment_marks_rest_not_applicable():
    r = check_rules(3)
    assert r["result"] == "not_applicable" and r["deadline"] is None
    assert [c["passed"] for c in r["conditions"]] == [False, None, None, None, None, None]


def test_check_rules_accepts_case_facts_dict():
    facts = lookup_case(4)["case"]
    assert check_rules(facts)["result"] == "admissible"
    late = facts | {"appeal": facts["appeal"] | {"filed_date": "2026-07-02"}}  # one day late
    assert check_rules(late)["failed"] == ["filed_within_deadline"]


def test_check_rules_sources_include_case_and_articles():
    r = check_rules(5)
    assert r["source_ids"][0] == "CASE-5"
    assert {"PROC-5", "PROC-7", "PROC-12"} <= set(r["source_ids"])


def test_check_rules_errors():
    assert check_rules(99)["error"] == "not_found"
    assert check_rules(1, "../secrets")["error"] == "unknown_ruleset"
    assert check_rules(1, "eviction")["error"] == "unknown_ruleset"
