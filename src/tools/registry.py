"""The tools the model can call: name -> Python function + JSON schema.

The router (Phase 6) exposes a subset of these per route; with no router, all
of them are exposed. verify_citations and decline are pipeline steps, not tools.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.graph import get_neighbors, search_with_context
from src.tools.calc import COMPUTATIONS, compute, compute_deadline
from src.tools.cases import lookup_case
from src.tools.law import check_status, get_article, search_law
from src.tools.rules import check_rules


@dataclass(frozen=True)
class Tool:
    name: str
    fn: Callable[..., dict]
    description: str
    parameters: dict

    @property
    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


def _obj(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required}


LAW_ID = {"type": "string", "enum": ["LAW-RENT", "LAW-PROC"],
          "description": "LAW-RENT = قانون الإيجار التجريبي، LAW-PROC = قانون أصول المحاكمات المدنية التجريبي"}
ARTICLE_NO = {"type": "integer", "description": "Article number, e.g. 5"}
DATE = {"type": "string", "description": "Date in YYYY-MM-DD format"}

_TOOLS = [
    Tool("lookup_case", lookup_case,
         "Get one court case by its number: parties and roles, dates (filing, judgment, notification), "
         "status, filed appeal, cited articles and prior judgments. Use for any question about a specific case.",
         _obj({"case_id": {"type": "string", "description": "Case number, e.g. \"3\" or \"CASE-3\""}}, ["case_id"])),
    Tool("search_law", search_law,
         "Semantic search over the law articles. Returns the most relevant articles with their text. "
         "Use when the user asks what the law says about a topic and no article number is given.",
         _obj({"query": {"type": "string", "description": "The topic to search for, in Arabic"},
               "k": {"type": "integer", "description": "Number of articles to return (default 3)"}}, ["query"])),
    Tool("search_with_context", search_with_context,
         "Like search_law, but also returns the articles linked to each hit (articles they refer to, "
         "and amendments). Use when the answer may depend on related articles, e.g. how a period is counted.",
         _obj({"query": {"type": "string", "description": "The topic to search for, in Arabic"},
               "k": {"type": "integer", "description": "Number of search hits (default 3)"},
               "hops": {"type": "integer", "description": "How many links to follow from each hit (default 1, max 3)"}},
              ["query"])),
    Tool("get_article", get_article,
         "Get the exact text of one article by law and article number, with its status and amendment history.",
         _obj({"law_id": LAW_ID, "article_no": ARTICLE_NO}, ["law_id", "article_no"])),
    Tool("check_status", check_status,
         "Check whether an article was in force, amended, repealed or not yet in force on a given date.",
         _obj({"law_id": LAW_ID, "article_no": ARTICLE_NO,
               "as_of_date": DATE | {"description": "Date to check, YYYY-MM-DD (default: today)"}},
              ["law_id", "article_no"])),
    Tool("get_neighbors", get_neighbors,
         "Explore the knowledge graph around one entity (article, case, party, judgment): what it refers to, "
         "what cites it, who the parties are. Ids look like PROC-5, RENT-9, CASE-1, P-1, JUD-1.",
         _obj({"node_id": {"type": "string", "description": "Entity id, e.g. RENT-9 or CASE-1"},
               "hops": {"type": "integer", "description": "How many levels out (default 1, max 3)"}}, ["node_id"])),
    Tool("compute_deadline", compute_deadline,
         "Compute the last day to file an appeal, objection or cassation from the notification date. "
         "Skips weekends and official holidays. Never compute deadlines yourself; always call this.",
         _obj({"start_date": DATE | {"description": "Notification date of the judgment, YYYY-MM-DD"},
               "procedure_type": {"type": "string", "enum": ["appeal", "objection", "cassation"],
                                  "description": "appeal = استئناف، objection = اعتراض على حكم غيابي، cassation = تمييز"}},
              ["start_date", "procedure_type"])),
    Tool("compute", compute,
         "Compute fees and amounts with the working shown. Never do arithmetic yourself; always call this. "
         "appeal_fee: inputs {claim_amount}. max_deposit: inputs {monthly_rent}. "
         "max_rent_increase: inputs {annual_rent, renewal_date}. days_between: inputs {from_date, to_date}.",
         _obj({"type": {"type": "string", "enum": sorted(COMPUTATIONS)},
               "inputs": {"type": "object", "description": "The inputs for this computation type"}},
              ["type", "inputs"])),
    Tool("check_rules", lambda case_id, ruleset="admissibility": check_rules(case_id, ruleset),
         "Check whether the appeal or objection filed in a case is formally admissible: judgment exists, "
         "appellant is a party, appealable amount, filed on time, grounds stated, fee paid.",
         _obj({"case_id": {"type": "string", "description": "Case number, e.g. \"2\" or \"CASE-2\""},
               "ruleset": {"type": "string", "enum": ["admissibility"]}}, ["case_id"])),
]

TOOLS: dict[str, Tool] = {t.name: t for t in _TOOLS}


def schemas(names: list[str] | None = None) -> list[dict]:
    """JSON schemas for the named tools (default: all), in registry order."""
    return [t.schema for t in _TOOLS if names is None or t.name in names]
