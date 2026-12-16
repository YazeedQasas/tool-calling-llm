"""Load the synthetic data: cases into SQLite, law articles into the vector index.

    python -m scripts.load_data            # build (index reused if unchanged)
    python -m scripts.load_data --rebuild  # force re-embedding

Needs the local embedding model running (config.yaml -> embeddings).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from src.config import ROOT, load_config
from src.embeddings import VectorIndex, embed, texts_hash


def _rel(path: Path) -> str:
    """Path relative to the repo when inside it, for tidy log lines."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def read_json(name: str) -> dict:
    with open(ROOT / "data" / name, encoding="utf-8") as f:
        return json.load(f)


SCHEMA = """
CREATE TABLE parties (
    id   TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    type TEXT NOT NULL
);
CREATE TABLE cases (
    id                TEXT PRIMARY KEY,
    case_no           INTEGER UNIQUE NOT NULL,
    title             TEXT NOT NULL,
    type              TEXT NOT NULL,
    court             TEXT NOT NULL,
    status            TEXT NOT NULL,
    status_ar         TEXT NOT NULL,
    claim_amount      REAL,
    currency          TEXT,
    filing_date       TEXT,
    judgment_date     TEXT,
    notification_date TEXT,
    next_hearing_date TEXT,
    judgment_summary  TEXT,
    appeal_json       TEXT,          -- the filed appeal/objection, or NULL
    cited_articles    TEXT NOT NULL, -- JSON list of article ids
    prior_judgments   TEXT NOT NULL  -- JSON list of judgment ids
);
CREATE TABLE case_parties (
    case_id  TEXT NOT NULL REFERENCES cases(id),
    party_id TEXT NOT NULL REFERENCES parties(id),
    role     TEXT NOT NULL,
    role_ar  TEXT NOT NULL,
    PRIMARY KEY (case_id, party_id)
);
CREATE TABLE judgments (
    id      TEXT PRIMARY KEY,
    case_id TEXT NOT NULL REFERENCES cases(id),
    court   TEXT NOT NULL,
    date    TEXT NOT NULL,
    kind    TEXT NOT NULL,
    kind_ar TEXT NOT NULL,
    summary TEXT NOT NULL,
    cites   TEXT NOT NULL            -- JSON list of article ids
);
"""


def build_db(db_path: Path) -> None:
    cases, judgments = read_json("cases.json"), read_json("judgments.json")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)  # always rebuilt from the JSON, the source of truth
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO parties VALUES (:id, :name, :type)", cases["parties"])
    for c in cases["cases"]:
        con.execute(
            "INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (c["id"], c["case_no"], c["title"], c["type"], c["court"], c["status"], c["status_ar"],
             c["claim_amount"], c["currency"], c["filing_date"], c["judgment_date"],
             c["notification_date"], c.get("next_hearing_date"), c["judgment_summary"],
             json.dumps(c["appeal"], ensure_ascii=False) if c["appeal"] else None,
             json.dumps(c["cited_articles"]), json.dumps(c["prior_judgments"])),
        )
        con.executemany(
            "INSERT INTO case_parties VALUES (?,?,?,?)",
            [(c["id"], p["party_id"], p["role"], p["role_ar"]) for p in c["parties"]],
        )
    for j in judgments["judgments"]:
        con.execute(
            "INSERT INTO judgments VALUES (?,?,?,?,?,?,?,?)",
            (j["id"], j["case_id"], j["court"], j["date"], j["kind"], j["kind_ar"],
             j["summary"], json.dumps(j["cites"])),
        )
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("parties", "cases", "case_parties", "judgments")}
    con.close()
    print(f"SQLite  {_rel(db_path)}: {counts}")


def article_text(article: dict, law_name: str) -> str:
    """The text that gets embedded for one article."""
    return f"{law_name} - المادة {article['number']}: {article['title']}\n{article['text']}"


def build_index(index_path: Path, rebuild: bool) -> None:
    laws = read_json("laws.json")
    law_names = {law["id"]: law["name"] for law in laws["laws"]}
    articles = laws["articles"]
    texts = [article_text(a, law_names[a["law_id"]]) for a in articles]
    model = load_config()["embeddings"]["model"]
    h = texts_hash(texts)

    if index_path.exists() and not rebuild:
        old = VectorIndex.load(index_path)
        if old.model == model and old.source_hash == h:
            print(f"Vectors {_rel(index_path)}: unchanged, reused ({len(old.ids)} articles)")
            return

    vecs = embed(texts)
    VectorIndex(ids=[a["id"] for a in articles], vectors=vecs, model=model, source_hash=h).save(index_path)
    print(f"Vectors {_rel(index_path)}: {vecs.shape[0]} articles x {vecs.shape[1]} dims ({model})")


def smoke_query(db_path: Path, index_path: Path) -> None:
    con = sqlite3.connect(db_path)
    row = con.execute("SELECT id, title, status_ar, next_hearing_date FROM cases WHERE case_no = 3").fetchone()
    parties = con.execute(
        "SELECT p.name, cp.role_ar FROM case_parties cp JOIN parties p ON p.id = cp.party_id WHERE cp.case_id = ?",
        (row[0],),
    ).fetchall()
    con.close()
    print(f"\nCase no. 3 -> {row[0]}: {row[1]} | {row[2]} | next hearing {row[3]}")
    for name, role in parties:
        print(f"    {role}: {name}")

    index = VectorIndex.load(index_path)
    query = "ما هي مدة الطعن بالاستئناف؟"
    print(f"\nSearch: {query}")
    for aid, score in index.search(embed([query])[0], k=3):
        print(f"    {aid}  {score:.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rebuild", action="store_true", help="re-embed articles even if unchanged")
    args = ap.parse_args()
    paths = load_config()["paths"]
    db_path, index_path = ROOT / paths["cases_db"], ROOT / paths["article_index"]
    build_db(db_path)
    build_index(index_path, args.rebuild)
    smoke_query(db_path, index_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
