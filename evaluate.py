"""Evaluation: ask the running service the 15 test questions and write results.csv.

Usage (service must be running):  python evaluate.py [--url http://localhost:8000]

How the `outcome` column is decided
-----------------------------------
expected_answers.json holds, for each question, whether the documents contain the
answer, which documents it needs, and "key facts" (regexes) the answer must mention.
The script compares the real API answer with those and assigns an outcome. The
`notes` column explains anything that is not correct. The expectations were written
by hand from the policy files, so a human can (and should) review them.
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
POLICY_DIR = ROOT / "docs" / "policies"


def _norm(s: str) -> str:
    s = re.sub(r"[*#`_]", "", s)
    s = re.sub(r"(?m)^\s*-\s+", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def verify_quotes_against_files(citations: list[dict]) -> list[str]:
    """Check every returned quote appears word-for-word in its source policy file."""
    bad = []
    for c in citations:
        path = POLICY_DIR / f"{c['doc_id']}.md"
        if not path.exists():
            bad.append(f"unknown doc_id {c['doc_id']}")
            continue
        raw = path.read_text(encoding="utf-8")
        if _norm(c["quote"]) not in _norm(raw):
            bad.append(f"quote not found in {c['doc_id']}: {c['quote']!r}")
    return bad


def judge(exp: dict, resp: dict) -> tuple[str, str]:
    if not exp["answerable"]:
        if resp["answered"]:
            return "missed_refusal", "Documents do not contain this, but the assistant answered anyway."
        return "correct_refusal", ""
    if not resp["answered"]:
        return "wrong_refusal", "Refused although the answer is in " + ", ".join(exp["docs"]) + "."
    answer = resp["answer"].lower().replace(",", "")
    missing = [f for f in exp["facts"] if not re.search(f, answer, re.I)]
    cited = {c["doc_id"] for c in resp["citations"]}
    missing_docs = [d for d in exp["docs"] if d not in cited]
    problems = []
    if missing:
        problems.append("answer is missing expected facts " + str(missing))
    if missing_docs:
        problems.append("did not cite " + ", ".join(missing_docs))
    bad_quotes = verify_quotes_against_files(resp.get("citations", []))
    if bad_quotes:
        problems.append("; ".join(bad_quotes))
    if not problems:
        return "correct", ""
    outcome = "incorrect" if len(missing) == len(exp["facts"]) else "partially_correct"
    return outcome, "; ".join(problems)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--out", default=str(ROOT / "results.csv"))
    args = ap.parse_args()

    expected = json.loads((ROOT / "expected_answers.json").read_text(encoding="utf-8"))
    with open(ROOT / "test_questions.csv", newline="", encoding="utf-8") as f:
        text = f.read().replace("\r\r\n", "\n").replace("\r\n", "\n").replace("\r", "\n")
    questions = list(csv.DictReader(text.splitlines()))

    rows = []
    for q in questions:
        qid, question = q["id"], q["question"]
        r = requests.post(f"{args.url}/ask", json={"question": question}, timeout=60)
        if r.status_code != 200:
            raise SystemExit(f"Question {qid} failed with HTTP {r.status_code}: {r.text}")
        resp = r.json()
        outcome, notes = judge(expected[qid], resp)
        rows.append({
            "id": qid, "question": question,
            "answered": str(resp["answered"]).lower(), "answer": resp["answer"],
            "citations": ";".join(dict.fromkeys(f"{c['doc_id']}#{c['section']}" for c in resp["citations"])),
            "outcome": outcome, "notes": notes,
        })
        print(f"[{qid:>2}] {outcome:<16} {question[:70]}")
        time.sleep(1)  # be gentle with the free-tier rate limit

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "question", "answered", "answer", "citations", "outcome", "notes"])
        w.writeheader()
        w.writerows(rows)

    count = lambda o: sum(r["outcome"] == o for r in rows)
    answerable = sum(expected[r["id"]]["answerable"] for r in rows)
    print("\n=== SUMMARY ===")
    print(f"Correct answers : {count('correct')} / {answerable} answerable questions")
    print(f"Correct refusals: {count('correct_refusal')} / {len(rows) - answerable} unanswerable questions")
    failures = [r for r in rows if r["outcome"] not in ("correct", "correct_refusal")]
    print(f"Failures        : {len(failures)}")
    for r in failures:
        print(f"  - Q{r['id']} {r['outcome']}: {r['notes']}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
