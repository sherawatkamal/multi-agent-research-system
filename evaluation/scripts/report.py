"""Compute every reported number from the saved runs, without model calls."""

from __future__ import annotations

import itertools
import json
import statistics
import sys
from typing import Any

from common import ARMS, RESULTS, RUNS, TASKS, library, matches, read_jsonl, statements_text
from export_audit import statement_key

from briefing.schema import Draft, State
from briefing.workflow import check_draft

AUDIT = RESULTS / "audit_labels.jsonl"
NAMES = {"single": "Single agent", "multi": "Research + writer", "multi_review": "+ reviewer"}


def score(task: dict[str, Any], record: dict[str, Any], labels: dict[str, Any]) -> dict[str, Any]:
    searches = json.loads((RESULTS / "searches.json").read_text())[task["id"]]
    evidence = library().evidence_pack(searches, record["limits"]["passages"])
    state = State.model_validate({**record, "evidence": [e.model_dump() for e in evidence]})
    pack = " ".join(" ".join(e.text.split()) for e in evidence)
    points = task["key_points"]
    reachable = [" ".join(p["quote"].split()) in pack for p in points]

    def covered(draft: Draft | None) -> int:
        return sum(matches(p["patterns"], statements_text(draft)) for p in points)

    final = state.final
    statements = final.statements if final else []
    row: dict[str, Any] = {
        "task": task["id"],
        "arm": record["mode"],
        "status": state.status,
        "key_points": len(points),
        "reachable": sum(reachable),
        "covered": covered(final),
        "covered_first_draft": covered(state.drafts[0] if state.drafts else None),
        "statements": len(statements),
        "withheld": len(state.withheld),
        "check_failures": len({i.statement for i in check_draft(final, evidence)}) if final else 0,
        "revisions": state.revision_count,
        "reviewer_issues": [len(r.issues) for r in state.reviews],
        **state.totals(),
    }
    if task["missing"]:
        unresolved = " ".join(final.unresolved) if final else ""
        row["gap_reported"] = matches(task["missing"]["patterns"], unresolved)
    if labels:
        verdicts = [labels[statement_key(state.question, s.text, s.citations)] for s in statements]
        row["unsupported"] = sum(v["support"] == "unsupported" for v in verdicts)
        row["partly_supported"] = sum(v["support"] == "partial" for v in verdicts)
        row["contradicted"] = sum(v["support"] == "contradicted" for v in verdicts)
        row["wrong_citation"] = sum(not v["citation_ok"] for v in verdicts)
    return row


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def total(key: str) -> float:
        return sum(r[key] for r in rows)

    out = {
        "tasks": len(rows),
        "completed": sum(r["status"] in ("approved", "unreviewed", "revision_limit") for r in rows),
        "statuses": {s: sum(r["status"] == s for r in rows) for s in {r["status"] for r in rows}},
        "coverage": total("covered") / total("key_points"),
        "coverage_first_draft": total("covered_first_draft") / total("key_points"),
        "evidence_ceiling": total("reachable") / total("key_points"),
        "statements": total("statements"),
        "withheld": total("withheld"),
        "check_failures": total("check_failures"),
        "gaps_reported": sum(r.get("gap_reported", False) for r in rows),
        "revisions": total("revisions"),
        "tasks_revised": sum(r["revisions"] > 0 for r in rows),
        "mean_model_calls": statistics.fmean(r["model_calls"] for r in rows),
        "mean_input_tokens": statistics.fmean(r["input_tokens"] for r in rows),
        "mean_output_tokens": statistics.fmean(r["output_tokens"] for r in rows),
        "median_duration_s": statistics.median(r["duration_s"] for r in rows),
    }
    for key in ("unsupported", "partly_supported", "contradicted", "wrong_citation"):
        if key in rows[0]:
            out[key] = total(key)
    return out


def paired(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, int]:
    """Count tasks, not averages: with 12 tasks a mean difference says little."""
    by = {(r["task"], r["arm"]): r["covered"] for r in rows}
    diffs = [by[t, b] - by[t, a] for t in sorted({r["task"] for r in rows})]
    return {
        "better": sum(d > 0 for d in diffs),
        "equal": sum(d == 0 for d in diffs),
        "worse": sum(d < 0 for d in diffs),
    }


def main() -> int:
    tasks = {t["id"]: t for t in read_jsonl(TASKS)}
    labels = {r["key"]: r for r in read_jsonl(AUDIT)} if AUDIT.exists() else {}
    records = read_jsonl(RUNS)
    if len(records) != len(tasks) * len(ARMS):
        print(f"incomplete: {len(records)} runs", file=sys.stderr)
        return 1
    rows = [score(tasks[r["task_id"]], r, labels) for r in records]
    summary = {
        "model": records[0]["model"],
        "limits": records[0]["limits"],
        "arms": {arm: summarise([r for r in rows if r["arm"] == arm]) for arm in ARMS},
        "coverage_by_task": {
            f"{b} vs {a}": paired(rows, a, b) for a, b in itertools.combinations(ARMS, 2)
        },
        "rows": rows,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    arms = summary["arms"]
    print("| |" + "|".join(NAMES[a] for a in ARMS) + "|\n|---|" + "---|" * len(ARMS))
    for key in arms["single"]:
        cells = [arms[a][key] for a in ARMS]
        text = [f"{c:.2f}" if isinstance(c, float) else str(c) for c in cells]
        print(f"| {key} | " + " | ".join(text) + " |")
    print(json.dumps(summary["coverage_by_task"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
