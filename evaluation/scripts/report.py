"""Compute every reported number from the saved runs, without model calls."""

from __future__ import annotations

import itertools
import json
import math
import statistics
import sys
from typing import Any

from common import ARMS, RESULTS, RUNS, TASKS, library, matches, read_jsonl, statements_text
from export_audit import statement_key

from briefing.schema import COMPLETED, Draft, State
from briefing.workflow import check_draft

AUDIT = RESULTS / "audit_labels.jsonl"
NAMES = {"single": "Single agent", "multi": "Research + writer", "multi_review": "+ reviewer"}


def score(task: dict[str, Any], record: dict[str, Any], labels: dict[str, Any]) -> dict[str, Any]:
    searches = json.loads((RESULTS / "searches.json").read_text())[task["id"]]
    evidence = library().evidence_pack(searches, record["limits"]["passages"])
    if [(e["evidence_id"], e["doc_id"]) for e in record["evidence"]] != [
        (e.evidence_id, e.doc_id) for e in evidence
    ]:
        raise SystemExit(f"{task['id']}: the evidence differs from the recorded run")
    state = State.model_validate({**record, "evidence": [e.model_dump() for e in evidence]})
    pack = " ".join(" ".join(e.text.split()) for e in evidence)
    points = task["key_points"]
    reachable = [" ".join(p["quote"].split()) in pack for p in points]

    def covered(draft: Draft | None) -> int:
        return sum(matches(p["patterns"], statements_text(draft)) for p in points)

    # Partial output is scored as nothing in every arm. Otherwise an arm whose writer failed
    # would still earn credit for its research notes, which the single agent cannot.
    complete = state.status in COMPLETED
    final = state.final if complete else None
    statements = final.statements if final else []
    row: dict[str, Any] = {
        "task": task["id"],
        "arm": record["mode"],
        "status": state.status,
        "key_points": len(points),
        "reachable": sum(reachable),
        "covered": covered(final) if complete else 0,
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
        keys = [statement_key(state.question, s.text, s.citations) for s in statements]
        row["unlabelled"] = sum(k not in labels for k in keys)
        verdicts = [labels[k] for k in keys if k in labels]
        row["unsupported"] = sum(v["support"] == "unsupported" for v in verdicts)
        row["partly_supported"] = sum(v["support"] == "partial" for v in verdicts)
        row["contradicted"] = sum(v["support"] == "contradicted" for v in verdicts)
        row["wrong_citation"] = sum(not v["citation_ok"] for v in verdicts)
        held = [
            labels.get(statement_key(state.question, s.text, s.citations)) for s in state.withheld
        ]
        row["withheld_audited"] = sum(v is not None for v in held)
        row["withheld_unsupported"] = sum(
            v is not None and v["support"] in ("unsupported", "contradicted") for v in held
        )
    return row


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def total(key: str) -> float:
        return sum(r[key] for r in rows)

    out = {
        "tasks": len(rows),
        "completed": sum(r["status"] in COMPLETED for r in rows),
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
    for key in (
        "unsupported",
        "partly_supported",
        "contradicted",
        "wrong_citation",
        "unlabelled",
        "withheld_audited",
        "withheld_unsupported",
    ):
        if key in rows[0]:
            out[key] = total(key)
    return out


def paired(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, float]:
    """Count tasks, not averages: with 12 tasks a mean difference says little.

    ``p_two_sided`` is an exact sign test over tasks that differ. One sample per task and arm
    means it ignores the model's sampling variation.
    """
    by = {(r["task"], r["arm"]): r["covered"] for r in rows}
    diffs = [by[t, b] - by[t, a] for t in sorted({r["task"] for r in rows})]
    better, worse = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n, k = better + worse, min(better, worse)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"better": better, "equal": len(diffs) - n, "worse": worse, "p_two_sided": p}


def main() -> int:
    tasks = {t["id"]: t for t in read_jsonl(TASKS)}
    labels = {r["key"]: r for r in read_jsonl(AUDIT)} if AUDIT.exists() else {}
    records = read_jsonl(RUNS)
    if len(records) != len(tasks) * len(ARMS):
        print(f"incomplete: {len(records)} runs", file=sys.stderr)
        return 1
    for key in ("model", "limits", "dataset_sha256"):
        values = {json.dumps(r[key], sort_keys=True) for r in records}
        if len(values) > 1:
            print(f"runs differ in {key}: {values}", file=sys.stderr)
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
