"""The evaluation scripts end to end, with the mock provider on the fixture corpus."""

import json
import subprocess
import sys
from pathlib import Path

from conftest import CORPUS

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "evaluation/scripts"


def run(script, tmp_path, *args):
    tasks = tmp_path / "tasks.jsonl"
    point = {"fact": "launched 2019", "patterns": ["2019"], "doc_id": "ledger",
             "quote": "launched on 3 March 2019"}  # fmt: skip
    task = {"id": "f1", "title": "t", "question": "When was the ledger launched and priced?",
            "key_points": [point], "missing": None}  # fmt: skip
    tasks.write_text(json.dumps(task) + "\n")
    env = {"EVAL_TASKS": str(tasks), "EVAL_RESULTS": str(tmp_path / "results"),
           "EVAL_CORPUS": str(CORPUS), "EVAL_ALLOW_MOCK": "1", "BRIEFING_LLM_PROVIDER": "mock",
           "BRIEFING_CORPUS_DIR": str(CORPUS), "BRIEFING_PASSAGES": "3",
           "PATH": "/usr/bin:/bin"}  # fmt: skip
    return subprocess.run(  # noqa: S603 - fixed scripts from this repository
       [sys.executable, SCRIPTS / script, *args], env=env, cwd=tmp_path,
                          capture_output=True, text=True)  # fmt: skip


def test_comparison_report_and_audit_export(tmp_path):
    assert run("run_comparison.py", tmp_path).returncode == 0
    report = run("report.py", tmp_path)
    assert report.returncode == 0, report.stderr
    summary = json.loads((tmp_path / "results/summary.json").read_text())
    assert set(summary["arms"]) == {"single", "multi", "multi_review"}
    assert summary["arms"]["single"]["coverage"] == 1.0
    exported = run("export_audit.py", tmp_path, str(tmp_path / "audit"))
    assert exported.returncode == 0, exported.stderr
    # Labels for only some statements are reported, not a crash.
    first = json.loads((tmp_path / "audit/statements.jsonl").read_text().splitlines()[0])
    label = {"key": first["key"], "support": "supported", "citation_ok": True}
    (tmp_path / "results/audit_labels.jsonl").write_text(json.dumps(label) + "\n")
    assert run("report.py", tmp_path).returncode == 0
    summary = json.loads((tmp_path / "results/summary.json").read_text())
    assert sum(arm["unlabelled"] for arm in summary["arms"].values()) > 0


def test_mixed_runs_are_refused(tmp_path):
    run("run_comparison.py", tmp_path)
    path = tmp_path / "results/runs.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["model"] = "another-model"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    result = run("report.py", tmp_path)
    assert result.returncode == 1
    assert "runs differ in model" in result.stderr
