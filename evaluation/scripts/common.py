"""Shared by the evaluation scripts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from briefing.retrieval import Library
from briefing.schema import Draft

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "evaluation/datasets/tasks.jsonl"
RESULTS = ROOT / "evaluation/results"
RUNS = RESULTS / "runs.jsonl"
ARMS = ("single", "multi", "multi_review")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def library() -> Library:
    return Library.load(ROOT / "data/corpus", ROOT / "data/corpus.lock.json")


def matches(patterns: list[str], text: str) -> bool:
    """``.`` stays within one statement, because statements are joined by line breaks."""
    text = text.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def statements_text(draft: Draft | None) -> str:
    return "\n".join(" ".join(s.text.split()) for s in draft.statements) if draft else ""
