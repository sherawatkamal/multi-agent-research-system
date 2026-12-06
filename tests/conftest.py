from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from briefing.config import Settings
from briefing.llm import LLMResponse
from briefing.retrieval import Library
from briefing.schema import Evidence
from briefing.workflow import Workflow

CORPUS = Path(__file__).parent / "fixtures/corpus"
EVIDENCE = [
    Evidence(evidence_id="E1", doc_id="a", title="Ledger", url="", text="It launched in 2019."),
    Evidence(evidence_id="E2", doc_id="b", title="Team", url="", text="It has 35 employees."),
]


def draft(*statements: tuple[str, list[str]], unresolved: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        "statements": [{"text": t, "citations": c} for t, c in statements],
        "unresolved": list(unresolved),
    }


def issue(statement: int, problem: str = "unsupported") -> dict[str, Any]:
    return {"statement": statement, "problem": problem, "instruction": "fix it"}


RESEARCH = {
    "findings": [
        {"claim": "Launched in 2019.", "evidence_ids": ["E1"]},
        {"claim": "Has 35 employees.", "evidence_ids": ["E2"]},
    ],
    "unresolved": [],
}
GOOD = draft(("It launched in 2019.", ["E1"]), ("It has 35 employees.", ["E2"]))


class Scripted:
    """Plays back replies in order. An exception in the script is raised."""

    model = "scripted"

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResponse:
        self.prompts.append((system, user))
        reply = self.script.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return LLMResponse(text=text, model="scripted", input_tokens=10, output_tokens=5,
                           latency_s=0)  # fmt: skip


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        corpus_dir=CORPUS,
        lock_file=None,
        checkpoint_db=tmp_path / "checkpoints.sqlite",
    )


@pytest.fixture
def library() -> Library:
    return Library.load(CORPUS, None)


@pytest.fixture
def flow(library: Library, settings: Settings):
    def build(*script: Any, checkpointer: Any = None, clock: Any = None, **changes: Any):
        extra = {"clock": clock} if clock else {}
        llm = Scripted(*script)
        configured = settings.model_copy(update=changes)
        return Workflow(library, llm, configured, checkpointer, **extra), llm

    return build
