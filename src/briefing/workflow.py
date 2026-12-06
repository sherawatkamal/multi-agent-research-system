"""The LangGraph workflow and its orchestration rules.

    single        retrieve -> solo ---------------------------------> finish
    multi         retrieve -> research -> write --------------------> finish
    multi_review  retrieve -> research -> write -> review -> finish
                                            ^________|  at most ``max_revisions`` times

Routing, limits and failure handling are code. Models only fill in typed handoffs.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from collections.abc import Callable, Iterator
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from briefing import prompts
from briefing.config import Settings
from briefing.llm import LLM, BudgetExceeded, LLMError, build_llm
from briefing.retrieval import Library
from briefing.schema import (
    Draft,
    Evidence,
    Issue,
    Mode,
    Research,
    Review,
    SearchPlan,
    State,
    Status,
    Step,
    output_schema,
)

logger = logging.getLogger(__name__)
Update = dict[str, Any]


class OutputError(LLMError):
    """The model did not produce a valid handoff, even after one repair attempt."""


class DeadlineExceeded(LLMError):
    """The briefing ran out of time."""


def parse_output[T: BaseModel](text: str, model: type[T]) -> T:
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found")
    value, _ = json.JSONDecoder(strict=False).raw_decode(text, start)
    return model.model_validate(value)


def numbers(text: str) -> set[str]:
    """Figures in a text, ignoring evidence ids and leading zeros ("03" equals "3")."""
    text = re.sub(r"\bE\d+\b", " ", text)
    found = (n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text))
    return {n.lstrip("0") or "0" if n.isdigit() else n for n in found}


def withholds(issue: Issue) -> bool:
    """Statements kept back when objections remain.

    The reviewer's "unsupported" and "contradicted" verdicts, and citations of evidence that does
    not exist. A figure the code check cannot find stays a revision instruction only: dates and
    quarters can be written in ways the check does not recognise.
    """
    if issue.source == "check":
        return issue.problem == "wrong_citation"
    return issue.problem in ("unsupported", "contradicted")


def check_draft(draft: Draft, evidence: list[Evidence]) -> list[Issue]:
    """Checks that need no judgement: citations exist, and figures occur in the cited text."""
    by_id = {e.evidence_id: e for e in evidence}
    issues = []

    def add(position: int, problem: Any, instruction: str) -> None:
        issues.append(
            Issue(statement=position, problem=problem, instruction=instruction, source="check")
        )

    for position, statement in enumerate(draft.statements, start=1):
        known = [by_id[c] for c in statement.citations if c in by_id]
        if len(known) < len(statement.citations) or not known:
            add(position, "wrong_citation", f"Cite existing evidence ids only: {sorted(by_id)}.")
            continue
        unknown = numbers(statement.text) - numbers(" ".join(f"{e.title} {e.text}" for e in known))
        if unknown:
            add(
                position,
                "unsupported",
                f"The cited evidence does not contain these figures: {sorted(unknown)}.",
            )
    return issues


class _Usage:
    def __init__(self) -> None:
        self.calls = self.input_tokens = self.output_tokens = 0


class Workflow:
    def __init__(
        self,
        library: Library,
        llm: LLM,
        settings: Settings,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.library, self.llm, self.settings, self.clock = library, llm, settings, clock
        self.checkpointer = checkpointer
        graph = StateGraph(State)
        for name, node in (
            ("retrieve", self._retrieve),
            ("solo", self._solo),
            ("research", self._research),
            ("write", self._write),
            ("review", self._review),
        ):
            graph.add_node(name, self._guard(name, node))  # type: ignore[call-overload]
        graph.add_node("finish", self._finish)
        graph.add_edge(START, "retrieve")
        for name in ("retrieve", "solo", "research", "write", "review"):
            graph.add_conditional_edges(name, self._route_after(name))
        graph.add_edge("finish", END)
        self.graph = graph.compile(checkpointer=checkpointer)

    @classmethod
    def from_settings(cls, settings: Settings) -> Workflow:
        connection = sqlite3.connect(settings.checkpoint_db, check_same_thread=False)
        library = Library.load(settings.corpus_dir, settings.lock_file)
        return cls(library, build_llm(settings), settings, SqliteSaver(connection))

    # Public interface

    def run(
        self,
        task_id: str,
        question: str,
        mode: Mode = "multi_review",
        evidence: list[Evidence] | None = None,
    ) -> State:
        """Run one briefing to its end. See ``stream`` for the arguments."""
        *_, last = self.stream(task_id, question, mode, evidence)
        return last

    def stream(
        self,
        task_id: str,
        question: str,
        mode: Mode = "multi_review",
        evidence: list[Evidence] | None = None,
    ) -> Iterator[State]:
        """Yield the state after every step.

        Passing ``evidence`` skips planning and retrieval, which keeps comparisons fair.
        """
        if not question.strip():
            raise ValueError("question is empty")
        if self.get(task_id):
            raise ValueError(f"task {task_id!r} already exists; resume it or choose another id")
        state = State(
            task_id=task_id,
            question=question.strip(),
            mode=mode,
            started_at=self.clock(),
            evidence=evidence or [],
        )
        for values in self.graph.stream(state, self._config(task_id), stream_mode="values"):
            yield State.model_validate(values)

    def get(self, task_id: str) -> State | None:
        """The last checkpoint of a briefing."""
        if self.checkpointer is None:
            return None
        values = self.graph.get_state(self._config(task_id)).values
        return State.model_validate(values) if values else None

    def resume(self, task_id: str) -> State:
        """Continue an interrupted briefing from its last checkpoint."""
        config = self._config(task_id)
        snapshot = self.graph.get_state(config)
        if not snapshot.values:
            raise KeyError(task_id)
        if snapshot.next:
            # The time spent while the process was down does not count against the deadline.
            spent = sum(s.duration_s for s in State.model_validate(snapshot.values).trace)
            self.graph.update_state(config, {"started_at": self.clock() - spent})
            return State.model_validate(self.graph.invoke(None, config))
        return State.model_validate(snapshot.values)

    @staticmethod
    def _config(task_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": task_id}, "recursion_limit": 25}

    # Orchestration

    def _route_after(self, node: str) -> Callable[[State], str]:
        def route(state: State) -> str:
            if state.error:
                return "finish"
            if node == "retrieve":
                return "solo" if state.mode == "single" else "research"
            if node == "research":
                return "write"
            if node == "write" and state.mode == "multi_review":
                return "review"
            if (
                node == "review"
                and state.reviews[-1].issues
                and state.revision_count < self.settings.max_revisions
            ):
                return "write"
            return "finish"

        return route

    def _guard(
        self, name: str, node: Callable[[State, _Usage], tuple[Update, str]]
    ) -> Callable[[State], Update]:
        """Enforce limits, record the trace and turn expected failures into state."""

        def wrapped(state: State) -> Update:
            usage = _Usage()
            started = self.clock()
            error = None
            update: Update = {}
            try:
                if started - state.started_at > self.settings.deadline_s:
                    raise DeadlineExceeded(f"deadline of {self.settings.deadline_s:g}s passed")
                update, summary = node(state, usage)
            except LLMError as exc:
                error = f"{type(exc).__name__}: {exc}"
                summary = "failed"
                update = {"error": f"{name}: {error}"}
            step = Step(
                agent=name,
                summary=summary,
                started_s=started - state.started_at,
                duration_s=self.clock() - started,
                model_calls=usage.calls,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                error=error,
            )
            logger.info("step finished", extra={"task": state.task_id, "step": step.model_dump()})
            return self._plain({**update, "trace": [*state.trace, step]})

        return wrapped

    @staticmethod
    def _plain(update: Update) -> Update:
        """Checkpoints hold JSON types only, so they outlive changes to these classes."""

        def convert(value: Any) -> Any:
            if isinstance(value, BaseModel):
                return value.model_dump(mode="json")
            return [convert(v) for v in value] if isinstance(value, list) else value

        return {k: convert(v) for k, v in update.items()}

    def _ask[T: BaseModel](
        self, state: State, usage: _Usage, system: str, user: str, model: type[T]
    ) -> T:
        schema = output_schema(model)
        prompt = user
        for _ in range(2):
            if state.totals()["model_calls"] + usage.calls >= self.settings.max_model_calls:
                raise BudgetExceeded(
                    f"limit of {self.settings.max_model_calls} model calls reached"
                )
            response = self.llm.complete(system, prompt, schema)
            usage.calls += 1
            usage.input_tokens += response.input_tokens
            usage.output_tokens += response.output_tokens
            try:
                return parse_output(response.text, model)
            except (ValueError, ValidationError) as exc:
                reason = "the reply was cut off" if response.truncated else str(exc)[:300]
                prompt = f"{user}\n\nYour previous reply was rejected: {reason}. Return only JSON."
        raise OutputError(f"no valid {model.__name__} after a repair attempt")

    # Agents

    def _retrieve(self, state: State, usage: _Usage) -> tuple[Update, str]:
        if state.evidence:
            return {}, f"{len(state.evidence)} passages supplied"
        plan = self._ask(
            state, usage, prompts.PLAN, prompts.question_block(state.question), SearchPlan
        )
        # The question itself is always searched, so a poor plan cannot lose its terms.
        queries = [state.question, *plan.queries]
        evidence = self.library.evidence_pack(queries, self.settings.passages)
        if not evidence:
            raise LLMError("no document matches the question")
        return {"queries": queries, "evidence": evidence}, f"{len(evidence)} passages found"

    def _solo(self, state: State, usage: _Usage) -> tuple[Update, str]:
        user = (
            f"{prompts.evidence_block(state.evidence)}\n\n{prompts.question_block(state.question)}"
        )
        draft = self._ask(state, usage, prompts.SINGLE, user, Draft)
        return {"drafts": [draft]}, f"{len(draft.statements)} statements"

    def _research(self, state: State, usage: _Usage) -> tuple[Update, str]:
        user = (
            f"{prompts.evidence_block(state.evidence)}\n\n{prompts.question_block(state.question)}"
        )
        research = self._ask(state, usage, prompts.RESEARCH, user, Research)
        known = {e.evidence_id for e in state.evidence}
        kept = [f for f in research.findings if f.evidence_ids and set(f.evidence_ids) <= known]
        dropped = len(research.findings) - len(kept)
        if not kept and not research.unresolved:
            raise OutputError("the research agent returned no finding with valid evidence")
        return (
            {"research": research.model_copy(update={"findings": kept})},
            f"{len(kept)} findings, {dropped} dropped, {len(research.unresolved)} unresolved",
        )

    def _write(self, state: State, usage: _Usage) -> tuple[Update, str]:
        assert state.research is not None  # noqa: S101 - guaranteed by the graph
        user = (
            f"{prompts.question_block(state.question)}\n\n{prompts.findings_block(state.research)}"
        )
        revising = bool(state.reviews)
        if revising:
            user += "\n\n" + prompts.revision_block(
                state.drafts[-1], state.reviews[-1].issues, state.evidence
            )
        draft = self._ask(state, usage, prompts.WRITER, user, Draft)
        update: Update = {"drafts": [*state.drafts, draft]}
        if revising:
            update["revision_count"] = state.revision_count + 1
        return update, f"{len(draft.statements)} statements{' (revision)' if revising else ''}"

    def _review(self, state: State, usage: _Usage) -> tuple[Update, str]:
        draft = state.drafts[-1]
        user = "\n\n".join(
            (
                prompts.evidence_block(state.evidence),
                prompts.question_block(state.question),
                prompts.draft_block(draft),
            )
        )
        review = self._ask(state, usage, prompts.REVIEWER, user, Review)
        # References to statements that do not exist cannot be acted on.
        judged = [
            i.model_copy(update={"source": "model"})
            for i in review.issues
            if 0 <= i.statement <= len(draft.statements)
        ]
        checked = check_draft(draft, state.evidence)
        return (
            {"reviews": [*state.reviews, Review(issues=checked + judged)]},
            f"{len(judged)} issues from the model, {len(checked)} from checks",
        )

    def _finish(self, state: State) -> Update:
        """Choose the final status, and withhold statements whose problems were never fixed."""
        if not state.drafts:
            findings = state.research.findings if state.research else []
            partial = [{"text": f.claim, "citations": f.evidence_ids} for f in findings]
            if not partial:
                return {"status": "failed"}
            unresolved = state.research.unresolved if state.research else []
            return {
                "status": "incomplete",
                "final": {"statements": partial, "unresolved": unresolved},
            }
        draft = state.drafts[-1]
        # Objections to the published draft are honoured even if a later step failed.
        reviewed = state.mode == "multi_review" and len(state.reviews) == len(state.drafts)
        issues = state.reviews[-1].issues if reviewed else []
        withheld = {i.statement for i in issues if withholds(i)}
        status: Status
        if state.error:
            status = "incomplete"
        elif state.mode != "multi_review":
            status = "unreviewed"
        elif not issues:
            status = "approved"
        else:
            status = "revision_limit"
        numbered = list(enumerate(draft.statements, start=1))
        final = draft.model_dump()
        final["statements"] = [s.model_dump() for i, s in numbered if i not in withheld]
        hidden = [s.model_dump() for i, s in numbered if i in withheld]
        if not final["statements"]:
            if hidden:
                return {"status": "failed", "withheld": hidden}
            if status != "incomplete":
                status = "no_answer"
        return {"status": status, "final": final, "withheld": hidden}
