"""Orchestration rules, with scripted model replies."""

import itertools

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from briefing.llm import LLMError
from conftest import EVIDENCE, GOOD, RESEARCH, draft, issue

BAD = draft(("It launched in 2019.", ["E1"]), ("It is very popular.", ["E2"]))
OK = {"issues": []}


def agents(state):
    return [s.agent for s in state.trace]


def test_single_agent_uses_one_call(flow):
    workflow, _ = flow(GOOD)
    state = workflow.run("t", "q?", "single", EVIDENCE)
    assert (state.status, agents(state)) == ("unreviewed", ["retrieve", "solo"])
    assert state.totals()["model_calls"] == 1


def test_writer_gets_findings_but_not_the_raw_evidence(flow):
    workflow, llm = flow(RESEARCH, GOOD)
    state = workflow.run("t", "q?", "multi", EVIDENCE)
    assert (state.status, agents(state)) == ("unreviewed", ["retrieve", "research", "write"])
    assert "Launched in 2019. [E1]" in llm.prompts[1][1]
    assert "<evidence" not in llm.prompts[1][1]


def test_approval_without_revision(flow):
    workflow, _ = flow(RESEARCH, GOOD, OK)
    state = workflow.run("t", "q?", evidence=EVIDENCE)
    assert (state.status, state.revision_count) == ("approved", 0)


def test_review_sends_the_draft_back_once_and_then_approves(flow):
    workflow, llm = flow(RESEARCH, BAD, {"issues": [issue(2)]}, GOOD, OK)
    state = workflow.run("t", "q?", evidence=EVIDENCE)
    assert (state.status, state.revision_count, len(state.drafts)) == ("approved", 1, 2)
    assert "Statement 2: unsupported. fix it" in llm.prompts[3][1]
    assert state.final == state.drafts[1]


def test_revisions_are_limited_and_unresolved_statements_withheld(flow):
    objection = {"issues": [issue(2)]}
    workflow, llm = flow(RESEARCH, *[BAD, objection] * 3)
    state = workflow.run("t", "q?", evidence=EVIDENCE)
    assert (state.status, state.revision_count) == ("revision_limit", 2)
    assert [s.text for s in state.withheld] == ["It is very popular."]
    assert [s.text for s in state.final.statements] == ["It launched in 2019."]
    assert llm.script == []


def test_nothing_is_published_if_every_statement_is_withheld(flow):
    workflow, _ = flow(RESEARCH, BAD, {"issues": [issue(1), issue(2)]}, max_revisions=0)
    state = workflow.run("t", "q?", evidence=EVIDENCE)
    assert (state.status, state.final, len(state.withheld)) == ("failed", None, 2)


def test_code_checks_override_an_approving_reviewer(flow):
    invented = draft(("It launched in 2021.", ["E1"]), ("It has staff.", ["E9"]))
    workflow, _ = flow(RESEARCH, invented, OK, GOOD, OK)
    state = workflow.run("t", "q?", evidence=EVIDENCE)
    assert [(i.statement, i.problem, i.source) for i in state.reviews[0].issues] == [
        (1, "unsupported", "check"),
        (2, "wrong_citation", "check"),
    ]
    assert state.status == "approved"


def test_issues_about_missing_statements_are_ignored(flow):
    workflow, _ = flow(RESEARCH, GOOD, {"issues": [issue(9)]})
    assert workflow.run("t", "q?", evidence=EVIDENCE).status == "approved"


def test_findings_with_invented_evidence_are_dropped(flow):
    invented = {"claim": "Secret.", "evidence_ids": ["E7"]}
    research = {"findings": [*RESEARCH["findings"], invented], "unresolved": []}
    workflow, llm = flow(research, GOOD)
    workflow.run("t", "q?", "multi", EVIDENCE)
    assert "Secret" not in llm.prompts[1][1]


def test_a_question_without_an_answer_yields_only_unresolved_parts(flow):
    workflow, _ = flow(draft(unresolved=("revenue",)))
    state = workflow.run("t", "q?", "single", EVIDENCE)
    assert (state.status, state.final.unresolved) == ("no_answer", ["revenue"])


def test_malformed_output_is_repaired_once(flow):
    workflow, llm = flow("Sure! Here you go", GOOD)
    state = workflow.run("t", "q?", "single", EVIDENCE)
    assert (state.status, state.totals()["model_calls"]) == ("unreviewed", 2)
    assert "rejected: no JSON object found" in llm.prompts[1][1]


@pytest.mark.parametrize(
    ("script", "status", "texts"),
    [
        (["no", "no"], "failed", None),
        ([RESEARCH, LLMError("down")], "incomplete", ["Launched in 2019.", "Has 35 employees."]),
        ([RESEARCH, GOOD, LLMError("down")], "incomplete", [s["text"] for s in GOOD["statements"]]),
        ([{"findings": [], "unresolved": []}], "failed", None),
    ],
)
def test_failures_end_with_an_honest_status_and_partial_work(flow, script, status, texts):
    workflow, _ = flow(*script)
    state = workflow.run("t", "q?", evidence=EVIDENCE)
    assert state.status == status
    assert state.error
    assert (state.final and [s.text for s in state.final.statements]) == texts


def test_model_calls_are_limited(flow):
    workflow, _ = flow(RESEARCH, GOOD, max_model_calls=2)
    state = workflow.run("t", "q?", evidence=EVIDENCE)
    assert state.status == "incomplete"
    assert "BudgetExceeded" in state.error


def test_deadline_is_checked_before_each_step(flow):
    ticks = itertools.count(step=10)
    workflow, _ = flow(RESEARCH, GOOD, OK, clock=lambda: float(next(ticks)), deadline_s=45)
    state = workflow.run("t", "q?", evidence=EVIDENCE)
    assert "DeadlineExceeded" in state.error
    assert state.status == "incomplete"


def test_resume_continues_after_a_crash_without_repeating_work(flow, settings):
    path = str(settings.checkpoint_db)
    with SqliteSaver.from_conn_string(path) as saver:
        workflow, _ = flow(RESEARCH, KeyboardInterrupt(), checkpointer=saver)
        with pytest.raises(KeyboardInterrupt):
            workflow.run("t", "q?", evidence=EVIDENCE)
    with SqliteSaver.from_conn_string(path) as saver:  # a new process
        workflow, llm = flow(GOOD, OK, checkpointer=saver)
        assert workflow.get("t").status == "running"
        state = workflow.resume("t")
        assert (state.status, len(llm.prompts)) == ("approved", 2)
        assert agents(state) == ["retrieve", "research", "write", "review"]
        assert workflow.resume("t") == state  # finished tasks are returned as they are
        with pytest.raises(ValueError, match="already exists"):
            workflow.run("t", "other?")
        with pytest.raises(KeyError):
            workflow.resume("unknown")


def test_downtime_does_not_count_against_the_deadline(flow):
    now = [0.0]
    saver = InMemorySaver()
    workflow, _ = flow(RESEARCH, KeyboardInterrupt(), checkpointer=saver, clock=lambda: now[0])
    with pytest.raises(KeyboardInterrupt):
        workflow.run("t", "q?", evidence=EVIDENCE)
    now[0] = 1e6
    workflow, _ = flow(GOOD, OK, checkpointer=saver, clock=lambda: now[0])
    assert workflow.resume("t").status == "approved"


def test_planning_searches_the_question_and_the_planned_queries(flow):
    plan = {"queries": ["standard plan price"]}
    workflow, _ = flow(plan, draft(("The Standard plan costs 40 euros.", ["E1"])), passages=3)
    state = workflow.run("t", "When was the ledger launched?", "single")
    assert state.queries == ["When was the ledger launched?", "standard plan price"]
    assert "launched on 3 March 2019" in state.evidence[0].text
    assert "40 euros" in state.evidence[1].text


def test_no_matching_document_fails_without_writing(flow):
    workflow, llm = flow({"queries": ["zebra"]})
    state = workflow.run("t", "xylophone?", "single")
    assert state.status == "failed"
    assert len(llm.prompts) == 1


def test_empty_question_is_rejected(flow):
    with pytest.raises(ValueError, match="empty"):
        flow()[0].run("t", "  ")


def test_objections_survive_a_failure_in_the_revision(flow):
    """Review finding 4: a failed or late revision must not publish what the reviewer rejected."""
    workflow, _ = flow(RESEARCH, BAD, {"issues": [issue(2)]}, LLMError("timeout"))
    state = workflow.run("t", "q?", evidence=EVIDENCE)
    assert state.status == "incomplete"
    assert [s.text for s in state.final.statements] == ["It launched in 2019."]
    assert [s.text for s in state.withheld] == ["It is very popular."]


def test_an_empty_briefing_is_not_approved(flow):
    """Review finding 5: removing every statement is not an approved answer."""
    empty = draft(unresolved=("everything",))
    workflow, _ = flow(RESEARCH, BAD, {"issues": [issue(1), issue(2)]}, empty, OK)
    assert workflow.run("t", "q?", evidence=EVIDENCE).status == "no_answer"


def test_invented_citations_are_withheld_at_the_limit(flow):
    """Review finding 6."""
    invented = draft(("It launched in 2019.", ["E1"]), ("It has staff.", ["E9"]))
    workflow, _ = flow(RESEARCH, *[invented, OK] * 3)
    state = workflow.run("t", "q?", evidence=EVIDENCE)
    assert (state.status, [s.text for s in state.withheld]) == ("revision_limit", ["It has staff."])


@pytest.mark.parametrize("text", ["It launched in 2019 (E1).", "It launched on 2019-03-03."])
def test_figure_check_ignores_evidence_ids_and_leading_zeros(text):
    from briefing.schema import Draft, Evidence
    from briefing.workflow import check_draft

    evidence = [Evidence(evidence_id="E1", doc_id="a", title="t", url="",
                         text="It launched on 3 March 2019.")]  # fmt: skip
    assert check_draft(Draft.model_validate(draft((text, ["E1"]))), evidence) == []
