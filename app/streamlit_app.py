"""Demonstration interface: ``streamlit run app/streamlit_app.py``."""

from __future__ import annotations

import re
import uuid

import streamlit as st

from briefing.config import Settings
from briefing.schema import Draft, Evidence, State
from briefing.workflow import Workflow

MODES = {
    "multi_review": "Research, writer and reviewer",
    "multi": "Research and writer",
    "single": "Single agent",
}
STATUS = {
    "approved": "The reviewer found no remaining issue. That is a model's judgement, not proof.",
    "unreviewed": "This mode has no reviewer.",
    "revision_limit": "Issues remained after the last allowed revision.",
    "incomplete": "A step failed. This is partial output.",
    "failed": "Nothing usable was produced.",
}

st.set_page_config(page_title="Research Briefing Workflow", layout="wide")


@st.cache_resource(show_spinner="Loading documents")
def load() -> Workflow:
    return Workflow.from_settings(Settings())


def plain(text: str) -> str:
    """Model and document text must not become links, images or formatting."""
    return re.sub(r"([\\`*_{}\[\]()#+!|<>~$:-])", r"\\\1", " ".join(text.split()))


def show_draft(draft: Draft, evidence: dict[str, Evidence], link: bool = False) -> None:
    for number, statement in enumerate(draft.statements, start=1):
        marks = " ".join(
            f"[{c}]({evidence[c].url})" if link and c in evidence and evidence[c].url else plain(c)
            for c in statement.citations
        )
        st.markdown(f"{number}. {plain(statement.text)} {marks}")
    for item in draft.unresolved:
        st.markdown(f"- Not answered by the documents: {plain(item)}")


def show(state: State) -> None:
    evidence = {e.evidence_id: e for e in state.evidence}
    totals = state.totals()
    for column, (label, value) in zip(
        st.columns(5),
        [
            ("Status", state.status.replace("_", " ")),
            ("Revisions", state.revision_count),
            ("Model calls", int(totals["model_calls"])),
            ("Tokens", f"{int(totals['input_tokens'] + totals['output_tokens']):,}"),
            ("Time", f"{totals['duration_s']:.0f} s"),
        ],
        strict=True,
    ):
        column.metric(label, value)
    st.caption(STATUS.get(state.status, ""))
    if state.error:
        st.error(state.error)

    names = ["Final briefing", "Timeline", "Research", "Drafts and reviews", "Evidence"]
    final, timeline, research, drafts, sources = st.tabs(names)
    with final:
        if state.final:
            show_draft(state.final, evidence, link=True)
        if state.withheld:
            st.warning("Withheld because the reviewer's objections were not resolved:")
            for statement in state.withheld:
                st.markdown(f"- {plain(statement.text)}")
    with timeline:
        st.dataframe(
            [
                {
                    "agent": s.agent,
                    "result": s.error or s.summary,
                    "start (s)": round(s.started_s, 1),
                    "duration (s)": round(s.duration_s, 1),
                    "calls": s.model_calls,
                    "tokens in": s.input_tokens,
                    "tokens out": s.output_tokens,
                }
                for s in state.trace
            ],
            hide_index=True,
        )
    with research:
        if state.queries:
            st.caption("Searches: " + plain(" | ".join(state.queries)))
        if state.research:
            for finding in state.research.findings:
                st.markdown(f"- {plain(finding.claim)} {plain(', '.join(finding.evidence_ids))}")
            for item in state.research.unresolved:
                st.markdown(f"- Not answered: {plain(item)}")
        else:
            st.write("This mode has no research agent.")
    with drafts:
        for i, draft in enumerate(state.drafts):
            st.subheader("First draft" if i == 0 else f"Revision {i}")
            show_draft(draft, evidence)
            if i < len(state.reviews):
                issues = state.reviews[i].issues
                st.markdown("**Review:** " + (f"{len(issues)} issues" if issues else "no issues"))
                if issues:
                    st.dataframe([issue.model_dump() for issue in issues], hide_index=True)
    with sources:
        for item in state.evidence:
            with st.expander(f"{item.evidence_id}: {plain(item.title)}"):
                st.text(item.text)
                if item.url:
                    st.link_button("Open page", item.url)


workflow = load()
st.title("Research briefing workflow")
with st.sidebar:
    mode = st.radio("Workflow", list(MODES), format_func=MODES.__getitem__)
    st.caption(f"Model: {workflow.llm.model}")
    st.caption(f"At most {workflow.settings.max_revisions} revisions")
    if workflow.settings.llm_provider == "mock":
        st.warning("Mock provider: text is copied from the documents, not written by a model.")

question = st.text_area(
    "Question",
    "Report who owns JiHu, how GitLab reviews code that JiHu contributes, and JiHu's annual "
    "revenue.",
)
if st.button("Write briefing", type="primary", disabled=not question.strip()):
    with st.status("Working", expanded=True) as box:
        for state in workflow.stream(uuid.uuid4().hex, question, mode):
            if state.trace and state.status == "running":
                step = state.trace[-1]
                st.write(f"{step.agent}: {plain(step.error or step.summary)}")
        box.update(label="Finished", state="complete", expanded=False)
    st.session_state["result"] = state
if "result" in st.session_state:
    show(st.session_state["result"])
