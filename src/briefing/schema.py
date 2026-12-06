"""Typed handoffs. Agents exchange these objects, never free text."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Mode = Literal["single", "multi", "multi_review"]
Status = Literal[
    "running",
    "approved",  # the reviewer found no remaining issue
    "unreviewed",  # this mode has no reviewer
    "revision_limit",  # issues remained after the last allowed revision
    "incomplete",  # a step failed after some work was done; partial output is returned
    "no_answer",  # the briefing ended with no statements, only unresolved parts
    "failed",  # nothing usable was produced
]
COMPLETED = ("approved", "unreviewed", "revision_limit")
Problem = Literal["unsupported", "contradicted", "wrong_citation", "missing_information"]


class ModelOutput(BaseModel):
    """Parsed from a language model, so unknown keys are dropped rather than trusted."""

    model_config = ConfigDict(extra="ignore")


class Evidence(BaseModel):
    evidence_id: str
    doc_id: str
    title: str
    url: str
    text: str


class SearchPlan(ModelOutput):
    queries: list[str] = Field(min_length=1, max_length=6)


class Finding(ModelOutput):
    claim: str
    evidence_ids: list[str]


class Research(ModelOutput):
    """Research agent to writer."""

    findings: list[Finding]
    unresolved: list[str] = Field(default_factory=list)


class Statement(ModelOutput):
    text: str
    citations: list[str]


class Draft(ModelOutput):
    """Writer to reviewer."""

    statements: list[Statement]
    unresolved: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _says_something(self) -> Draft:
        if not self.statements and not self.unresolved:
            raise ValueError("a draft needs statements, or unresolved parts if nothing is known")
        return self


class Issue(ModelOutput):
    statement: int = Field(description="1-based position in the draft; 0 for the whole draft")
    problem: Problem
    instruction: str
    source: Literal["model", "check"] = "model"


class Review(ModelOutput):
    """Reviewer to writer."""

    issues: list[Issue]


class Step(BaseModel):
    """One entry of the execution trace."""

    agent: str
    summary: str
    started_s: float
    duration_s: float
    model_calls: int
    input_tokens: int
    output_tokens: int
    error: str | None = None


class State(BaseModel):
    """The complete workflow state. It is checkpointed after every step."""

    task_id: str
    question: str
    mode: Mode
    started_at: float
    queries: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    research: Research | None = None
    drafts: list[Draft] = Field(default_factory=list)
    reviews: list[Review] = Field(default_factory=list)
    revision_count: int = 0
    trace: list[Step] = Field(default_factory=list)
    error: str | None = None
    status: Status = "running"
    final: Draft | None = None
    withheld: list[Statement] = Field(default_factory=list)

    def totals(self) -> dict[str, float]:
        return {
            "model_calls": sum(s.model_calls for s in self.trace),
            "input_tokens": sum(s.input_tokens for s in self.trace),
            "output_tokens": sum(s.output_tokens for s in self.trace),
            "duration_s": sum(s.duration_s for s in self.trace),
        }


def output_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema in the strict form that structured-output APIs accept."""

    def tighten(node: Any) -> Any:
        if isinstance(node, list):
            return [tighten(n) for n in node]
        if not isinstance(node, dict):
            return node
        unsupported = ("default", "minItems", "maxItems", "title")
        out = {
            k: {name: tighten(v) for name, v in value.items()}
            if k in ("properties", "$defs")
            else tighten(value)
            for k, value in node.items()
            if k not in unsupported
        }
        if out.get("type") == "object":
            out["properties"].pop("source", None)  # set by code, never by a model
            out["additionalProperties"] = False
            out["required"] = list(out["properties"])
        return out

    result: dict[str, Any] = tighten(model.model_json_schema())
    return result
