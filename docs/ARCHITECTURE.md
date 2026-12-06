# Architecture

```mermaid
flowchart LR
    S([start]) --> R[retrieve: plan searches, BM25 evidence pack]
    R -->|single| SOLO[solo agent]
    R -->|multi, multi_review| RES[research agent: findings with evidence ids]
    RES --> W[writer: statements with citations]
    W -->|multi| F[finish]
    W -->|multi_review| REV[reviewer + code checks]
    REV -->|issues and revisions left| W
    REV -->|no issues or limit reached| F
    SOLO --> F
    F --> E([end])
```

| Module | Responsibility |
|---|---|
| `schema.py` | Typed handoffs (`Research`, `Draft`, `Review`, `Issue`), the checkpointed `State`, statuses, strict output schemas |
| `workflow.py` | Graph, routing, limits (deadline, call budget, revision limit), repair call for malformed JSON, code checks, final status and withholding |
| `prompts.py` | Shared briefing rules; evidence and handoff rendering with escaping |
| `retrieval.py` | Passages split by heading; own BM25; round-robin evidence packs across queries |
| `llm.py` | OpenAI-compatible, Anthropic and mock providers |
| `api.py`, `cli.py`, `app/streamlit_app.py` | Background jobs with polling and resume; command line; UI |

## Orchestration rules (code, not model)

- Every node runs inside a guard that checks the deadline first, counts calls and tokens, and turns provider failures into state instead of exceptions.
- A malformed reply gets one repair call with the parse error; then the step fails.
- The reviewer's issues are merged with deterministic checks: every citation must exist, and every figure must occur in the cited evidence.
- Routing after review: revise while issues remain and fewer than `max_revisions` revisions were made.
- Finish: unresolved model objections ("unsupported", "contradicted") and invented citations in the last reviewed draft are withheld from the published briefing, even if a later step failed.

## Statuses

`approved` (reviewer found nothing), `unreviewed` (arm without reviewer), `revision_limit`, `no_answer` (no statements, only unresolved parts), `incomplete` (a step failed after some work), `failed`.
