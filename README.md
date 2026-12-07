# Multi-Agent Research System

A LangGraph workflow in which a research agent, a writer and a reviewer turn a question and a set of documents into a short cited briefing. It is measured against two simpler arms with the same model, the same evidence and the same briefing rules: a single agent, and research + writer without the reviewer.

**Result, stated plainly:** with a local 8B model, the single agent was best. Adding agents cost 2 to 6 times the calls and 5 to 8 times the time. The reviewer made the briefings worse: it objected to statements that an independent audit found supported, so the revision loop ran to its limit and most content was withheld.

## Problem

"Researcher, writer, reviewer" pipelines are a common pattern, usually justified by intuition. This project measures whether the extra agents improve factual quality, holding everything else constant, and reports the cost.

## Key contributions

- **A LangGraph workflow with typed handoffs** (`Research`, `Draft`, `Review`) and orchestration in code. Limits are enforced around every step: deadline, call budget, at most 2 revisions, one repair call for malformed JSON, retries. There are explicit `failed`, `incomplete` and `no_answer` states, SQLite checkpoints with resume after a crash, and a per-step trace.
- **A controlled three-arm comparison** on 12 tasks: identical evidence packs, shared briefing rules, the same model at temperature 0.
- **Two kinds of scoring.** Key-point coverage uses patterns tested against accepted and rejected paraphrases. A blind audit of every published and withheld statement is labelled as a model-judge assessment.
- **An independent review before the experiment.** It found 12 problems that would have biased the comparison. All were fixed before any model call; see "Engineering decisions".

## Architecture

```mermaid
flowchart LR
    S([question]) --> R[retrieve: planned searches, BM25 evidence pack]
    R -->|single| SOLO[single agent]
    R -->|multi arms| RES[research agent: findings + evidence ids]
    RES --> W[writer: statements + citations]
    W -->|multi| F[finish]
    W -->|multi_review| REV[reviewer + code checks]
    REV -->|issues, revisions left| W
    REV -->|no issues or limit| F
    SOLO --> F
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Technology and why

| Choice | Why |
|---|---|
| LangGraph | Explicit state graph, conditional edges, checkpointing with `SqliteSaver`; routing stays in code |
| Pydantic handoffs | Agents exchange validated objects, never free text; strict JSON schemas for providers that enforce them |
| Own BM25 over handbook passages | Transparent and deterministic retrieval, so arms differ only in generation |
| FastAPI, Streamlit | Background briefings with polling and resume; a UI for the trace, drafts and reviews |
| Llama 3.1 8B Instruct, 4-bit MLX, local | No API cost; the result applies to this model only |

## Install

```bash
uv sync --all-extras
make corpus      # downloads 24 pages of the public GitLab handbook at a pinned commit and verifies checksums
```

The handbook pages are not redistributed, because their license is worded for software. `data/corpus.lock.json` pins every page by SHA-256.

## Configuration

`BRIEFING_*` variables (see `.env.example`): provider, model and base URL (no model id is hard-coded); `BRIEFING_MAX_REVISIONS` (≤ 2), `BRIEFING_MAX_MODEL_CALLS`, `BRIEFING_DEADLINE_S`, `BRIEFING_MAX_TOKENS`, `BRIEFING_REQUEST_TIMEOUT_S`, `BRIEFING_MAX_RETRIES`, `BRIEFING_PASSAGES`. With `BRIEFING_LLM_PROVIDER=mock` everything runs without a model; the mock copies sentences and is not a model. The Anthropic adapter is tested with a stubbed client only.

## Quick start and demo

```bash
make check                                    # 59 tests, 98% coverage, uses a fictional fixture corpus
uv run research-briefing run "Summarise GitLab's sick time policy." --mode multi_review
uv run research-briefing resume <task id>     # continue after an interruption
make serve                                    # API: POST /briefings, GET /briefings/{id}, POST /briefings/{id}/resume
make ui                                       # timeline, research findings, drafts, reviews, final briefing, sources
```

![Reviewer mode with the real model: three statements published, two withheld after two revisions](assets/ui.png)

A real run of the default question in reviewer mode. The reviewer withheld "JiHu will set up their own terms of service", which the handbook states almost word for word. The "Drafts and reviews" tab shows each draft and the reviewer's issues:

![Drafts and reviews tab](assets/ui_reviews.png)

## Evaluation methodology

- **Tasks:** 12 questions over 24 handbook pages, each with 3 to 5 key points. Each key point has a verbatim source quote, patterns, and paraphrases that the patterns must accept or reject. Two tasks contain a part the documents cannot answer. The tasks are frozen with a checksum and validated against the pages (`make validate`).
- **Arms:** single agent (1 call plus repairs), research + writer, research + writer + reviewer (at most 2 revisions). Searches are planned once per task, and every arm gets the same 8 passages. The order of arms rotates across tasks.
- **Model:** `llama-3.1-8b-instruct-4bit`, temperature 0, one run per task and arm, deadline 1,800 s, 1,500 output tokens.
- **Deterministic metrics:** key-point coverage (partial or failed output scores zero in every arm), completion, citation existence, revisions, calls, tokens, time.
- **Model-judge metric:** a blind audit of all 131 distinct statements (published and withheld) by a separate Claude model. It saw only the statement, its citations and the evidence pack, not the arm and not whether the statement was withheld. Six labels were checked by hand and all six agreed with the evidence.
- **Cost:** local model, so no API cost. Token counts are reported for pricing.

`make evaluate` runs the comparison (about 140 calls); `make report` recomputes everything from `evaluation/results/runs.jsonl` and `audit_labels.jsonl`.

## Results

Real model, 12 tasks, one run each (`evaluation/results/summary.json`):

| | Single agent | Research + writer | + reviewer |
|---|---|---|---|
| Completed (of 12) | 11 | 11 | 8 |
| Key-point coverage, final briefing | **0.59** | 0.45 | 0.16 |
| Coverage of the first draft | 0.59 | 0.45 | 0.45 |
| Ceiling: key points present in the evidence | 0.77 | 0.77 | 0.77 |
| Statements published | 70 | 73 | 20 |
| Statements withheld by the reviewer | — | — | 45 |
| Audit: unsupported or contradicted (model judge) | 1 | 2 | 1 |
| Audit: partly supported (model judge) | 6 | 3 | 0 |
| Audit: citation does not support the claim (model judge) | 3 | 3 | 1 |
| Reported the unanswerable part (of 2) | 2 | 1 | 0 |
| Mean model calls | 1.25 | 2.83 | 7.42 |
| Mean input / output tokens | 1,805 / 774 | 3,129 / 2,101 | 11,814 / 3,415 |
| Median time | 16 s | 85 s | 129 s |

Per task, coverage of the reviewer arm was lower than the single agent's on 10 of 12 tasks and higher on 1 (exact sign test, p = 0.012). Research + writer was lower on 7 and higher on 2 (p = 0.18).

**What happened.** The reviewer flagged 172 issues in 31 reviews, 109 of them "unsupported". The blind audit read 44 of the 45 statements it withheld and judged 43 of them supported or partly supported. Its instructions were vague ("Check the release dates"), so the writer could not act on them, and 8 of 12 tasks ended at the revision limit. With this model, the reviewer is a noisy filter. It removed one wrong statement and about forty correct ones.

**What it did not show.** The reviewer did lower the share of published statements with any problem: 1 of 20, against 7 of 70 for the single agent. With a reviewer that can tell supported from unsupported, that is the benefit the design aims for. Nothing here shows whether a larger model achieves it. Of the reviewer arm's four failures, two were the 8B model returning invalid JSON twice in a row, which also happened once in each of the other arms. In the other two (r03, r12), every statement was withheld.

## Engineering decisions

See [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md).

**Problems found before the experiment.** An independent review of the finished code found that:

- Several key-point patterns scored wrong answers as correct. One, "The vision is reviewed every 10 years", was credited as the 10-year vision horizon, the exact mix-up the task tests. Others rejected correct paraphrases.
- When the writer failed, the multi-agent arms were still scored on their research notes, while the single agent scored zero.
- Statements the reviewer had rejected were published if a later step failed or the deadline passed.
- A briefing with no statements counted as "approved".
- Invented citations survived the revision limit.

Each of these was fixed, and each pattern is now tested against paraphrases it must accept or reject. The experiment ran only after that.

## Known failures

- The reviewer's false objections (above).
- Invalid JSON from the 8B model: 1 failure in each of the first two arms, and 2 in the reviewer arm.
- r12 (JiHu): the reviewer arm withheld every statement and reported nothing.
- The model rarely reported unanswerable parts unless it wrote alone.

## Security

Documents are untrusted: evidence is escaped inside `<evidence>` tags, every prompt says to ignore instructions in it, and only the first JSON object of a reply is parsed. The UI renders model and document text as escaped text. Logs contain step metadata only. E-mail addresses copied from the handbook are redacted from stored results.

## Limitations

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Future work

- The same comparison with a stronger reviewer model, and with a reviewer that must quote the passage it disagrees with.
- Several runs per arm at non-zero temperature, to measure variance.
- Structured outputs on servers that enforce JSON schemas, to remove format failures.

## References

- LangGraph, https://github.com/langchain-ai/langgraph
- GitLab Handbook, https://handbook.gitlab.com (pages fetched at a pinned commit, not redistributed)
- Madaan et al., *Self-Refine: Iterative Refinement with Self-Feedback*, 2023
- Huang et al., *Large Language Models Cannot Self-Correct Reasoning Yet*, ICLR 2024

## License

MIT for the code. Handbook content belongs to GitLab and is not included.
