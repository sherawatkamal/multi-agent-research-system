# Specification

**Target user.** An analyst who needs a short, cited briefing from a document collection, and an engineer deciding whether a multi-agent workflow is worth its cost.

**Problem.** Multi-agent "researcher, writer, reviewer" designs are popular, but whether the extra calls improve factual quality is rarely measured against a single agent with the same model and evidence.

## Functional requirements

1. A LangGraph workflow with a research agent, a writer and a reviewer, coordinated by code, exchanging typed objects.
2. At most two revisions. Timeouts, retries, a call budget, a deadline, and explicit failed and incomplete states.
3. Checkpoints after every step, and resume after a crash.
4. An execution trace with time, calls and tokens per step.
5. A single-agent baseline and a multi-agent variant without a reviewer, using the same model, evidence and briefing rules.
6. API, command line and UI showing the timeline, intermediate artifacts, reviewer findings, revisions, the final report and citations.

## Acceptance criteria

- At least 10 tasks (12 are used) run in all three arms with identical evidence.
- Metrics: key-point coverage, unsupported claims, citation correctness, completion, revision frequency, time, tokens and cost.
- Results reported as measured, including when the single agent does as well or better.

## Risks

| Risk | Mitigation |
|---|---|
| Arms differ in more than structure | Shared evidence packs, shared briefing rules, same model and temperature |
| Pattern scoring misjudges paraphrases | Accept and reject paraphrase suites per key point; blind claim audit |
| Failures favour one arm | Partial output scores zero in every arm |
| Prompt injection in documents | Evidence escaped and marked as data in every prompt |
