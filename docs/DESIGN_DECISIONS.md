# Design decisions

**Code orchestrates; models fill typed slots.** Routing, limits and the decision to publish are deterministic. A model can produce a bad draft, but it cannot skip the reviewer or exceed the budget.

**Same evidence for every arm.** Searches are planned once per task and the resulting passages are given to all three arms. Otherwise retrieval differences would be credited to the agent structure.

**Shared briefing rules.** The single agent and the writer use the same instructions, so the arms differ only in what precedes the writing step.

**The writer sees findings, not raw evidence,** on its first draft. That is the point of a research step. When revising, it also gets the evidence, because the reviewer's objections refer to it.

**Code checks beside the reviewer.** Citation existence is checked deterministically. Figures are checked too, but a figure the check cannot find only becomes a revision instruction, since dates can be written in forms it does not recognise.

**Withhold, do not rewrite.** When objections remain after the last revision, the affected statements are removed and shown separately, instead of being silently published.

**Partial output scores zero.** An arm whose writer failed would otherwise get credit for research notes, which the single agent has no equivalent of.

**Checkpoint everything as JSON.** State is stored as plain JSON in SQLite, so checkpoints survive changes to the classes and can be inspected by hand.
