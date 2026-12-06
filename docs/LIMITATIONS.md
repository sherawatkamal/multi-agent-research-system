# Limitations

- **One model, one run per cell.** Llama 3.1 8B at temperature 0. With 12 tasks, only large differences are detectable. The reviewer arm's loss is large (10 of 12 tasks, p = 0.012); the difference between the single agent and research + writer is not significant.
- **The audit is a model judgement.** One Claude model labelled the statements; six labels were checked by hand. It is not a human expert assessment.
- **Pattern coverage.** Patterns pass their paraphrase tests, but an unseen correct wording can still be missed. The audit does not measure coverage.
- **Author-written tasks.** The tasks and key points were written by the author of the system. They were revised after the independent review, before any model run.
- **The reviewer's failure is model-specific.** A stronger model may review well. These results only show that this design, with this model, removes far more correct content than incorrect content.
- **Corpus.** 24 pages of one company handbook, not redistributed. Reproducing the results requires `make corpus`, which checks every page against its checksum.
- **The Anthropic adapter** is tested only with a stubbed client.
