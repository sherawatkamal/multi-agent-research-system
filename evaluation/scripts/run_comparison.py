"""Run every task in three arms with one model and identical evidence.

The searches are planned once per task and the passages are then given to all arms, so arms differ
only in how they turn evidence into a briefing. Finished runs are kept, so the script can be
restarted. Passage text is not stored, because the handbook is not redistributed here.
"""

from __future__ import annotations

import hashlib
import json
import re
import os
import sys

from common import ARMS, RESULTS, RUNS, TASKS, library, read_jsonl

from briefing.config import Settings
from briefing.llm import build_llm
from briefing.prompts import PLAN, question_block
from briefing.schema import SearchPlan, output_schema
from briefing.workflow import Workflow, parse_output

SEARCHES = RESULTS / "searches.json"


def main() -> int:
    settings = Settings()
    if settings.llm_provider == "mock" and not os.environ.get("EVAL_ALLOW_MOCK"):
        print("set BRIEFING_LLM_PROVIDER: results of the mock mean nothing", file=sys.stderr)
        return 2
    RESULTS.mkdir(exist_ok=True)
    llm = build_llm(settings)
    documents = library()
    workflow = Workflow(documents, llm, settings)
    searches = json.loads(SEARCHES.read_text()) if SEARCHES.exists() else {}
    done = {(r["task_id"], r["mode"]) for r in read_jsonl(RUNS)} if RUNS.exists() else set()
    dataset = hashlib.sha256(TASKS.read_bytes()).hexdigest()

    for number, task in enumerate(read_jsonl(TASKS)):
        if task["id"] not in searches:
            schema = output_schema(SearchPlan)
            reply = llm.complete(PLAN, question_block(task["question"]), schema)
            plan = parse_output(reply.text, SearchPlan)
            searches[task["id"]] = [task["question"], *plan.queries]
            SEARCHES.write_text(json.dumps(searches, indent=2) + "\n")
        evidence = documents.evidence_pack(searches[task["id"]], settings.passages)
        # Rotate the order so that no arm always runs first.
        for arm in ARMS[number % 3 :] + ARMS[: number % 3]:
            if (task["id"], arm) in done:
                continue
            state = workflow.run(f"{task['id']}-{arm}", task["question"], arm, evidence)
            record = state.model_dump(mode="json", exclude={"evidence": {"__all__": {"text"}}})
            record |= {
                "task_id": task["id"],
                "model": llm.model,
                "dataset_sha256": dataset,
                "limits": {
                    "passages": settings.passages,
                    "max_tokens": settings.max_tokens,
                    "max_revisions": settings.max_revisions,
                    "max_model_calls": settings.max_model_calls,
                },
            }
            # Addresses copied from the handbook are not kept in results.
            line = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", json.dumps(record))
            with RUNS.open("a") as file:
                file.write(line + "\n")
            print(task["id"], arm, state.status, state.totals(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
