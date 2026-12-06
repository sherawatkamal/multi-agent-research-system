"""Write every final statement for a blind audit: shuffled, without task or arm.

Usage: export_audit.py OUTPUT_DIR. The files contain handbook text, so keep them out of the
repository. Labels are stored in evaluation/results/audit_labels.jsonl by statement key.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

from common import RUNS, library, read_jsonl

from briefing.schema import State


def statement_key(question: str, text: str, citations: list[str]) -> str:
    """Identical statements from different arms share a key, so they get the same label."""
    content = json.dumps([question, " ".join(text.split()), sorted(citations)])
    return hashlib.sha256(content.encode()).hexdigest()[:12]


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    documents = library()
    packs = {}
    items = {}
    for record in read_jsonl(RUNS):
        searches = json.loads((RUNS.parent / "searches.json").read_text())[record["task_id"]]
        evidence = documents.evidence_pack(searches, record["limits"]["passages"])
        ids = [(e["evidence_id"], e["doc_id"]) for e in record["evidence"]]
        if ids != [(e.evidence_id, e.doc_id) for e in evidence]:
            raise SystemExit("the evidence differs from the recorded run")
        for item in evidence:
            packs.setdefault(record["task_id"], {})[item.evidence_id] = f"{item.title}\n{item.text}"
        state = State.model_validate(
            {**record, "evidence": [e.model_dump() for e in evidence]}, extra="ignore"
        )
        published = state.final.statements if state.final else []
        # Withheld statements are audited too, to measure whether the reviewer was right.
        for s in [*published, *state.withheld]:
            key = statement_key(state.question, s.text, s.citations)
            items[key] = {
                "key": key,
                "evidence_pack": record["task_id"],
                "statement": s.text,
                "citations": s.citations,
            }
    order = sorted(items.values(), key=lambda i: i["key"])
    random.Random(0).shuffle(order)  # noqa: S311
    order.sort(key=lambda i: i["evidence_pack"])
    (out / "statements.jsonl").write_text("".join(json.dumps(i) + "\n" for i in order))
    (out / "evidence.json").write_text(json.dumps(packs, indent=1))
    print(f"{len(order)} distinct statements")
    return 0


if __name__ == "__main__":
    sys.exit(main())
