"""Check the task labels against the documents. Needs the downloaded corpus."""

from __future__ import annotations

import sys

from common import CORPUS, TASKS, matches, read_jsonl


def main() -> int:
    problems = []
    tasks = read_jsonl(TASKS)
    corpus = {p.stem: " ".join(p.read_text().split()) for p in CORPUS.glob("*.md")}
    for task in tasks:
        for point in task["key_points"]:
            name = f"{task['id']}: {point['fact']}"
            if " ".join(point["quote"].split()) not in corpus.get(point["doc_id"], ""):
                problems.append(f"{name}: quote not found")
            if not matches(point["patterns"], point["fact"]):
                problems.append(f"{name}: the patterns reject the fact itself")
            for text in point.get("accept", []):
                if not matches(point["patterns"], text):
                    problems.append(f"{name}: rejects the paraphrase {text!r}")
            for text in point.get("reject", []):
                if matches(point["patterns"], text):
                    problems.append(f"{name}: accepts the wrong statement {text!r}")
            if matches(point["patterns"], task["question"]):
                problems.append(f"{name}: repeating the question would count as an answer")
        if task["missing"]:
            for doc_id, text in corpus.items():
                if matches(task["missing"]["absent"], text):
                    problems.append(f"{task['id']}: {doc_id} may answer the unanswerable part")
    print("\n".join(problems) or f"{len(tasks)} tasks are consistent with the documents")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
