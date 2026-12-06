"""Command line: ``research-briefing run "..."``, ``resume <id>`` and ``serve``."""

from __future__ import annotations

import argparse
import sys
import uuid

from briefing.config import Settings
from briefing.schema import State
from briefing.workflow import Workflow


def render(state: State) -> str:
    lines = [f"Status: {state.status}" + (f" ({state.error})" if state.error else ""), ""]
    if state.final:
        lines += [f"- {s.text} [{', '.join(s.citations)}]" for s in state.final.statements]
        lines += [f"- Not answered by the documents: {u}" for u in state.final.unresolved]
        cited = {c for s in state.final.statements for c in s.citations}
        lines += ["", "Sources:"]
        lines += [f"{e.evidence_id}: {e.title} {e.url}" for e in state.evidence
                  if e.evidence_id in cited]  # fmt: skip
    if state.withheld:
        lines += ["", "Withheld because the reviewer's objections were not resolved:"]
        lines += [f"- {s.text}" for s in state.withheld]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="research-briefing")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="write one briefing")
    run.add_argument("question")
    run.add_argument("--mode", choices=["single", "multi", "multi_review"], default="multi_review")
    resume = commands.add_parser("resume", help="continue an interrupted briefing")
    resume.add_argument("task_id")
    serve = commands.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("briefing.api:create_app", factory=True, host=args.host, port=args.port)
        return 0
    try:
        workflow = Workflow.from_settings(Settings())
        if args.command == "resume":
            state = workflow.resume(args.task_id)
        else:
            task_id = uuid.uuid4().hex
            print(f"task {task_id}", file=sys.stderr)
            for state in workflow.stream(task_id, args.question, args.mode):
                if state.trace and state.status == "running":
                    step = state.trace[-1]
                    note = step.error or step.summary
                    print(f"{step.agent}: {note} ({step.duration_s:.1f}s)", file=sys.stderr)
    except KeyError as exc:
        print(f"error: unknown task {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(render(state))
    return 0 if state.status in ("approved", "unreviewed", "revision_limit") else 1
