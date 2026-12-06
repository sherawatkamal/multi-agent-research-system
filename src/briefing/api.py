"""HTTP API. Briefings take minutes, so they run in the background and are polled.

Progress lives in the checkpoint database. After a restart, unfinished briefings are reported as
``active: false`` and can be resumed.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from briefing.config import Settings
from briefing.logs import configure_logging
from briefing.schema import Mode, State
from briefing.workflow import Workflow

logger = logging.getLogger(__name__)
MAX_WAITING = 10


class BriefingRequest(BaseModel):
    question: str = Field(min_length=5, max_length=1000, pattern=r"\S")
    mode: Mode = "multi_review"


class Accepted(BaseModel):
    task_id: str


class Progress(BaseModel):
    task_id: str
    active: bool = Field(description="queued or running in this process")
    state: State | None = Field(description="the last checkpoint; null while queued")


class Jobs:
    """One worker thread: a local model server handles one request at a time."""

    def __init__(self) -> None:
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.active: set[str] = set()
        self.lock = threading.Lock()

    def submit(self, task_id: str, work: Callable[[], object]) -> None:
        with self.lock:
            if task_id in self.active:
                raise HTTPException(409, "this briefing is already running")
            if len(self.active) >= MAX_WAITING:
                raise HTTPException(429, "too many briefings are waiting")
            self.active.add(task_id)

        def guarded() -> None:
            try:
                work()
            except Exception:
                logger.exception("briefing crashed", extra={"task": task_id})
            finally:
                with self.lock:
                    self.active.discard(task_id)

        self.pool.submit(guarded)


def create_app(workflow: Workflow | None = None) -> FastAPI:
    configure_logging()
    flow = workflow or Workflow.from_settings(Settings())
    jobs = Jobs()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        jobs.pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="Research briefing workflow", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": flow.llm.model}

    @app.post("/briefings", status_code=202)
    def start(request: BriefingRequest) -> Accepted:
        task_id = uuid.uuid4().hex
        jobs.submit(task_id, lambda: flow.run(task_id, request.question, request.mode))
        return Accepted(task_id=task_id)

    @app.get("/briefings/{task_id}")
    def read(task_id: str) -> Progress:
        # Read the flag first: a briefing that ends in between is then shown as finished.
        active = task_id in jobs.active
        state = flow.get(task_id)
        if state is None and not active:
            raise HTTPException(404, "unknown briefing")
        if state is not None and state.status != "running":
            active = False
        return Progress(task_id=task_id, active=active, state=state)

    @app.post("/briefings/{task_id}/resume", status_code=202)
    def resume(task_id: str) -> Accepted:
        state = flow.get(task_id)
        if state is None:
            raise HTTPException(404, "unknown briefing")
        if state.status != "running":
            raise HTTPException(409, "this briefing has already ended")
        jobs.submit(task_id, lambda: flow.resume(task_id))
        return Accepted(task_id=task_id)

    return app
