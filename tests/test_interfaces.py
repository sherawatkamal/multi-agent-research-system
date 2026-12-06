"""The HTTP API and command line, end to end with the mock provider."""

import json
import logging
import threading
import time

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from briefing.api import create_app
from briefing.cli import main
from briefing.logs import JsonFormatter
from briefing.workflow import Workflow
from conftest import CORPUS, EVIDENCE, GOOD, RESEARCH

QUESTION = {"question": "When was the ledger launched?"}


def wait(client, task_id):
    for _ in range(200):
        body = client.get(f"/briefings/{task_id}").json()
        if not body["active"]:
            return body["state"]
        time.sleep(0.02)
    raise AssertionError("the briefing did not finish")


@pytest.mark.parametrize(
    ("mode", "status"),
    [("single", "unreviewed"), ("multi", "unreviewed"), ("multi_review", "approved")],
)
def test_briefing_over_http(settings, mode, status):
    with TestClient(create_app(Workflow.from_settings(settings))) as client:
        assert client.get("/health").json() == {"status": "ok", "model": "mock-extractive"}
        started = client.post("/briefings", json=QUESTION | {"mode": mode})
        assert started.status_code == 202
        state = wait(client, started.json()["task_id"])
        assert state["status"] == status
        assert "2019" in json.dumps(state["final"])
        again = client.post(f"/briefings/{state['task_id']}/resume")
        assert again.status_code == 409


def test_invalid_requests(settings):
    with TestClient(create_app(Workflow.from_settings(settings))) as client:
        for body in ({"question": ""}, {"question": " " * 9}, QUESTION | {"mode": "x"}):
            assert client.post("/briefings", json=body).status_code == 422
        assert client.get("/briefings/none").status_code == 404
        assert client.post("/briefings/none/resume").status_code == 404


def test_interrupted_briefing_is_resumed_over_http(flow):
    saver = InMemorySaver()
    workflow, _ = flow(RESEARCH, KeyboardInterrupt(), checkpointer=saver)
    with pytest.raises(KeyboardInterrupt):
        workflow.run("t", "q?", evidence=EVIDENCE)
    workflow, _ = flow(GOOD, {"issues": []}, checkpointer=saver)
    with TestClient(create_app(workflow)) as client:
        body = client.get("/briefings/t").json()
        assert (body["active"], body["state"]["status"]) == (False, "running")
        assert client.post("/briefings/t/resume").status_code == 202
        assert wait(client, "t")["status"] == "approved"


def test_queue_is_bounded(settings, monkeypatch):
    workflow = Workflow.from_settings(settings)
    release = threading.Event()
    monkeypatch.setattr(workflow, "run", lambda *a: release.wait(10))
    with TestClient(create_app(workflow)) as client:
        codes = [client.post("/briefings", json=QUESTION).status_code for _ in range(11)]
        release.set()
    assert codes == [202] * 10 + [429]


@pytest.fixture
def environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BRIEFING_CORPUS_DIR", str(CORPUS))
    monkeypatch.setenv("BRIEFING_LOCK_FILE", "null")
    monkeypatch.setenv("BRIEFING_LLM_PROVIDER", "mock")


def test_cli(environment, monkeypatch, capsys):
    import briefing.cli

    settings = briefing.cli.Settings(lock_file=None)
    monkeypatch.setattr(briefing.cli, "Settings", lambda: settings)
    assert main(["run", QUESTION["question"]]) == 0
    output = capsys.readouterr()
    assert "Status: approved" in output.out
    task_id = output.err.split()[1]
    assert main(["resume", task_id]) == 0
    assert main(["resume", "unknown"]) == 2
    assert main(["run", " "]) == 2
    assert main(["run", "xylophone"]) == 1


def test_logs_hold_step_metadata_only(settings, caplog):
    with caplog.at_level(logging.INFO, logger="briefing"):
        logging.getLogger("briefing").propagate = True
        Workflow.from_settings(settings).run("t", "When was the ledger launched?", "single")
    lines = [JsonFormatter().format(r) for r in caplog.records]
    assert json.loads(lines[-1])["step"]["agent"] == "solo"
    assert "ledger" not in " ".join(lines).lower()
