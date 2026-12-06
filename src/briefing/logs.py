"""JSON logs of workflow steps. Questions, evidence and drafts are never logged."""

from __future__ import annotations

import json
import logging


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        payload |= {k: getattr(record, k) for k in ("task", "step") if hasattr(record, k)}
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("briefing")
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False
