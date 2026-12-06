"""Model providers behind one small interface, with usage accounting."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any, Protocol

import anthropic
import httpx
from pydantic import BaseModel

from briefing.config import Settings


class LLMError(RuntimeError):
    """The provider could not produce a response."""


class LLMRefusal(LLMError):
    """The provider declined the request."""


class BudgetExceeded(LLMError):
    """The model-call limit of this briefing was used up."""


class LLMResponse(BaseModel):
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    truncated: bool = False


class LLM(Protocol):
    model: str

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResponse: ...


class OpenAICompatibleLLM:
    """Works with servers exposing ``/chat/completions`` (MLX, Ollama, vLLM, hosted APIs)."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not settings.llm_model:
            raise ValueError("BRIEFING_LLM_MODEL is required for this provider")
        self.model = settings.llm_model
        self.settings = settings
        self.sleep = sleep
        key = settings.llm_api_key.get_secret_value()
        self.client = httpx.Client(
            base_url=settings.llm_base_url.rstrip("/") + "/",
            timeout=settings.request_timeout_s,
            headers={"Authorization": f"Bearer {key}"} if key else {},
            transport=transport,
        )

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self.settings.max_tokens,
            "temperature": 0,
        }
        started = time.perf_counter()
        data = self._post(body)
        try:
            choice = data["choices"][0]
            usage = data["usage"]
            return LLMResponse(
                text=choice["message"]["content"] or "",
                model=self.model,
                input_tokens=usage["prompt_tokens"],
                output_tokens=usage["completion_tokens"],
                latency_s=time.perf_counter() - started,
                truncated=choice.get("finish_reason") == "length",
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("provider returned an unexpected response shape") from exc

    def _post(self, body: dict[str, Any]) -> Any:
        for attempt in range(self.settings.max_retries + 1):
            last = attempt == self.settings.max_retries
            try:
                response = self.client.post("chat/completions", json=body)
            except httpx.TransportError as exc:
                if last:
                    raise LLMError(f"cannot reach model server: {type(exc).__name__}") from exc
            else:
                if response.is_success:
                    try:
                        return response.json()
                    except json.JSONDecodeError as exc:
                        raise LLMError("provider returned invalid JSON") from exc
                retryable = response.status_code == 429 or response.status_code >= 500
                if last or not retryable:
                    raise LLMError(f"provider returned HTTP {response.status_code}")
            self.sleep(min(2.0**attempt, 10))
        raise AssertionError("unreachable")


class AnthropicLLM:
    """Official SDK. Sampling parameters are omitted: current models reject them."""

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None) -> None:
        if not settings.llm_model:
            raise ValueError("BRIEFING_LLM_MODEL is required for this provider")
        self.model = settings.llm_model
        self.max_tokens = settings.max_tokens
        self.client = client or anthropic.Anthropic(
            api_key=settings.llm_api_key.get_secret_value() or None,
            timeout=settings.request_timeout_s,
            max_retries=settings.max_retries,
        )

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResponse:
        started = time.perf_counter()
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"format": {"type": "json_schema", "schema": schema}},
            )
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API returned HTTP {exc.status_code}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("cannot reach the Anthropic API") from exc
        if message.stop_reason == "refusal":
            raise LLMRefusal("the model declined the request")
        return LLMResponse(
            text="".join(b.text for b in message.content if b.type == "text"),
            model=self.model,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            latency_s=time.perf_counter() - started,
            truncated=message.stop_reason == "max_tokens",
        )


class MockLLM:
    """Deterministic stand-in for tests and keyless demos. It is not a model.

    Plans by echoing the question, turns the first sentence of each passage into a statement, and
    approves every draft.
    """

    model = "mock-extractive"

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResponse:
        wanted = set(schema["properties"])
        passages = re.findall(r'<evidence id="(E\d+)"[^>]*>\n(.*?)\n</evidence>', user, re.DOTALL)
        found = re.findall(r"^- (.*) \[(E\d+)\]$", user, re.MULTILINE)
        claims = [(re.split(r"(?<=[.!?])\s", t.split("\n", 1)[-1])[0], i) for i, t in passages]
        claims = claims or [(text, i) for text, i in found]
        payload: dict[str, Any]
        if "queries" in wanted:
            payload = {"queries": [user.rsplit("Question:", 1)[-1].strip()]}
        elif "findings" in wanted:
            payload = {"findings": [{"claim": c, "evidence_ids": [i]} for c, i in claims[:5]]}
            payload["unresolved"] = []
        elif "issues" in wanted:
            payload = {"issues": []}
        else:
            payload = {"statements": [{"text": c, "citations": [i]} for c, i in claims[:5]]}
            payload["unresolved"] = []
        return LLMResponse(
            text=json.dumps(payload),
            model=self.model,
            input_tokens=0,
            output_tokens=0,
            latency_s=0.0,
        )


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "openai-compatible":
        return OpenAICompatibleLLM(settings)
    if settings.llm_provider == "anthropic":
        return AnthropicLLM(settings)
    return MockLLM()
