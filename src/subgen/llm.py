"""OpenAI-compatible LLM backend protocol and implementations."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from subgen.config import ProfileConfig
from subgen.models import UsageStats


@dataclass(frozen=True)
class LLMResponse:
    """Raw text output plus token/timing telemetry from a chat completion."""

    content: str
    usage: UsageStats


class LLMClient(Protocol):
    """Minimal chat-completion interface used by the translation stage."""

    def complete(self, *, system_prompt: str, user_prompt: str) -> LLMResponse: ...


class MockLLMClient:
    """Deterministic mock LLM client returning valid ID-keyed JSON."""

    _TARGET_LINE_RE = re.compile(r"^\[(\d+)\]\s*(.*)$")

    def complete(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        del system_prompt
        items: dict[str, str] = {}
        in_targets = False
        for line in user_prompt.splitlines():
            stripped = line.strip()
            if stripped == "TRANSLATE:":
                in_targets = True
                continue
            if stripped.startswith("CONTEXT"):
                in_targets = False
                continue
            if in_targets:
                match = self._TARGET_LINE_RE.match(stripped)
                if match:
                    seg_id, text = match.group(1), match.group(2)
                    items[seg_id] = f"[EN] {text}"
        return LLMResponse(
            content=json.dumps(items, ensure_ascii=False),
            usage=UsageStats(prompt_tokens=0, completion_tokens=0, requests=1, wall_seconds=0.0),
        )


class OpenAICompatLLMClient:
    """HTTP client for any OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.2,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key_env = api_key_env
        self._temperature = temperature
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self._api_key_env, "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def complete(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        url = f"{self._base_url}/chat/completions"
        payload: dict[str, object] = {
            "model": self._model,
            "temperature": self._temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=self._timeout_seconds) as client:
                    resp = client.post(url, headers=self._headers(), json=payload)
                elapsed = time.perf_counter() - t0
                if resp.status_code == 400 and "response_format" in payload:
                    # Some local OpenAI-compatible servers reject response_format.
                    payload.pop("response_format", None)
                    continue
                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"Transient HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                body = resp.json()
                content = str(body["choices"][0]["message"]["content"])
                raw_usage = body.get("usage") or {}
                usage = UsageStats(
                    prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
                    completion_tokens=int(raw_usage.get("completion_tokens", 0)),
                    requests=1,
                    wall_seconds=elapsed,
                )
                return LLMResponse(content=content, usage=usage)
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_error = exc
                if attempt + 1 < self._max_retries:
                    time.sleep(min(2.0**attempt, 10.0))
        raise RuntimeError(f"LLM request failed after {self._max_retries} attempts: {last_error}")

    def health_check(self) -> tuple[bool, str]:
        """Lightweight GET /models probe used by `check-setup`."""
        url = f"{self._base_url}/models"
        try:
            with httpx.Client(timeout=min(self._timeout_seconds, 10.0)) as client:
                resp = client.get(url, headers=self._headers())
            if resp.status_code < 400:
                return True, f"Reachable ({resp.status_code}) at {url}"
            return False, f"HTTP {resp.status_code} from {url}"
        except httpx.HTTPError as exc:
            return False, f"Unreachable ({url}): {exc}"


def build_llm_client(profile: ProfileConfig) -> LLMClient:
    """Instantiate the configured LLM client for a profile."""
    if profile.llm_backend == "mock":
        return MockLLMClient()
    if profile.llm_backend == "openai-compat":
        return OpenAICompatLLMClient(
            base_url=profile.llm_base_url,
            model=profile.llm_model,
            api_key_env=profile.llm_api_key_env,
            temperature=profile.llm_temperature,
            timeout_seconds=profile.llm_timeout_seconds,
            max_retries=profile.llm_max_retries,
        )
    raise ValueError(f"Unsupported llm_backend: {profile.llm_backend!r}")
