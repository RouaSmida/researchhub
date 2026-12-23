"""LLM providers for the ResearchHub Assistant, behind one small interface.

    provider.generate(system, messages, tools, force_tool) -> LLMReply(text, tool_calls, raw)

Messages are provider-neutral dicts:
    {"role": "user", "text": ...}
    {"role": "assistant", "text": ..., "tool_calls": [ToolCall...], "raw": <provider message>}
    {"role": "tool", "name": ..., "call_id": ..., "content": {...}}
Each provider converts them to its own wire format. "raw" keeps the provider's own assistant
message so Gemini 3 thought signatures are sent back untouched, as its docs require.

Providers
    gemini            Google Gemini REST generateContent (default model gemini-3.5-flash-lite, a
                      free-tier Flash-Lite model; see backend/app/core/config.py)
    openai_compatible Groq or a local Ollama server (both speak the OpenAI chat-completions API)
    none              no LLM: the assistant answers in extractive mode (engine/grounding.py)

Rate limits: a sliding-window limiter keeps us under `requests_per_minute`, and HTTP 429 / 503
answers are retried with exponential backoff (2, 4, 8, 16 s, or the server's retryDelay when it
sends one). Any other failure raises LLMError, and the agent falls back to extractive mode.
The API key is read from settings by the caller and only ever placed in a request header.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

RETRY_STATUSES = {429, 500, 503}
MAX_RETRIES = 4
BACKOFF_SECONDS = 2.0
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class LLMError(RuntimeError):
    """The provider could not produce an answer (missing key, quota exhausted, network, bad reply)."""


@dataclass
class ToolCall:
    name: str
    args: dict
    call_id: str | None = None


@dataclass
class LLMReply:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict | None = None          # the provider's own assistant message, replayed as-is


@dataclass
class ToolSpec:
    """A tool the model may call: JSON-schema parameters, as both Gemini and OpenAI expect."""

    name: str
    description: str
    parameters: dict


class LLMProvider(Protocol):
    name: str
    model: str

    def generate(self, system: str, messages: list[dict], tools: list[ToolSpec] | None = None,
                 force_tool: bool = False) -> LLMReply: ...


# --------------------------------------------------------------------------- #
# Rate limiting and retries (shared)
# --------------------------------------------------------------------------- #
class SlidingWindowLimiter:
    """Blocks until fewer than `per_minute` requests were sent in the last 60 s (per process)."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.sent: deque[float] = deque()
        self.lock = threading.Lock()
        self.waited_seconds = 0.0          # total pacing time, so an evaluation can report latency without it

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            while self.sent and now - self.sent[0] > 60:
                self.sent.popleft()
            if len(self.sent) >= self.per_minute:
                pause = 60 - (now - self.sent[0]) + 0.1
                logger.info("LLM rate limit: waiting %.1f s", pause)
                time.sleep(pause)
                self.waited_seconds += pause
            self.sent.append(time.monotonic())


def retry_delay(response: httpx.Response, attempt: int) -> float:
    """The server's RetryInfo.retryDelay ("12s") when present, else exponential backoff."""
    try:
        for detail in response.json().get("error", {}).get("details", []):
            delay = detail.get("retryDelay")
            if isinstance(delay, str) and delay.endswith("s"):
                return min(60.0, float(delay[:-1]) + 0.5)
    except (ValueError, AttributeError):
        pass
    return BACKOFF_SECONDS * 2 ** attempt


def post_with_retries(client: httpx.Client, url: str, headers: dict, body: dict,
                      sleep=time.sleep, on_retry=None) -> httpx.Response:
    """POST, retrying 429 / 500 / 503 with backoff; raise LLMError when retries run out."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.post(url, headers=headers, json=body)
        except httpx.HTTPError as failure:
            raise LLMError(f"network error: {type(failure).__name__}") from failure
        if response.status_code == 200:
            return response
        if response.status_code not in RETRY_STATUSES or attempt == MAX_RETRIES:
            raise LLMError(f"HTTP {response.status_code}: {response.text[:200]}")
        delay = retry_delay(response, attempt)
        logger.warning("LLM HTTP %s, retry %d in %.1f s", response.status_code, attempt + 1, delay)
        if on_retry is not None:
            on_retry(response.status_code, delay)
        sleep(delay)
    raise LLMError("unreachable")


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #
class GeminiProvider:
    """Gemini generateContent over REST, with function calling."""

    name = "gemini"

    def __init__(self, api_key: str, model: str, requests_per_minute: int = 10, timeout: float = 60.0,
                 client: httpx.Client | None = None) -> None:
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        self._api_key = api_key
        self.model = model
        self.limiter = SlidingWindowLimiter(requests_per_minute)
        self.client = client or httpx.Client(timeout=timeout)
        self.retries: list[tuple[int, float]] = []      # (HTTP status, delay) of each retry

    @staticmethod
    def to_contents(messages: list[dict]) -> list[dict]:
        """Neutral messages -> Gemini contents (consecutive tool results share one user turn)."""
        contents: list[dict] = []
        for message in messages:
            if message["role"] == "user":
                contents.append({"role": "user", "parts": [{"text": message["text"]}]})
            elif message["role"] == "assistant":
                contents.append(message.get("raw") or {"role": "model", "parts": [{"text": message.get("text", "")}]})
            else:
                part = {"functionResponse": {"name": message["name"], "response": {"result": message["content"]}}}
                if message.get("call_id"):
                    part["functionResponse"]["id"] = message["call_id"]
                if contents and contents[-1]["role"] == "user" and "functionResponse" in contents[-1]["parts"][0]:
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
        return contents

    def generate(self, system: str, messages: list[dict], tools: list[ToolSpec] | None = None,
                 force_tool: bool = False, json_output: bool = False) -> LLMReply:
        """One generateContent call. json_output asks for a JSON reply (used by the evaluation's judge)."""
        body: dict = {"systemInstruction": {"parts": [{"text": system}]},
                      "contents": self.to_contents(messages),
                      "generationConfig": {"temperature": 0.0}}
        if json_output:
            body["generationConfig"]["responseMimeType"] = "application/json"
        if tools:
            body["tools"] = [{"functionDeclarations": [
                {"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools]}]
            body["toolConfig"] = {"functionCallingConfig": {"mode": "ANY" if force_tool else "AUTO"}}
        self.limiter.wait()
        response = post_with_retries(self.client, GEMINI_URL.format(model=self.model),
                                     {"x-goog-api-key": self._api_key}, body,
                                     on_retry=lambda status, delay: self.retries.append((status, delay)))
        payload = response.json()
        candidates = payload.get("candidates") or []
        if not candidates or "content" not in candidates[0]:
            reason = candidates[0].get("finishReason") if candidates else payload.get("promptFeedback")
            raise LLMError(f"empty Gemini reply ({reason})")
        content = candidates[0]["content"]
        parts = content.get("parts", [])
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        calls = [ToolCall(part["functionCall"]["name"], part["functionCall"].get("args") or {},
                          part["functionCall"].get("id")) for part in parts if "functionCall" in part]
        return LLMReply(text=text.strip(), tool_calls=calls, raw={"role": "model", "parts": parts})


# --------------------------------------------------------------------------- #
# OpenAI-compatible (Groq, Ollama)
# --------------------------------------------------------------------------- #
class OpenAICompatibleProvider:
    """Chat-completions with tools: Groq (https://api.groq.com/openai/v1) or Ollama (http://host:11434/v1)."""

    name = "openai_compatible"

    def __init__(self, base_url: str, model: str, api_key: str = "", requests_per_minute: int = 30,
                 timeout: float = 120.0, client: httpx.Client | None = None) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self._api_key = api_key
        self.limiter = SlidingWindowLimiter(requests_per_minute)
        self.client = client or httpx.Client(timeout=timeout)

    @staticmethod
    def to_messages(system: str, messages: list[dict]) -> list[dict]:
        wire: list[dict] = [{"role": "system", "content": system}]
        for message in messages:
            if message["role"] == "user":
                wire.append({"role": "user", "content": message["text"]})
            elif message["role"] == "assistant":
                wire.append(message.get("raw") or {"role": "assistant", "content": message.get("text", "")})
            else:
                wire.append({"role": "tool", "tool_call_id": message.get("call_id") or message["name"],
                             "content": json.dumps(message["content"])})
        return wire

    def generate(self, system: str, messages: list[dict], tools: list[ToolSpec] | None = None,
                 force_tool: bool = False) -> LLMReply:
        body: dict = {"model": self.model, "temperature": 0.0, "messages": self.to_messages(system, messages)}
        if tools:
            body["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                               "parameters": t.parameters}} for t in tools]
            body["tool_choice"] = "required" if force_tool else "auto"
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        self.limiter.wait()
        payload = post_with_retries(self.client, self.url, headers, body).json()
        try:
            message = payload["choices"][0]["message"]
        except (KeyError, IndexError) as failure:
            raise LLMError("malformed chat-completions reply") from failure
        calls = []
        for call in message.get("tool_calls") or []:
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(call["function"]["name"], args, call.get("id")))
        return LLMReply(text=(message.get("content") or "").strip(), tool_calls=calls, raw=message)


def make_provider(provider: str, model: str, api_key: str = "", base_url: str = "",
                  requests_per_minute: int = 10) -> LLMProvider | None:
    """Build the configured provider; None means extractive mode (no key, or provider 'none')."""
    if provider == "none":
        return None
    if provider == "gemini":
        if not api_key:
            logger.warning("GEMINI_API_KEY missing: the assistant runs in extractive mode")
            return None
        return GeminiProvider(api_key, model, requests_per_minute)
    if provider in ("groq", "ollama", "openai_compatible"):
        default_url = {"groq": "https://api.groq.com/openai/v1", "ollama": "http://localhost:11434/v1"}
        return OpenAICompatibleProvider(base_url or default_url.get(provider, ""), model, api_key, requests_per_minute)
    raise ValueError(f"unknown LLM provider {provider!r}")
