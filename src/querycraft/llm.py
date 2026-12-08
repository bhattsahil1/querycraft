"""One function to call any supported LLM: `complete(messages, model)`.

Model strings carry the provider: "ollama/qwen2.5-coder:3b", "groq/openai/gpt-oss-120b".
A bare name ("qwen2.5-coder:3b") means Ollama.

Every call returns an LLMResponse with the text plus what we log per question: token
counts, latency, model-load time, and why generation stopped. Responses are cached on
disk keyed by a hash of the full request, so re-running an unchanged experiment is free.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from querycraft.config import load_settings

OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# Ollama silently drops prompt tokens beyond its context window (default 4096).
# The largest BIRD prompt is ~6k tokens, so 8192 fits all of them with room for the answer.
OLLAMA_NUM_CTX = 8192

DEFAULT_SEED = 42
MAX_RETRIES = 5
REQUEST_TIMEOUT_S = 600.0  # first local call includes loading the model into memory

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


class LLMError(RuntimeError):
    """The call failed after retries (or could not be made at all, e.g. missing key)."""


@dataclass
class LLMResponse:
    text: str
    model: str  # full provider/model string
    prompt_tokens: int
    completion_tokens: int
    latency_s: float  # wall time of the original call, excluding model load time
    load_s: float = 0.0  # time spent loading the model (Ollama cold start)
    finish_reason: str = "stop"  # "length" means the answer was cut off by max_tokens
    input_may_be_truncated: bool = False  # prompt reached the context window
    cached: bool = False  # served from the disk cache (latency_s is the original call's)


# ---------------------------------------------------------------------------------------
# Provider plumbing
# ---------------------------------------------------------------------------------------

def split_model(model: str) -> tuple[str, str]:
    """'groq/openai/gpt-oss-120b' -> ('groq', 'openai/gpt-oss-120b'); bare name -> ollama."""
    provider, _, name = model.partition("/")
    if provider in ("ollama", "groq") and name:
        return provider, name
    return "ollama", model


def _post(url: str, payload: dict, headers: dict, timeout: float) -> httpx.Response:
    """Single HTTP POST. Kept separate so tests can replace it with a fake."""
    return httpx.post(url, json=payload, headers=headers, timeout=timeout)


def _call_ollama(name: str, messages: list[Message], temperature: float, max_tokens: int,
                 seed: int) -> dict:
    payload = {
        "model": name,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": max_tokens,
        },
    }
    start = time.perf_counter()
    resp = _send(f"{OLLAMA_URL}/api/chat", payload, {})
    wall = time.perf_counter() - start
    data = resp.json()
    load_s = data.get("load_duration", 0) / 1e9  # Ollama reports nanoseconds
    prompt_tokens = data.get("prompt_eval_count", 0)
    return {
        "text": data["message"]["content"],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": data.get("eval_count", 0),
        "latency_s": max(wall - load_s, 0.0),
        "load_s": load_s,
        "finish_reason": data.get("done_reason", "stop"),
        "input_may_be_truncated": prompt_tokens >= OLLAMA_NUM_CTX - max_tokens,
    }


def _call_openai_compatible(url: str, api_key: str, name: str, messages: list[Message],
                            temperature: float, max_tokens: int, seed: int) -> dict:
    payload = {
        "model": name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    start = time.perf_counter()
    resp = _send(url, payload, {"Authorization": f"Bearer {api_key}"})
    wall = time.perf_counter() - start
    data = resp.json()
    choice = data["choices"][0]
    usage = data.get("usage", {})
    return {
        "text": choice["message"].get("content") or "",
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "latency_s": wall,
        "load_s": 0.0,
        "finish_reason": choice.get("finish_reason", "stop"),
        "input_may_be_truncated": False,  # hosted APIs reject oversize prompts instead
    }


def _send(url: str, payload: dict, headers: dict) -> httpx.Response:
    """POST with retries: rate limits (429), server errors (5xx) and connection problems."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = _post(url, payload, headers, REQUEST_TIMEOUT_S)
        except httpx.TransportError as e:  # connection refused, timeout, ...
            if attempt == MAX_RETRIES:
                raise LLMError(f"Could not reach {url}: {e}") from e
            _sleep_backoff(attempt, None)
            continue
        if resp.status_code == 200:
            return resp
        retryable = resp.status_code == 429 or resp.status_code >= 500
        if not retryable or attempt == MAX_RETRIES:
            raise LLMError(f"HTTP {resp.status_code} from {url}: {resp.text[:500]}")
        _sleep_backoff(attempt, resp.headers.get("retry-after"))
    raise AssertionError("unreachable")


def _sleep_backoff(attempt: int, retry_after: str | None) -> None:
    if retry_after:
        try:
            time.sleep(float(retry_after))
            return
        except ValueError:
            pass
    time.sleep(min(2**attempt + random.random(), 60))


# ---------------------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------------------

def _cache_dir() -> Path:
    return load_settings().data_dir / "cache" / "llm"


def cache_key(model: str, messages: list[Message], temperature: float, max_tokens: int,
              seed: int) -> str:
    """Hash of everything that can change the answer. Any change -> different key."""
    blob = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature,
         "max_tokens": max_tokens, "seed": seed,
         "num_ctx": OLLAMA_NUM_CTX if split_model(model)[0] == "ollama" else None},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cache_path(key: str) -> Path:
    return _cache_dir() / key[:2] / f"{key}.json"


# ---------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------

def complete(
    messages: list[Message],
    model: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    seed: int = DEFAULT_SEED,
    use_cache: bool | None = None,
) -> LLMResponse:
    """Send a chat request and return the reply with usage and timing.

    use_cache=None follows the QC_LLM_CACHE setting (on by default).
    Raises LLMError if the request fails after retries.
    """
    settings = load_settings()  # also loads .env, so GROQ_API_KEY is visible below
    if use_cache is None:
        use_cache = settings.llm_cache
    provider, name = split_model(model)
    full_model = f"{provider}/{name}"
    key = cache_key(full_model, messages, temperature, max_tokens, seed)

    if use_cache and _cache_path(key).exists():
        saved = json.loads(_cache_path(key).read_text(encoding="utf-8"))
        return LLMResponse(**{**saved, "cached": True})

    if provider == "ollama":
        fields = _call_ollama(name, messages, temperature, max_tokens, seed)
    elif provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise LLMError("GROQ_API_KEY is not set (add it to .env).")
        fields = _call_openai_compatible(GROQ_URL, api_key, name, messages, temperature,
                                         max_tokens, seed)
    else:  # pragma: no cover - split_model only returns known providers
        raise LLMError(f"Unknown provider: {provider}")

    result = LLMResponse(model=full_model, **fields)
    if use_cache:
        path = _cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = asdict(result)
        record.pop("cached")
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return result
