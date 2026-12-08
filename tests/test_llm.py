import httpx
import pytest

from querycraft import llm
from querycraft.config import Settings


class FakeServer:
    """Stands in for llm._post: returns queued responses and records requests."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, url, payload, headers, timeout):
        self.requests.append({"url": url, "payload": payload, "headers": headers})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        status, body = item
        return httpx.Response(status, json=body, headers={"retry-after": "0"} if status == 429 else {})


def ollama_body(text="SELECT 1", prompt_tokens=100, done_reason="stop"):
    return {"message": {"role": "assistant", "content": text}, "prompt_eval_count": prompt_tokens,
            "eval_count": 5, "load_duration": 2_000_000_000, "done_reason": done_reason}


def openai_body(text="SELECT 2"):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 7}}


MSGS = [{"role": "user", "content": "How many rows?"}]


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(llm, "_sleep_backoff", lambda attempt, retry_after: None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def install(monkeypatch, *responses):
    server = FakeServer(*responses)
    monkeypatch.setattr(llm, "_post", server)
    return server


def test_split_model():
    assert llm.split_model("ollama/qwen2.5-coder:3b") == ("ollama", "qwen2.5-coder:3b")
    assert llm.split_model("qwen2.5-coder:3b") == ("ollama", "qwen2.5-coder:3b")
    assert llm.split_model("groq/openai/gpt-oss-120b") == ("groq", "openai/gpt-oss-120b")


def test_ollama_request_and_parsing(monkeypatch):
    server = install(monkeypatch, (200, ollama_body()))
    r = llm.complete(MSGS, "qwen2.5-coder:3b", use_cache=False)
    sent = server.requests[0]
    assert sent["url"].endswith("/api/chat")
    assert sent["payload"]["options"]["num_ctx"] == llm.OLLAMA_NUM_CTX  # never the 4096 default
    assert sent["payload"]["options"]["temperature"] == 0.0
    assert r.text == "SELECT 1" and r.model == "ollama/qwen2.5-coder:3b"
    assert (r.prompt_tokens, r.completion_tokens) == (100, 5)
    assert r.load_s == pytest.approx(2.0)
    assert not r.input_may_be_truncated and not r.cached


def test_prompt_near_context_limit_is_flagged(monkeypatch):
    install(monkeypatch, (200, ollama_body(prompt_tokens=llm.OLLAMA_NUM_CTX)))
    assert llm.complete(MSGS, "m", use_cache=False).input_may_be_truncated


def test_answer_cut_off_by_max_tokens_is_reported(monkeypatch):
    install(monkeypatch, (200, ollama_body(done_reason="length")))
    assert llm.complete(MSGS, "m", use_cache=False).finish_reason == "length"


def test_groq_uses_key_and_openai_format(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    server = install(monkeypatch, (200, openai_body()))
    r = llm.complete(MSGS, "groq/openai/gpt-oss-120b", use_cache=False)
    assert server.requests[0]["headers"]["Authorization"] == "Bearer test-key"
    assert server.requests[0]["payload"]["model"] == "openai/gpt-oss-120b"
    assert (r.text, r.prompt_tokens, r.completion_tokens) == ("SELECT 2", 120, 7)


def test_groq_without_key_fails_clearly(monkeypatch, tmp_path):
    # Bypass the real load_settings so a key in your local .env can't leak into this test.
    no_dotenv = Settings(tmp_path, 30, 10_000, "ollama", "a", "b", True)
    monkeypatch.setattr(llm, "load_settings", lambda: no_dotenv)
    install(monkeypatch)
    with pytest.raises(llm.LLMError, match="GROQ_API_KEY"):
        llm.complete(MSGS, "groq/x", use_cache=False)


def test_cache_hit_skips_the_network(monkeypatch):
    server = install(monkeypatch, (200, ollama_body("SELECT 42")))
    first = llm.complete(MSGS, "m", use_cache=True)
    second = llm.complete(MSGS, "m", use_cache=True)  # no queued response: would crash if sent
    assert len(server.requests) == 1
    assert not first.cached and second.cached
    assert second.text == "SELECT 42" and second.prompt_tokens == first.prompt_tokens


def test_any_change_in_request_misses_the_cache(monkeypatch):
    server = install(monkeypatch, *[(200, ollama_body())] * 4)
    llm.complete(MSGS, "m", use_cache=True)
    llm.complete(MSGS, "other-model", use_cache=True)
    llm.complete([{"role": "user", "content": "How many rows? "}], "m", use_cache=True)
    llm.complete(MSGS, "m", temperature=0.7, use_cache=True)
    assert len(server.requests) == 4


def test_cache_disabled_always_calls(monkeypatch):
    server = install(monkeypatch, (200, ollama_body()), (200, ollama_body()))
    llm.complete(MSGS, "m", use_cache=False)
    llm.complete(MSGS, "m", use_cache=False)
    assert len(server.requests) == 2


def test_retries_rate_limits_and_server_errors(monkeypatch):
    server = install(
        monkeypatch,
        (429, {"error": "slow down"}),
        (503, {"error": "busy"}),
        httpx.ConnectError("refused"),
        (200, ollama_body("SELECT 'ok'")),
    )
    assert llm.complete(MSGS, "m", use_cache=False).text == "SELECT 'ok'"
    assert len(server.requests) == 4


def test_client_errors_are_not_retried(monkeypatch):
    server = install(monkeypatch, (404, {"error": "model not found"}))
    with pytest.raises(llm.LLMError, match="404"):
        llm.complete(MSGS, "missing-model", use_cache=False)
    assert len(server.requests) == 1


def test_gives_up_after_max_retries(monkeypatch):
    install(monkeypatch, *[(500, {"error": "down"})] * (llm.MAX_RETRIES + 1))
    with pytest.raises(llm.LLMError, match="500"):
        llm.complete(MSGS, "m", use_cache=False)
