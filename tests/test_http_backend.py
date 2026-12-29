from __future__ import annotations

import json

import httpx
import pytest

from controller.features import PrefixCacheTracker, extract_features
from controller.schemas import ChatCompletionRequest, ChatMessage
from controller.test_time_compute import ComputeBudget, extract_answer_key, run_best_of_n_http
from serving.http_backend import (
    HTTPInferenceCluster,
    OLLAMA_BACKENDS,
    parse_kv_cache_metric,
    score_response_quality,
)


def test_parse_kv_cache_metric_vllm_and_sglang() -> None:
    vllm_text = (
        "# HELP vllm:gpu_cache_usage_perc GPU KV-cache usage.\n"
        "# TYPE vllm:gpu_cache_usage_perc gauge\n"
        "vllm:gpu_cache_usage_perc{model_name=\"qwen\"} 0.642\n"
    )
    assert parse_kv_cache_metric(vllm_text) == pytest.approx(0.642)

    sglang_text = "sglang:token_usage 0.41\n"
    assert parse_kv_cache_metric(sglang_text) == pytest.approx(0.41)

    assert parse_kv_cache_metric("# empty metrics\n") is None


def test_score_response_quality_prefers_structured_relevant_answer() -> None:
    tracker = PrefixCacheTracker()
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Analyze volatility risk step by step.")],
        max_tokens=256,
        metadata={"complexity": 0.85},
    )
    features = extract_features(req, tracker)
    empty_score = score_response_quality("", req, features)
    short_score = score_response_quality("ok", req, features)
    rich_score = score_response_quality(
        "Step 1: Measure realized volatility risk.\n"
        "Step 2: Compare intraday spread and liquidity.\n"
        "- Adjust execution size when volatility spikes.",
        req,
        features,
    )
    assert empty_score < short_score < rich_score


def test_extract_answer_key_normalizes_final_line() -> None:
    assert extract_answer_key("Reasoning...\nFinal: Positive!") == "positive"


@pytest.mark.asyncio
async def test_http_streaming_and_best_of_n_with_mock_transport(monkeypatch) -> None:
    sse_chunks = [
        f"data: {json.dumps({'choices': [{'delta': {'content': 'Step 1: '}}]})}\n\n",
        f"data: {json.dumps({'choices': [{'delta': {'content': 'Positive sentiment.'}}]})}\n\n",
        "data: [DONE]\n\n",
    ]
    sse_body = "".join(sse_chunks).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr("serving.http_backend.httpx.AsyncClient", patched_client)

    cluster = HTTPInferenceCluster(OLLAMA_BACKENDS)
    tracker = PrefixCacheTracker()
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Classify sentiment for headline.")],
        max_tokens=64,
    )
    features = extract_features(req, tracker)

    gen = await cluster.generate("ollama_3b_fast", req, features)
    assert gen.content == "Step 1: Positive sentiment."
    assert gen.ttft_ms >= 0.0
    assert gen.total_latency_ms >= gen.ttft_ms
    assert gen.cost_usd > 0.0

    bon = await run_best_of_n_http(
        cluster,
        "ollama_3b_fast",
        req,
        features,
        ComputeBudget(num_samples=2, strategy="verifier_rerank", reason="test_n2"),
    )
    assert bon.num_samples == 2
    assert bon.winner.content == "Step 1: Positive sentiment."
    assert bon.total_cost_usd == pytest.approx(gen.cost_usd * 2, rel=1e-3)


def test_score_response_quality_uses_ground_truth_and_penalizes_wrong_answers() -> None:
    tracker = PrefixCacheTracker()
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Classify sentiment: Revenue jumped 28%.")],
        max_tokens=32,
        metadata={
            "complexity": 0.2,
            "expected_answer": "positive",
            "forbidden_keywords": ["negative"],
        },
    )
    features = extract_features(req, tracker)
    correct_score = score_response_quality("Positive", req, features)
    wrong_score = score_response_quality(
        "Step 1: Analyze revenue.\nStep 2: Sentiment is negative.",
        req,
        features,
    )
    assert correct_score >= 0.90
    assert wrong_score <= 0.20


@pytest.mark.asyncio
async def test_http_generate_logs_scraped_kv_cache_util(monkeypatch) -> None:
    from serving.mock_backend import DEFAULT_BACKENDS

    sse_body = (
        f"data: {json.dumps({'choices': [{'delta': {'content': 'Positive'}}]})}\n\n"
        "data: [DONE]\n\n"
    ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/metrics"):
            return httpx.Response(200, text="vllm:gpu_cache_usage_perc 0.731\n")
        return httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr("serving.http_backend.httpx.AsyncClient", patched_client)

    cluster = HTTPInferenceCluster([DEFAULT_BACKENDS[0]])
    kv = await cluster.get_kv_cache_util()
    assert kv["vllm_7b_default"] == pytest.approx(0.731)

    tracker = PrefixCacheTracker()
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Say positive.")],
        max_tokens=16,
    )
    gen = await cluster.generate("vllm_7b_default", req, extract_features(req, tracker))
    assert gen.kv_cache_util == pytest.approx(0.731)



@pytest.mark.asyncio
async def test_best_of_n_http_selection_is_blind_to_ground_truth(monkeypatch) -> None:
    """Candidate selection must not see expected_answer; only post-hoc winner scoring uses it."""
    replies = [
        "Step 1: wrong math\nFinal: 999",
        "Step 1: wrong math\nFinal: 999",
        "Final: 180",
    ]
    call_idx = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        i = call_idx["i"]
        call_idx["i"] += 1
        text = replies[i % len(replies)]
        payload = json.dumps({"choices": [{"delta": {"content": text}}]})
        sse = f"data: {payload}\n\ndata: [DONE]\n\n".encode("utf-8")
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr("serving.http_backend.httpx.AsyncClient", patched_client)

    cluster = HTTPInferenceCluster(OLLAMA_BACKENDS)
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Solve for x. End with Final: <number>.")],
        max_tokens=64,
        temperature=0.0,
        metadata={"complexity": 0.85, "expected_answer": "final: 180"},
    )
    features = extract_features(req, PrefixCacheTracker(), active_concurrency=1)
    budget = ComputeBudget(num_samples=3, strategy="majority_vote", reason="test_blind")

    result = await run_best_of_n_http(cluster, "ollama_3b_fast", req, features, budget)
    assert result.winner.extracted_answer == "999"
    assert result.winner.quality_score == 0.15
    assert result.candidates is not None and len(result.candidates) == 3
