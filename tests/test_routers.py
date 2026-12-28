from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from controller.app import app
from controller.features import PrefixCacheTracker, extract_features
from controller.routers import HeuristicAdaptiveRouter, LinUCBRouter, StaticRouter
from controller.schemas import ChatCompletionRequest, ChatMessage
from serving.mock_backend import DEFAULT_BACKENDS
from workload.generator import build_workload, run_mock_benchmark, summarize_records


def test_prefix_cache_tracker_detects_repeat() -> None:
    tracker = PrefixCacheTracker()
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="system", content="Shared context " * 30)],
        max_tokens=64,
    )
    f1 = extract_features(req, tracker)
    f2 = extract_features(req, tracker)
    assert f1.prefix_cache_hit is False
    assert f2.prefix_cache_hit is True
    assert f1.prefix_hash == f2.prefix_hash


def test_heuristic_router_selects_small_for_simple_and_spec_for_decode() -> None:
    tracker = PrefixCacheTracker()
    router = HeuristicAdaptiveRouter(DEFAULT_BACKENDS)

    simple_req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Tag sentiment: positive.")],
        max_tokens=32,
        metadata={"complexity": 0.2},
    )
    d_simple = router.select(extract_features(simple_req, tracker))
    assert d_simple.backend_name == "sglang_3b_fast"

    decode_req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Derive step by step execution policy.")],
        max_tokens=800,
        metadata={"complexity": 0.85},
    )
    d_decode = router.select(extract_features(decode_req, tracker, active_concurrency=4))
    assert d_decode.backend_name == "vllm_7b_speculative"


@pytest.mark.asyncio
async def test_adaptive_routers_reduce_latency_and_cost_vs_static() -> None:
    workload = build_workload(num_requests=80, seed=11)
    static_records = await run_mock_benchmark(
        StaticRouter(DEFAULT_BACKENDS, default_backend="vllm_7b_default"),
        workload,
        concurrency=8,
    )
    heuristic_records = await run_mock_benchmark(
        HeuristicAdaptiveRouter(DEFAULT_BACKENDS),
        workload,
        concurrency=8,
    )
    bandit_records = await run_mock_benchmark(
        LinUCBRouter(DEFAULT_BACKENDS, alpha=0.4),
        workload,
        concurrency=8,
    )

    s_static = summarize_records(static_records)
    s_heur = summarize_records(heuristic_records)
    s_bandit = summarize_records(bandit_records)

    assert s_heur["latency_p95_ms"] < s_static["latency_p95_ms"]
    assert s_heur["total_cost_usd"] < s_static["total_cost_usd"]
    assert s_bandit["total_cost_usd"] < s_static["total_cost_usd"]
    assert s_bandit["avg_quality"] > 0.80


def test_fastapi_chat_completions_and_health() -> None:
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Classify headline sentiment."}],
            "max_tokens": 64,
        },
    )
    assert r_chat.status_code == 200
    body = r_chat.json()
    assert "routing" in body
    assert body["routing"]["backend"] in {b.name for b in DEFAULT_BACKENDS}


def test_heuristic_router_keeps_repeated_hard_prompt_on_large_tier() -> None:
    from serving.http_backend import OLLAMA_BACKENDS

    tracker = PrefixCacheTracker()
    router = HeuristicAdaptiveRouter(OLLAMA_BACKENDS)
    hard_req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Compare prefill and decode bottlenecks step by step.")],
        max_tokens=120,
        metadata={"complexity": 0.9},
    )
    d1 = router.select(extract_features(hard_req, tracker))
    d2 = router.select(extract_features(hard_req, tracker))
    assert d1.backend_name == "ollama_7b_default"
    assert d2.backend_name == "ollama_7b_default"
    assert d2.reason == "prefix_cache_hit"


def test_residency_aware_routing_avoids_cold_swap_for_short_prompt() -> None:
    from serving.http_backend import OLLAMA_BACKENDS

    tracker = PrefixCacheTracker()
    heur = HeuristicAdaptiveRouter(OLLAMA_BACKENDS)
    short_req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Classify sentiment: great earnings.")],
        max_tokens=32,
        metadata={"complexity": 0.2},
    )
    feats = extract_features(short_req, tracker)
    # Without residency info -> offloads to 3B
    assert heur.select(feats).backend_name == "ollama_3b_fast"
    # With 7B already loaded and 3B cold -> keeps warm on 7B
    d_warm = heur.select(feats, loaded_backends={"ollama_7b_default"})
    assert d_warm.backend_name == "ollama_7b_default"
    assert d_warm.reason == "residency_keep_warm"

    # LinUCB with switching_penalty prefers loaded model on cold start
    bandit = LinUCBRouter(OLLAMA_BACKENDS, alpha=0.6, switching_penalty=0.25)
    d_bandit = bandit.select(feats, loaded_backends={"ollama_7b_default"})
    assert d_bandit.backend_name == "ollama_7b_default"
