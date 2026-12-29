from __future__ import annotations

import os
import uuid

import httpx
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from controller.features import PrefixCacheTracker, extract_features
from controller.routers import (
    BaseRouter,
    HeuristicAdaptiveRouter,
    LinUCBRouter,
    StaticRouter,
)
from controller.schemas import BackendProfile, ChatCompletionRequest, FeedbackRequest
from controller.test_time_compute import (
    ComputeBudget,
    allocate_compute_budget,
    run_best_of_n_http,
    run_best_of_n_mock,
)
from serving.http_backend import HTTPInferenceCluster, get_backends
from serving.mock_backend import MockInferenceCluster

REQUEST_COUNTER = Counter(
    "adaptive_llm_requests_total",
    "Total routed LLM requests",
    ["policy", "backend"],
)
LATENCY_HIST = Histogram(
    "adaptive_llm_latency_ms",
    "End-to-end request latency in milliseconds",
    ["policy", "backend"],
)


def build_router(
    policy: str,
    backends: list[BackendProfile],
    switching_penalty: float = 0.0,
) -> BaseRouter:
    if policy == "static":
        default_large = next(
            (b.name for b in backends if b.tier == "large"), backends[0].name
        )
        return StaticRouter(backends, default_backend=default_large)
    if policy == "heuristic":
        return HeuristicAdaptiveRouter(backends)
    if policy == "bandit":
        return LinUCBRouter(backends, switching_penalty=switching_penalty)
    raise ValueError(f"Unsupported router policy: {policy}")


MOCK_MODE = os.getenv("MOCK_MODE", "1") == "1"
ROUTER_POLICY = os.getenv("ROUTER_POLICY", "bandit")
BACKEND_PRESET = os.getenv("BACKEND_PRESET", "vllm")
RESIDENCY_AWARE = os.getenv("RESIDENCY_AWARE", "1") == "1"
SWITCHING_PENALTY = float(os.getenv("SWITCHING_PENALTY", "0.25"))
ACTIVE_BACKENDS = get_backends(BACKEND_PRESET)

app = FastAPI(title="Adaptive LLM Inference Controller", version="0.2.0")
prefix_tracker = PrefixCacheTracker()
mock_cluster = MockInferenceCluster(ACTIVE_BACKENDS)
http_cluster = HTTPInferenceCluster(ACTIVE_BACKENDS)
router: BaseRouter = build_router(
    ROUTER_POLICY,
    ACTIVE_BACKENDS,
    switching_penalty=SWITCHING_PENALTY if (not MOCK_MODE and RESIDENCY_AWARE) else 0.0,
)
active_requests = 0
route_counts: dict[str, int] = {b.name: 0 for b in ACTIVE_BACKENDS}


@app.get("/health")
async def health() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "policy": router.policy_name,
        "mock_mode": MOCK_MODE,
        "backend_preset": BACKEND_PRESET,
    }


@app.get("/stats")
async def stats() -> dict[str, object]:
    kv_util = (
        mock_cluster.get_kv_cache_util()
        if MOCK_MODE
        else await http_cluster.get_kv_cache_util()
    )
    return {
        "policy": router.policy_name,
        "mock_mode": MOCK_MODE,
        "backend_preset": BACKEND_PRESET,
        "active_requests": active_requests,
        "route_counts": route_counts,
        "kv_cache_util": kv_util,
    }


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest) -> dict[str, object]:
    global active_requests
    request_id = str(uuid.uuid4())
    active_requests += 1
    try:
        features = extract_features(request, prefix_tracker, active_concurrency=active_requests)
        kv_util = (
            mock_cluster.get_kv_cache_util()
            if MOCK_MODE
            else await http_cluster.get_kv_cache_util()
        )
        loaded_backends = (
            await http_cluster.get_loaded_models()
            if (not MOCK_MODE and RESIDENCY_AWARE)
            else None
        )
        decision = router.select(
            features,
            backend_kv_util=kv_util,
            loaded_backends=loaded_backends,
        )
        route_counts[decision.backend_name] = route_counts.get(decision.backend_name, 0) + 1
        REQUEST_COUNTER.labels(policy=decision.policy, backend=decision.backend_name).inc()

        use_adaptive_compute = bool(request.metadata.get("adaptive_compute", False))
        if use_adaptive_compute:
            budget = allocate_compute_budget(features)
        else:
            requested_n = int(request.metadata.get("num_samples", 1))
            budget = ComputeBudget(
                num_samples=max(1, min(requested_n, 8)),
                strategy="verifier_rerank" if requested_n > 1 else "single",
                reason="explicit_num_samples" if requested_n > 1 else "single_pass",
            )

        if MOCK_MODE:
            bon = await run_best_of_n_mock(
                mock_cluster,
                decision.backend_name,
                request,
                features,
                budget,
                simulate_sleep=True,
            )
        else:
            try:
                bon = await run_best_of_n_http(
                    http_cluster,
                    decision.backend_name,
                    request,
                    features,
                    budget,
                )
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail=f"Backend error: {exc}") from exc

        winner = bon.winner
        LATENCY_HIST.labels(policy=decision.policy, backend=decision.backend_name).observe(
            bon.wall_clock_latency_ms
        )
        router.update(
            backend_name=decision.backend_name,
            context_vector=features.to_context_vector(),
            quality_score=winner.quality_score,
            total_latency_ms=bon.wall_clock_latency_ms,
            cost_usd=bon.total_cost_usd,
        )
        return {
            "id": request_id,
            "object": "chat.completion",
            "model": router.backends[decision.backend_name].model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": winner.content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": features.prompt_tokens,
                "completion_tokens": max(1, len(winner.content) // 4),
                "total_tokens": features.prompt_tokens + max(1, len(winner.content) // 4),
            },
            "routing": {
                "backend": decision.backend_name,
                "policy": decision.policy,
                "reason": decision.reason,
                "samples_generated": bon.num_samples,
                "compute_strategy": bon.strategy,
                "ttft_ms": winner.ttft_ms,
                "tpot_ms": winner.tpot_ms,
                "total_latency_ms": bon.wall_clock_latency_ms,
                "cost_usd": bon.total_cost_usd,
                "quality_score": winner.quality_score,
            },
        }
    finally:
        active_requests = max(0, active_requests - 1)


@app.post("/feedback")
async def feedback(item: FeedbackRequest) -> dict[str, float | str]:
    reward = router.update(
        backend_name=item.backend_name,
        context_vector=item.context_vector,
        quality_score=item.quality_score,
        total_latency_ms=item.total_latency_ms,
        cost_usd=item.cost_usd,
    )
    return {"request_id": item.request_id, "reward": round(reward, 4)}
