from __future__ import annotations

import asyncio
import json
import random
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from controller.features import PrefixCacheTracker, extract_features
from controller.routers import BaseRouter
from controller.schemas import ChatCompletionRequest, ChatMessage, TelemetryRecord
from serving.http_backend import HTTPInferenceCluster
from serving.mock_backend import MockInferenceCluster

SHARED_MARKET_CONTEXT = (
    "You are an intraday market-structure analyst. Below is the shared session state, "
    "limit order book summary, volatility regime table, and macro calendar for the current "
    "trading window. " + ("Order book depth and tick imbalance context. " * 140)
)


@dataclass
class WorkloadSpec:
    profile: str
    request: ChatCompletionRequest


SENTIMENT_SAMPLES: tuple[tuple[str, str, list[str]], ...] = (
    (
        "Quarterly revenue jumped 28% and operating margins hit a record high.",
        "positive",
        ["negative"],
    ),
    (
        "The company cut full-year guidance after a sharp drop in customer orders.",
        "negative",
        ["positive"],
    ),
    (
        "The board announced the annual shareholder meeting date with no policy changes.",
        "neutral",
        ["positive", "negative"],
    ),
)


def build_workload(num_requests: int, seed: int = 7) -> list[WorkloadSpec]:
    """Generate a balanced mix of 4 realistic LLM inference workload shapes with verifiable ground truth."""
    rng = random.Random(seed)
    profiles = ["prefill_heavy", "decode_heavy", "shared_prefix", "simple_fast"]
    specs: list[WorkloadSpec] = []

    for i in range(num_requests):
        profile = profiles[i % len(profiles)]
        if profile == "prefill_heavy":
            anomaly_tick = f"{900 + (i % 90)}.50"
            long_context = (
                f"Event batch #{i}: "
                + ("tick=104.25 vol=1200 spread=0.02 " * 130)
                + f"ANOMALY tick={anomaly_tick} vol=98000 spread=4.50 "
                + ("tick=104.25 vol=1200 spread=0.02 " * 130)
            )
            req = ChatCompletionRequest(
                messages=[
                    ChatMessage(
                        role="system",
                        content="Find the single ANOMALY entry and report its exact tick price and spread concisely.",
                    ),
                    ChatMessage(role="user", content=f"Analyze this event batch: {long_context}"),
                ],
                max_tokens=128,
                metadata={
                    "complexity": round(rng.uniform(0.65, 0.85), 2),
                    "expected_answer": anomaly_tick,
                    "expected_keywords": [anomaly_tick, "4.50"],
                },
            )
        elif profile == "decode_heavy":
            req = ChatCompletionRequest(
                messages=[
                    ChatMessage(role="system", content="You are a quantitative systems architect."),
                    ChatMessage(
                        role="user",
                        content=(
                            f"Request {i}: Derive step by step an optimal execution schedule "
                            "comparing Almgren-Chriss against adaptive VWAP under high volatility."
                        ),
                    ),
                ],
                max_tokens=768,
                metadata={
                    "complexity": round(rng.uniform(0.75, 0.95), 2),
                    "expected_keywords": ["almgren", "vwap", "volatility", "impact"],
                },
            )
        elif profile == "shared_prefix":
            req = ChatCompletionRequest(
                messages=[
                    ChatMessage(role="system", content=SHARED_MARKET_CONTEXT),
                    ChatMessage(
                        role="user",
                        content=f"Compare liquidity risk and spread impact for asset #{i % 10} over the next 15m.",
                    ),
                ],
                max_tokens=200,
                metadata={
                    "complexity": round(rng.uniform(0.55, 0.75), 2),
                    "expected_keywords": ["liquidity", "spread", "risk"],
                },
            )
        else:
            headline, label, forbidden = SENTIMENT_SAMPLES[i % len(SENTIMENT_SAMPLES)]
            req = ChatCompletionRequest(
                messages=[
                    ChatMessage(
                        role="user",
                        content=(
                            "Classify the sentiment as exactly one word (positive, negative, or neutral): "
                            f"{headline}"
                        ),
                    ),
                ],
                max_tokens=64,
                metadata={
                    "complexity": round(rng.uniform(0.15, 0.35), 2),
                    "expected_answer": label,
                    "forbidden_keywords": forbidden,
                },
            )
        specs.append(WorkloadSpec(profile=profile, request=req))
    return specs


async def run_mock_benchmark(
    router: BaseRouter,
    workload: list[WorkloadSpec],
    concurrency: int = 8,
    seed: int = 42,
) -> list[TelemetryRecord]:
    cluster = MockInferenceCluster(list(router.backends.values()), seed=seed)
    prefix_tracker = PrefixCacheTracker()
    sem = asyncio.Semaphore(concurrency)
    records: list[TelemetryRecord] = []

    async def handle_one(spec: WorkloadSpec) -> TelemetryRecord:
        async with sem:
            features = extract_features(
                spec.request, prefix_tracker, active_concurrency=concurrency
            )
            kv_util = cluster.get_kv_cache_util()
            decision = router.select(features, backend_kv_util=kv_util)
            gen = await cluster.generate(decision.backend_name, spec.request, features)
            router.update(
                backend_name=decision.backend_name,
                context_vector=features.to_context_vector(),
                quality_score=gen.quality_score,
                total_latency_ms=gen.total_latency_ms,
                cost_usd=gen.cost_usd,
            )
            return TelemetryRecord(
                request_id=str(uuid.uuid4()),
                backend_name=decision.backend_name,
                policy=decision.policy,
                workload_profile=spec.profile,
                prompt_tokens=features.prompt_tokens,
                output_tokens=gen.output_tokens,
                ttft_ms=gen.ttft_ms,
                tpot_ms=gen.tpot_ms,
                total_latency_ms=gen.total_latency_ms,
                cost_usd=gen.cost_usd,
                quality_score=gen.quality_score,
                kv_cache_util=gen.kv_cache_util,
            )

    tasks = [asyncio.create_task(handle_one(spec)) for spec in workload]
    records = await asyncio.gather(*tasks)
    return list(records)


async def run_http_benchmark(
    router: BaseRouter,
    workload: list[WorkloadSpec],
    concurrency: int = 2,
    residency_aware: bool = False,
) -> list[TelemetryRecord]:
    """Run a live end-to-end benchmark against real Ollama, vLLM, or SGLang HTTP servers."""
    cluster = HTTPInferenceCluster(list(router.backends.values()))
    prefix_tracker = PrefixCacheTracker()
    sem = asyncio.Semaphore(concurrency)

    async def handle_one(spec: WorkloadSpec) -> TelemetryRecord:
        async with sem:
            features = extract_features(
                spec.request, prefix_tracker, active_concurrency=concurrency
            )
            kv_util = await cluster.get_kv_cache_util()
            loaded = await cluster.get_loaded_models() if residency_aware else None
            decision = router.select(
                features, backend_kv_util=kv_util, loaded_backends=loaded
            )
            gen = await cluster.generate(
                decision.backend_name,
                spec.request,
                features,
                observed_kv_util=kv_util.get(decision.backend_name),
            )
            router.update(
                backend_name=decision.backend_name,
                context_vector=features.to_context_vector(),
                quality_score=gen.quality_score,
                total_latency_ms=gen.total_latency_ms,
                cost_usd=gen.cost_usd,
            )
            return TelemetryRecord(
                request_id=str(uuid.uuid4()),
                backend_name=decision.backend_name,
                policy=decision.policy,
                workload_profile=spec.profile,
                prompt_tokens=features.prompt_tokens,
                output_tokens=gen.output_tokens,
                ttft_ms=gen.ttft_ms,
                tpot_ms=gen.tpot_ms,
                total_latency_ms=gen.total_latency_ms,
                cost_usd=gen.cost_usd,
                quality_score=gen.quality_score,
                kv_cache_util=gen.kv_cache_util,
            )

    tasks = [asyncio.create_task(handle_one(spec)) for spec in workload]
    records = await asyncio.gather(*tasks)
    return list(records)


def summarize_records(records: list[TelemetryRecord]) -> dict[str, float | int]:
    latencies = np.array([r.total_latency_ms for r in records], dtype=np.float64)
    ttfts = np.array([r.ttft_ms for r in records], dtype=np.float64)
    tpots = np.array([r.tpot_ms for r in records], dtype=np.float64)
    qualities = np.array([r.quality_score for r in records], dtype=np.float64)
    costs = np.array([r.cost_usd for r in records], dtype=np.float64)
    total_out_tokens = sum(r.output_tokens for r in records)
    total_time_s = max(float(latencies.sum()) / 1000.0, 1e-6)

    return {
        "requests": len(records),
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
        "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "throughput_tok_s": round(total_out_tokens / total_time_s, 1),
        "avg_quality": round(float(qualities.mean()), 4),
        "total_cost_usd": round(float(costs.sum()), 5),
    }


def save_records_jsonl(records: list[TelemetryRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.model_dump()) + "\n")
