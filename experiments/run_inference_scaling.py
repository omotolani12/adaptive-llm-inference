from __future__ import annotations

import argparse
import asyncio

import numpy as np

from controller.features import PrefixCacheTracker, extract_features
from controller.routers import HeuristicAdaptiveRouter
from controller.test_time_compute import (
    ComputeBudget,
    allocate_compute_budget,
    run_best_of_n_http,
    run_best_of_n_mock,
)
from serving.http_backend import HTTPInferenceCluster, get_backends
from serving.mock_backend import MockInferenceCluster
from workload.generator import build_workload


async def evaluate_strategy(
    name: str,
    num_requests: int,
    concurrency: int,
    seed: int = 42,
    live: bool = False,
    preset: str = "vllm",
) -> dict[str, float | str]:
    backends = get_backends(preset)
    small_name = next((b.name for b in backends if b.tier == "small"), backends[0].name)
    large_name = next((b.name for b in backends if b.tier == "large"), backends[0].name)

    workload = build_workload(num_requests=num_requests, seed=7)
    mock_cluster = MockInferenceCluster(backends, seed=seed)
    http_cluster = HTTPInferenceCluster(backends)
    tracker = PrefixCacheTracker()
    router = HeuristicAdaptiveRouter(backends)
    sem = asyncio.Semaphore(concurrency)

    latencies: list[float] = []
    qualities: list[float] = []
    costs: list[float] = []
    samples_used: list[int] = []

    async def handle_one(spec) -> None:
        async with sem:
            features = extract_features(spec.request, tracker, active_concurrency=concurrency)
            if name == "large_best_of_1":
                backend = large_name
                budget = ComputeBudget(1, "single", "fixed_large_n1")
            elif name == "small_best_of_1":
                backend = small_name
                budget = ComputeBudget(1, "single", "fixed_small_n1")
            elif name == "small_best_of_4":
                backend = small_name
                budget = ComputeBudget(4, "verifier_rerank", "fixed_small_n4")
            else:  # adaptive_compute
                if features.complexity_score < 0.72:
                    backend = small_name
                    budget = allocate_compute_budget(features, max_n=4, strategy="verifier_rerank")
                else:
                    kv_util = (
                        await http_cluster.get_kv_cache_util()
                        if live
                        else mock_cluster.get_kv_cache_util()
                    )
                    decision = router.select(features, kv_util)
                    backend = decision.backend_name
                    budget = ComputeBudget(2, "verifier_rerank", "hard_task_large_n2")

            if live:
                res = await run_best_of_n_http(http_cluster, backend, spec.request, features, budget)
            else:
                res = await run_best_of_n_mock(mock_cluster, backend, spec.request, features, budget)
            latencies.append(res.wall_clock_latency_ms)
            qualities.append(res.winner.quality_score)
            costs.append(res.total_cost_usd)
            samples_used.append(res.num_samples)

    await asyncio.gather(*(handle_one(spec) for spec in workload))
    return {
        "strategy": name,
        "p50_ms": round(float(np.percentile(latencies, 50)), 1),
        "p95_ms": round(float(np.percentile(latencies, 95)), 1),
        "avg_quality": round(float(np.mean(qualities)), 4),
        "avg_samples": round(float(np.mean(samples_used)), 2),
        "total_cost_usd": round(float(np.sum(costs)), 5),
    }


async def main(
    num_requests: int,
    concurrency: int,
    live: bool = False,
    preset: str = "vllm",
) -> None:
    mode_label = f"LIVE ({preset})" if live else f"MOCK ({preset})"
    print(
        f"\nInference-Time Scaling Benchmark [{mode_label}] "
        f"({num_requests} requests, concurrency={concurrency})\n"
    )
    print("| Strategy | Avg N | Latency P50 (ms) | Latency P95 (ms) | Avg Quality | Total Cost ($) |")
    print("|---|---:|---:|---:|---:|---:|")
    for strat in ("large_best_of_1", "small_best_of_1", "small_best_of_4", "adaptive_compute"):
        r = await evaluate_strategy(
            strat,
            num_requests=num_requests,
            concurrency=concurrency,
            live=live,
            preset=preset,
        )
        print(
            f"| {r['strategy']} | {r['avg_samples']:.2f} | {r['p50_ms']:.1f} "
            f"| {r['p95_ms']:.1f} | {r['avg_quality']:.3f} | {r['total_cost_usd']:.5f} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark inference-time scaling (Best-of-N).")
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--live", action="store_true", help="Call real HTTP backends instead of mock.")
    parser.add_argument(
        "--preset",
        choices=("vllm", "ollama"),
        default="vllm",
        help="Backend pool preset (use 'ollama' for local Mac Qwen 3B + 7B).",
    )
    args = parser.parse_args()
    asyncio.run(main(args.requests, args.concurrency, args.live, args.preset))
