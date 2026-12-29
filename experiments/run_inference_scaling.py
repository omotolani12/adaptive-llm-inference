from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx
import numpy as np

from controller.features import PrefixCacheTracker, extract_features
from controller.routers import HeuristicAdaptiveRouter
from controller.schemas import ChatCompletionRequest, ChatMessage
from controller.test_time_compute import (
    ComputeBudget,
    allocate_compute_budget,
    run_best_of_n_http,
    run_best_of_n_mock,
)
from serving.http_backend import HTTPInferenceCluster, get_backends
from serving.mock_backend import MockInferenceCluster
from workload.generator import HARD_REASONING_SAMPLES, WorkloadSpec, build_workload


def build_hard_reasoning_only(num_requests: int) -> list[WorkloadSpec]:
    specs: list[WorkloadSpec] = []
    for i in range(num_requests):
        prompt, expected = HARD_REASONING_SAMPLES[i % len(HARD_REASONING_SAMPLES)]
        specs.append(
            WorkloadSpec(
                profile="hard_reasoning",
                request=ChatCompletionRequest(
                    messages=[ChatMessage(role="user", content=prompt)],
                    max_tokens=260,
                    temperature=0.0,
                    metadata={"complexity": 0.85, "expected_answer": expected},
                ),
            )
        )
    return specs


def warm_ollama_model(model_id: str) -> None:
    httpx.post(
        "http://localhost:11434/v1/chat/completions",
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2,
            "temperature": 0.0,
        },
        timeout=60.0,
    )


async def evaluate_strategy(
    name: str,
    num_requests: int,
    concurrency: int,
    seed: int = 42,
    live: bool = False,
    preset: str = "vllm",
    workload_kind: str = "reasoning",
    save_dir: Path | None = None,
) -> dict[str, float | str]:
    backends = get_backends(preset)
    small_backend = next((b for b in backends if b.tier == "small"), backends[0])
    large_backend = next((b for b in backends if b.tier == "large"), backends[0])
    small_name = small_backend.name
    large_name = large_backend.name

    if live and preset == "ollama":
        if name.startswith("small_"):
            warm_ollama_model(small_backend.model_id)
        elif name.startswith("large_"):
            warm_ollama_model(large_backend.model_id)

    workload = (
        build_hard_reasoning_only(num_requests)
        if workload_kind == "reasoning"
        else build_workload(num_requests=num_requests, seed=7)
    )
    mock_cluster = MockInferenceCluster(backends, seed=seed)
    http_cluster = HTTPInferenceCluster(backends)
    tracker = PrefixCacheTracker()
    router = HeuristicAdaptiveRouter(backends)
    sem = asyncio.Semaphore(concurrency)

    latencies: list[float] = []
    qualities: list[float] = []
    costs: list[float] = []
    samples_used: list[int] = []
    raw_rows: list[dict[str, object]] = []

    async def handle_one(idx: int, spec: WorkloadSpec) -> None:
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
                budget = ComputeBudget(4, "majority_vote", "fixed_small_n4_self_consistency")
            elif name == "large_best_of_4":
                backend = large_name
                budget = ComputeBudget(4, "majority_vote", "fixed_large_n4_self_consistency")
            else:  # adaptive_compute
                if features.complexity_score < 0.72:
                    backend = small_name
                    budget = allocate_compute_budget(features, max_n=4, strategy="majority_vote")
                else:
                    kv_util = (
                        await http_cluster.get_kv_cache_util()
                        if live
                        else mock_cluster.get_kv_cache_util()
                    )
                    decision = router.select(features, kv_util)
                    backend = decision.backend_name
                    budget = ComputeBudget(2, "majority_vote", "hard_task_large_n2")

            if live:
                res = await run_best_of_n_http(http_cluster, backend, spec.request, features, budget)
            else:
                res = await run_best_of_n_mock(mock_cluster, backend, spec.request, features, budget)
            latencies.append(res.wall_clock_latency_ms)
            qualities.append(res.winner.quality_score)
            costs.append(res.total_cost_usd)
            samples_used.append(res.num_samples)
            raw_rows.append(
                {
                    "index": idx,
                    "strategy": name,
                    "backend": backend,
                    "num_samples": res.num_samples,
                    "selection_strategy": res.strategy,
                    "wall_clock_latency_ms": res.wall_clock_latency_ms,
                    "total_cost_usd": res.total_cost_usd,
                    "winner_extracted_answer": res.winner.extracted_answer,
                    "winner_quality_score": res.winner.quality_score,
                    "expected_answer": spec.request.metadata.get("expected_answer"),
                    "candidates": [
                        {
                            "extracted_answer": c.extracted_answer,
                            "blind_verifier_score": c.verifier_score,
                            "latency_ms": c.total_latency_ms,
                            "cost_usd": c.cost_usd,
                        }
                        for c in (res.candidates or [res.winner])
                    ],
                }
            )

    await asyncio.gather(*(handle_one(i, spec) for i, spec in enumerate(workload)))

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_dir / f"{name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in sorted(raw_rows, key=lambda r: int(r["index"])):
                f.write(json.dumps(row) + "\n")

    correct = sum(1 for q in qualities if q >= 0.90)
    return {
        "strategy": name,
        "p50_ms": round(float(np.percentile(latencies, 50)), 1),
        "p95_ms": round(float(np.percentile(latencies, 95)), 1),
        "avg_quality": round(float(np.mean(qualities)), 4),
        "exact_pass": f"{correct}/{len(qualities)}",
        "avg_samples": round(float(np.mean(samples_used)), 2),
        "total_cost_usd": round(float(np.sum(costs)), 5),
    }


async def main(
    num_requests: int,
    concurrency: int,
    live: bool = False,
    preset: str = "vllm",
    workload_kind: str = "reasoning",
    save_dir: Path | None = None,
) -> None:
    mode_label = f"LIVE ({preset})" if live else f"MOCK ({preset})"
    print(
        f"\nInference-Time Scaling Benchmark [{mode_label}] "
        f"({num_requests} requests, concurrency={concurrency}, workload={workload_kind})\n"
    )
    print("| Strategy | Avg N | Latency P50 (ms) | Latency P95 (ms) | Exact Pass | Avg Quality | Total Cost ($) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for strat in ("small_best_of_1", "small_best_of_4", "large_best_of_1"):
        r = await evaluate_strategy(
            strat,
            num_requests=num_requests,
            concurrency=concurrency,
            live=live,
            preset=preset,
            workload_kind=workload_kind,
            save_dir=save_dir,
        )
        print(
            f"| {r['strategy']} | {r['avg_samples']:.2f} | {r['p50_ms']:.1f} "
            f"| {r['p95_ms']:.1f} | {r['exact_pass']} | {r['avg_quality']:.3f} | {r['total_cost_usd']:.5f} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark inference-time scaling (Best-of-N).")
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--live", action="store_true", help="Call real HTTP backends instead of mock.")
    parser.add_argument("--preset", choices=("vllm", "ollama"), default="ollama")
    parser.add_argument("--workload", choices=("reasoning", "mixed"), default="reasoning")
    parser.add_argument("--save-dir", type=Path, default=Path("experiments/results/exp_best_of_n"))
    args = parser.parse_args()
    asyncio.run(
        main(
            num_requests=args.requests,
            concurrency=args.concurrency,
            live=args.live,
            preset=args.preset,
            workload_kind=args.workload,
            save_dir=args.save_dir,
        )
    )
