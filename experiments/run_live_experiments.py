from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import httpx
import numpy as np

from controller.routers import (
    HeuristicAdaptiveRouter,
    LinUCBRouter,
    StaticRouter,
    compute_reward,
)
from serving.http_backend import OLLAMA_BACKENDS
from workload.generator import (
    build_reasoning_gap_workload,
    build_workload,
    run_http_benchmark,
    save_records_jsonl,
    summarize_records,
)

DEFAULT_SEEDS = (101, 202, 303)


def warm_ollama_model(model_id: str, base_url: str = "http://localhost:11434/v1") -> None:
    httpx.post(
        f"{base_url}/chat/completions",
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2,
            "temperature": 0.0,
        },
        timeout=60.0,
    )


async def run_suite(
    suite: str,
    seeds: tuple[int, ...],
    num_requests: int,
    concurrency: int,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if suite == "standard":
        policies = [
            ("static_7b", lambda: StaticRouter(OLLAMA_BACKENDS, default_backend="ollama_7b_default"), False, "qwen2.5:7b"),
            ("static_3b", lambda: StaticRouter(OLLAMA_BACKENDS, default_backend="ollama_3b_fast"), False, "qwen2.5:3b"),
            ("heuristic_naive", lambda: HeuristicAdaptiveRouter(OLLAMA_BACKENDS), False, "qwen2.5:7b"),
            ("heuristic_residency", lambda: HeuristicAdaptiveRouter(OLLAMA_BACKENDS), True, "qwen2.5:7b"),
            ("linucb_naive", lambda: LinUCBRouter(OLLAMA_BACKENDS, alpha=0.6, switching_penalty=0.0), False, "qwen2.5:7b"),
            ("linucb_residency", lambda: LinUCBRouter(OLLAMA_BACKENDS, alpha=0.6, switching_penalty=0.25), True, "qwen2.5:7b"),
        ]
        make_workload = lambda s: build_workload(num_requests=num_requests, seed=s)
    elif suite == "reasoning_gap":
        policies = [
            ("static_7b", lambda: StaticRouter(OLLAMA_BACKENDS, default_backend="ollama_7b_default"), False, "qwen2.5:7b"),
            ("static_3b", lambda: StaticRouter(OLLAMA_BACKENDS, default_backend="ollama_3b_fast"), False, "qwen2.5:3b"),
            ("heuristic_residency", lambda: HeuristicAdaptiveRouter(OLLAMA_BACKENDS), True, "qwen2.5:3b"),
            ("linucb_residency", lambda: LinUCBRouter(OLLAMA_BACKENDS, alpha=0.6, switching_penalty=0.25), True, "qwen2.5:3b"),
        ]
        make_workload = lambda s: build_reasoning_gap_workload(num_requests=num_requests, seed=s, grouped=True)
    else:
        raise ValueError(f"Unknown suite: {suite}")

    for name, make_router, res_aware, init_model in policies:
        trials = []
        for idx, seed in enumerate(seeds, start=1):
            warm_ollama_model(init_model)
            workload = make_workload(seed)
            records = await run_http_benchmark(
                router=make_router(),
                workload=workload,
                concurrency=concurrency,
                residency_aware=res_aware,
            )
            save_records_jsonl(records, out_dir / f"{name}_trial{idx}_seed{seed}.jsonl")
            s = summarize_records(records)
            s["avg_reward"] = round(
                float(
                    np.mean(
                        [
                            compute_reward(r.quality_score, r.total_latency_ms, r.cost_usd)
                            for r in records
                        ]
                    )
                ),
                4,
            )
            trials.append(s)

        print(
            f"{name:20s} | lat_p50={np.median([t['latency_p50_ms'] for t in trials]):7.1f}ms "
            f"| ttft_p50={np.median([t['ttft_p50_ms'] for t in trials]):6.1f}ms "
            f"| q={np.median([t['avg_quality'] for t in trials]):.3f} "
            f"| cost=${np.median([t['total_cost_usd'] for t in trials]):.5f} "
            f"| rew={np.median([t['avg_reward'] for t in trials]):+.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible multi-seed live Ollama experiments.")
    parser.add_argument("--suite", choices=["standard", "reasoning_gap"], default="standard")
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or Path(f"experiments/results/live_{args.suite}")
    asyncio.run(
        run_suite(
            suite=args.suite,
            seeds=tuple(args.seeds),
            num_requests=args.requests,
            concurrency=args.concurrency,
            out_dir=out_dir,
        )
    )


if __name__ == "__main__":
    main()
