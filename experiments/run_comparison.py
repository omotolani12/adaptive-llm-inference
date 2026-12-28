from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from controller.routers import HeuristicAdaptiveRouter, LinUCBRouter, StaticRouter
from serving.http_backend import get_backends
from workload.generator import (
    build_workload,
    run_http_benchmark,
    run_mock_benchmark,
    save_records_jsonl,
    summarize_records,
)


async def main(
    num_requests: int,
    concurrency: int,
    out_dir: Path,
    live: bool = False,
    preset: str = "vllm",
) -> None:
    backends = get_backends(preset)
    default_large = next((b.name for b in backends if b.tier == "large"), backends[0].name)
    workload = build_workload(num_requests=num_requests, seed=7)
    routers = [
        StaticRouter(backends, default_backend=default_large),
        HeuristicAdaptiveRouter(backends),
        LinUCBRouter(backends, alpha=0.5),
    ]

    mode_label = f"LIVE ({preset})" if live else f"MOCK ({preset})"
    print(
        f"\nBenchmarking {num_requests} mixed requests [{mode_label}] at concurrency={concurrency}\n"
    )
    print(
        "| Policy | TTFT P50 (ms) | TPOT P50 (ms) | Latency P50 (ms) | Latency P95 (ms) | Avg Quality | Total Cost ($) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")

    for router in routers:
        if live:
            records = await run_http_benchmark(
                router=router,
                workload=workload,
                concurrency=concurrency,
            )
        else:
            records = await run_mock_benchmark(
                router=router,
                workload=workload,
                concurrency=concurrency,
                seed=42,
            )
        suffix = f"live_{preset}" if live else "mock"
        save_records_jsonl(
            records, out_dir / f"{router.policy_name}_{suffix}_c{concurrency}.jsonl"
        )
        s = summarize_records(records)
        print(
            f"| {router.policy_name} | {s['ttft_p50_ms']:.1f} | {s['tpot_p50_ms']:.1f} "
            f"| {s['latency_p50_ms']:.1f} | {s['latency_p95_ms']:.1f} "
            f"| {s['avg_quality']:.3f} | {s['total_cost_usd']:.5f} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare static vs heuristic vs bandit routers.")
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/results"))
    parser.add_argument("--live", action="store_true", help="Call real HTTP backends instead of mock.")
    parser.add_argument(
        "--preset",
        choices=("vllm", "ollama"),
        default="vllm",
        help="Backend pool preset (use 'ollama' for local Mac Qwen 3B + 7B).",
    )
    args = parser.parse_args()
    asyncio.run(main(args.requests, args.concurrency, args.out_dir, args.live, args.preset))
