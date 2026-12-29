from __future__ import annotations

import asyncio
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Literal

from controller.schemas import ChatCompletionRequest, RequestFeatures
from serving.http_backend import HTTPInferenceCluster, score_response_quality
from serving.mock_backend import MockInferenceCluster

SelectionStrategy = Literal["single", "majority_vote", "verifier_rerank"]


@dataclass(frozen=True)
class ComputeBudget:
    num_samples: int
    strategy: SelectionStrategy
    reason: str


@dataclass
class CandidateResponse:
    content: str
    extracted_answer: str
    verifier_score: float
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float
    cost_usd: float
    quality_score: float


@dataclass
class BestOfNResult:
    winner: CandidateResponse
    num_samples: int
    strategy: SelectionStrategy
    wall_clock_latency_ms: float
    total_cost_usd: float
    candidates: list[CandidateResponse] | None = None


def allocate_compute_budget(
    features: RequestFeatures,
    max_n: int = 4,
    strategy: SelectionStrategy = "verifier_rerank",
) -> ComputeBudget:
    """Dynamically allocate inference-time compute (N parallel samples) from complexity & load."""
    if features.complexity_score < 0.45:
        return ComputeBudget(num_samples=1, strategy="single", reason="low_complexity_single_pass")

    # Under heavy concurrency, cap parallel sampling to protect tail latency.
    if features.active_concurrency >= 24:
        return ComputeBudget(
            num_samples=min(2, max_n),
            strategy=strategy,
            reason="high_concurrency_capped_sampling",
        )

    if features.complexity_score >= 0.72:
        return ComputeBudget(
            num_samples=max_n,
            strategy=strategy,
            reason="high_complexity_best_of_n",
        )

    return ComputeBudget(
        num_samples=min(2, max_n),
        strategy=strategy,
        reason="medium_complexity_dual_sample",
    )


def select_best_candidate(
    candidates: list[CandidateResponse],
    strategy: SelectionStrategy,
) -> CandidateResponse:
    if not candidates:
        raise ValueError("candidates must not be empty")
    if len(candidates) == 1 or strategy == "single":
        return candidates[0]

    if strategy == "majority_vote":
        counts = Counter(c.extracted_answer for c in candidates)
        top_answer, _ = counts.most_common(1)[0]
        matching = [c for c in candidates if c.extracted_answer == top_answer]
        return max(matching, key=lambda c: c.verifier_score)

    # verifier_rerank: pick highest verifier score
    return max(candidates, key=lambda c: c.verifier_score)


def default_mock_verifier(candidate_quality: float, noise: float = 0.0) -> float:
    """Proxy verifier score (replace with deterministic code/math verifier or reward model)."""
    return max(0.0, min(1.0, candidate_quality + noise))


async def run_best_of_n_mock(
    cluster: MockInferenceCluster,
    backend_name: str,
    request: ChatCompletionRequest,
    features: RequestFeatures,
    budget: ComputeBudget,
    verifier_fn: Callable[[float, float], float] = default_mock_verifier,
    simulate_sleep: bool = False,
) -> BestOfNResult:
    """Run N parallel candidate samples and pick the winner via majority vote or verifier."""

    async def sample_one(idx: int) -> CandidateResponse:
        gen = await cluster.generate(
            backend_name=backend_name,
            request=request,
            features=features,
            simulate_sleep=simulate_sleep,
        )
        # Parallel sampling introduces sample diversity so Best-of-N can surface higher-quality draws.
        diversity_shift = cluster.rng.gauss(0.0, 0.075) if budget.num_samples > 1 else 0.0
        sample_quality = max(0.1, min(0.99, gen.quality_score + diversity_shift))
        verifier_noise = cluster.rng.gauss(0.0, 0.02)
        v_score = verifier_fn(sample_quality, verifier_noise)
        answer_bucket = "correct" if sample_quality >= 0.78 else f"alt_{idx}"
        return CandidateResponse(
            content=gen.content,
            extracted_answer=answer_bucket,
            verifier_score=round(v_score, 4),
            ttft_ms=gen.ttft_ms,
            tpot_ms=gen.tpot_ms,
            total_latency_ms=gen.total_latency_ms,
            cost_usd=gen.cost_usd,
            quality_score=round(sample_quality, 4),
        )

    candidates = list(
        await asyncio.gather(*(sample_one(i) for i in range(budget.num_samples)))
    )
    winner = select_best_candidate(candidates, budget.strategy)

    # Parallel wall-clock latency is the slowest sample + lightweight verifier overhead.
    verifier_overhead_ms = 12.0 * budget.num_samples if budget.num_samples > 1 else 0.0
    wall_clock_ms = max(c.total_latency_ms for c in candidates) + verifier_overhead_ms
    total_cost_usd = sum(c.cost_usd for c in candidates)

    return BestOfNResult(
        winner=winner,
        num_samples=budget.num_samples,
        strategy=budget.strategy,
        wall_clock_latency_ms=round(wall_clock_ms, 2),
        total_cost_usd=round(total_cost_usd, 6),
    )


_GROUND_TRUTH_KEYS = ("expected_answer", "expected_keywords", "forbidden_keywords")


def _strip_ground_truth(request: ChatCompletionRequest) -> ChatCompletionRequest:
    """Remove answer-key metadata so candidate selection is strictly blind to ground truth."""
    if not request.metadata or not any(k in request.metadata for k in _GROUND_TRUTH_KEYS):
        return request
    blind_meta = {k: v for k, v in request.metadata.items() if k not in _GROUND_TRUTH_KEYS}
    return request.model_copy(update={"metadata": blind_meta})


def extract_answer_key(content: str) -> str:
    """Extract normalized final answer for blind majority voting (self-consistency)."""
    matches = re.findall(r"final\s*:\s*\$?([^\s,\n]+)", content, re.IGNORECASE)
    if matches:
        ans = matches[-1].lower().strip("*`.,;:()!")
        return ans.replace(",", "")[:64]
    lines = [ln.strip() for ln in content.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    last = re.sub(r"[^a-z0-9\./\-\s]", "", lines[-1].lower()).strip()
    return last[:64]


async def run_best_of_n_http(
    cluster: HTTPInferenceCluster,
    backend_name: str,
    request: ChatCompletionRequest,
    features: RequestFeatures,
    budget: ComputeBudget,
) -> BestOfNResult:
    """Run N parallel real streaming HTTP calls and pick the winner blind to ground truth."""
    sample_temp = max(request.temperature, 0.7) if budget.num_samples > 1 else request.temperature
    blind_request = _strip_ground_truth(request)

    async def sample_one() -> CandidateResponse:
        gen = await cluster.generate(
            backend_name=backend_name,
            request=blind_request,
            features=features,
            temperature_override=sample_temp,
        )
        return CandidateResponse(
            content=gen.content,
            extracted_answer=extract_answer_key(gen.content),
            verifier_score=gen.quality_score,
            ttft_ms=gen.ttft_ms,
            tpot_ms=gen.tpot_ms,
            total_latency_ms=gen.total_latency_ms,
            cost_usd=gen.cost_usd,
            quality_score=gen.quality_score,
        )

    t0 = time.perf_counter()
    candidates = list(
        await asyncio.gather(*(sample_one() for _ in range(budget.num_samples)))
    )
    winner = select_best_candidate(candidates, budget.strategy)
    # Post-hoc evaluation: score the chosen winner against ground truth only AFTER selection.
    winner.quality_score = score_response_quality(winner.content, request, features)
    wall_clock_ms = (time.perf_counter() - t0) * 1000.0
    total_cost_usd = sum(c.cost_usd for c in candidates)

    return BestOfNResult(
        winner=winner,
        num_samples=budget.num_samples,
        strategy=budget.strategy,
        wall_clock_latency_ms=round(wall_clock_ms, 2),
        total_cost_usd=round(total_cost_usd, 6),
        candidates=candidates,
    )
