from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from controller.app import app
from controller.features import PrefixCacheTracker, extract_features
from controller.schemas import ChatCompletionRequest, ChatMessage
from controller.test_time_compute import (
    CandidateResponse,
    ComputeBudget,
    allocate_compute_budget,
    run_best_of_n_mock,
    select_best_candidate,
)
from serving.mock_backend import DEFAULT_BACKENDS, MockInferenceCluster


def test_allocate_compute_budget_scales_with_complexity_and_load() -> None:
    tracker = PrefixCacheTracker()
    easy = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Tag sentiment.")],
        max_tokens=32,
        metadata={"complexity": 0.2},
    )
    hard = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Derive multi-step risk strategy.")],
        max_tokens=512,
        metadata={"complexity": 0.85},
    )

    b_easy = allocate_compute_budget(extract_features(easy, tracker, active_concurrency=4))
    b_hard = allocate_compute_budget(extract_features(hard, tracker, active_concurrency=4))
    b_hard_busy = allocate_compute_budget(extract_features(hard, tracker, active_concurrency=32))

    assert b_easy.num_samples == 1
    assert b_hard.num_samples == 4
    assert b_hard_busy.num_samples == 2


def test_select_best_candidate_majority_vote_and_verifier() -> None:
    c1 = CandidateResponse("a", "42", 0.70, 50, 10, 200, 0.001, 0.75)
    c2 = CandidateResponse("b", "42", 0.85, 50, 10, 210, 0.001, 0.88)
    c3 = CandidateResponse("c", "99", 0.92, 50, 10, 190, 0.001, 0.90)

    assert select_best_candidate([c1, c2, c3], "majority_vote").extracted_answer == "42"
    assert select_best_candidate([c1, c2, c3], "verifier_rerank").extracted_answer == "99"


@pytest.mark.asyncio
async def test_best_of_4_improves_quality_over_single_sample() -> None:
    tracker = PrefixCacheTracker()
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Compare volatility regimes.")],
        max_tokens=256,
        metadata={"complexity": 0.8},
    )
    features = extract_features(req, tracker, active_concurrency=4)

    q1, q4 = [], []
    for seed in range(25):
        c1 = MockInferenceCluster(DEFAULT_BACKENDS, seed=seed)
        c4 = MockInferenceCluster(DEFAULT_BACKENDS, seed=seed)
        r1 = await run_best_of_n_mock(
            c1, "sglang_3b_fast", req, features, ComputeBudget(1, "single", "n1")
        )
        r4 = await run_best_of_n_mock(
            c4, "sglang_3b_fast", req, features, ComputeBudget(4, "verifier_rerank", "n4")
        )
        q1.append(r1.winner.quality_score)
        q4.append(r4.winner.quality_score)

    assert sum(q4) / len(q4) > sum(q1) / len(q1)


def test_fastapi_adaptive_compute_metadata() -> None:
    client = TestClient(app)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Derive optimal execution schedule."}],
            "max_tokens": 256,
            "metadata": {"complexity": 0.85, "adaptive_compute": True},
        },
    )
    assert resp.status_code == 200
    routing = resp.json()["routing"]
    assert routing["samples_generated"] == 4
    assert routing["compute_strategy"] == "verifier_rerank"
