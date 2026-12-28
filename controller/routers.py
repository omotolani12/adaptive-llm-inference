from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from controller.schemas import BackendProfile, RequestFeatures, RoutingDecision


def compute_reward(
    quality_score: float,
    total_latency_ms: float,
    cost_usd: float,
    latency_sla_ms: float = 1500.0,
    alpha_latency: float = 0.35,
    beta_cost: float = 0.25,
) -> float:
    """Scalar reward trading off output quality against latency SLA and inference cost."""
    latency_penalty = min(total_latency_ms / max(latency_sla_ms, 1.0), 2.5)
    # Scale cost to ~[0, 1] for typical single-request costs ($0.0001 - $0.005).
    cost_penalty = min(cost_usd / 0.002, 2.5)
    return float(quality_score - alpha_latency * latency_penalty - beta_cost * cost_penalty)


class BaseRouter(ABC):
    policy_name: str = "base"

    def __init__(self, backends: Sequence[BackendProfile]) -> None:
        if not backends:
            raise ValueError("At least one backend profile is required.")
        self.backends = {b.name: b for b in backends}
        self.backend_names = [b.name for b in backends]

    @abstractmethod
    def select(
        self,
        features: RequestFeatures,
        backend_kv_util: dict[str, float] | None = None,
        loaded_backends: set[str] | None = None,
    ) -> RoutingDecision:
        raise NotImplementedError

    def update(
        self,
        backend_name: str,
        context_vector: list[float],
        quality_score: float,
        total_latency_ms: float,
        cost_usd: float,
    ) -> float:
        return compute_reward(quality_score, total_latency_ms, cost_usd)


class StaticRouter(BaseRouter):
    """Baseline router sending every request to a single fixed backend."""

    policy_name = "static"

    def __init__(
        self,
        backends: Sequence[BackendProfile],
        default_backend: str | None = None,
    ) -> None:
        super().__init__(backends)
        self.default_backend = default_backend or self.backend_names[0]
        if self.default_backend not in self.backends:
            raise ValueError(f"Unknown default_backend: {self.default_backend}")

    def select(
        self,
        features: RequestFeatures,
        backend_kv_util: dict[str, float] | None = None,
        loaded_backends: set[str] | None = None,
    ) -> RoutingDecision:
        return RoutingDecision(
            backend_name=self.default_backend,
            policy=self.policy_name,
            reason="static_baseline",
            features=features,
        )


class HeuristicAdaptiveRouter(BaseRouter):
    """Workload-aware rule-based router using request shape and KV-cache pressure."""

    policy_name = "heuristic"

    def select(
        self,
        features: RequestFeatures,
        backend_kv_util: dict[str, float] | None = None,
        loaded_backends: set[str] | None = None,
    ) -> RoutingDecision:
        kv_util = backend_kv_util or {}
        small_backends = [b.name for b in self.backends.values() if b.tier == "small"]
        prefix_backends = [
            b.name for b in self.backends.values() if b.supports_prefix_cache
        ]
        large_prefix_backends = [
            b.name
            for b in self.backends.values()
            if b.supports_prefix_cache and b.tier == "large"
        ]
        spec_backends = [
            b.name for b in self.backends.values() if b.supports_speculative
        ]
        default_large = next(
            (b.name for b in self.backends.values() if b.tier == "large"),
            self.backend_names[0],
        )

        # 1. Simple tasks or severe KV-cache saturation -> offload to small fast model,
        # unless residency info shows the large model is already warm and the small model
        # is cold (avoiding a multi-second model swap for short requests).
        large_pressure = kv_util.get(default_large, 0.0)
        if small_backends and (
            features.complexity_score < 0.45
            or (large_pressure > 0.80 and features.complexity_score < 0.70)
        ):
            small_name = small_backends[0]
            if (
                loaded_backends is not None
                and large_pressure <= 0.80
                and default_large in loaded_backends
                and small_name not in loaded_backends
                and features.max_output_tokens <= 128
            ):
                return RoutingDecision(
                    backend_name=default_large,
                    policy=self.policy_name,
                    reason="residency_keep_warm",
                    features=features,
                )
            reason = (
                "kv_pressure_offload"
                if large_pressure > 0.80
                else "low_complexity_small_tier"
            )
            return RoutingDecision(
                backend_name=small_name,
                policy=self.policy_name,
                reason=reason,
                features=features,
            )

        # 2. Repeated context / shared prefix -> prefix-cached engine.
        # Rule 1 already offloaded low-complexity prompts, so prefer a large-tier
        # prefix-cached backend to avoid downgrading repeated hard prompts to small tier.
        if features.prefix_cache_hit and prefix_backends:
            chosen_prefix = (
                large_prefix_backends[0] if large_prefix_backends else prefix_backends[0]
            )
            return RoutingDecision(
                backend_name=chosen_prefix,
                policy=self.policy_name,
                reason="prefix_cache_hit",
                features=features,
            )

        # 3. Decode-heavy low-to-medium concurrency -> speculative decoding.
        if (
            features.is_decode_heavy
            and features.active_concurrency <= 16
            and spec_backends
        ):
            return RoutingDecision(
                backend_name=spec_backends[0],
                policy=self.policy_name,
                reason="decode_heavy_speculative",
                features=features,
            )

        return RoutingDecision(
            backend_name=default_large,
            policy=self.policy_name,
            reason="default_large_tier",
            features=features,
        )


class LinUCBRouter(BaseRouter):
    """Disjoint LinUCB contextual bandit learning online routing from observed rewards."""

    policy_name = "bandit"

    def __init__(
        self,
        backends: Sequence[BackendProfile],
        context_dim: int = 8,
        alpha: float = 0.6,
        ridge: float = 1.0,
        switching_penalty: float = 0.0,
    ) -> None:
        super().__init__(backends)
        self.context_dim = context_dim
        self.alpha = alpha
        self.switching_penalty = switching_penalty
        self._A = {
            name: ridge * np.eye(context_dim, dtype=np.float64)
            for name in self.backend_names
        }
        self._b = {
            name: np.zeros((context_dim, 1), dtype=np.float64)
            for name in self.backend_names
        }
        self.pulls = {name: 0 for name in self.backend_names}

    def select(
        self,
        features: RequestFeatures,
        backend_kv_util: dict[str, float] | None = None,
        loaded_backends: set[str] | None = None,
    ) -> RoutingDecision:
        x = np.asarray(features.to_context_vector(), dtype=np.float64).reshape(-1, 1)
        best_name = self.backend_names[0]
        best_ucb = -float("inf")

        for name in self.backend_names:
            A_inv = np.linalg.inv(self._A[name])
            theta = A_inv @ self._b[name]
            mean = float((theta.T @ x).item())
            uncertainty = float(np.sqrt((x.T @ A_inv @ x).item()))
            swap_pen = (
                self.switching_penalty
                if (loaded_backends and name not in loaded_backends)
                else 0.0
            )
            ucb = mean + self.alpha * uncertainty - swap_pen
            if ucb > best_ucb:
                best_ucb = ucb
                best_name = name

        self.pulls[best_name] += 1
        return RoutingDecision(
            backend_name=best_name,
            policy=self.policy_name,
            reason=f"linucb_score={best_ucb:.3f}",
            features=features,
        )

    def update(
        self,
        backend_name: str,
        context_vector: list[float],
        quality_score: float,
        total_latency_ms: float,
        cost_usd: float,
    ) -> float:
        reward = compute_reward(quality_score, total_latency_ms, cost_usd)
        x = np.asarray(context_vector, dtype=np.float64).reshape(-1, 1)
        self._A[backend_name] = self._A[backend_name] + (x @ x.T)
        self._b[backend_name] = self._b[backend_name] + reward * x
        return reward
