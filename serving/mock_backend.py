from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

from controller.schemas import BackendProfile, ChatCompletionRequest, RequestFeatures


DEFAULT_BACKENDS: list[BackendProfile] = [
    BackendProfile(
        name="vllm_7b_default",
        engine="vllm",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        base_url="http://localhost:8001/v1",
        cost_per_1m_tokens=0.60,
        supports_prefix_cache=False,
        supports_speculative=False,
        tier="large",
    ),
    BackendProfile(
        name="vllm_7b_prefix",
        engine="vllm",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        base_url="http://localhost:8002/v1",
        cost_per_1m_tokens=0.62,
        supports_prefix_cache=True,
        supports_speculative=False,
        tier="large",
    ),
    BackendProfile(
        name="vllm_7b_speculative",
        engine="vllm",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        base_url="http://localhost:8003/v1",
        cost_per_1m_tokens=0.72,
        supports_prefix_cache=False,
        supports_speculative=True,
        tier="large",
    ),
    BackendProfile(
        name="sglang_3b_fast",
        engine="sglang",
        model_id="Qwen/Qwen2.5-3B-Instruct",
        base_url="http://localhost:8004/v1",
        cost_per_1m_tokens=0.18,
        supports_prefix_cache=True,
        supports_speculative=False,
        tier="small",
        architecture="dense",
    ),
    BackendProfile(
        name="vllm_moe_14b_a2_7b",
        engine="vllm",
        model_id="Qwen/Qwen1.5-MoE-A2.7B-Chat",
        base_url="http://localhost:8005/v1",
        cost_per_1m_tokens=0.35,
        supports_prefix_cache=True,
        supports_speculative=False,
        tier="large",
        architecture="moe",
    ),
]


@dataclass
class SimulatedGeneration:
    content: str
    output_tokens: int
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float
    cost_usd: float
    quality_score: float
    kv_cache_util: float


class MockInferenceCluster:
    """Simulates realistic TTFT/TPOT, prefix caching, speculative decoding, and KV pressure."""

    def __init__(self, backends: list[BackendProfile] | None = None, seed: int = 42) -> None:
        self.backends = {b.name: b for b in (backends or DEFAULT_BACKENDS)}
        self.rng = random.Random(seed)
        self._inflight = {name: 0 for name in self.backends}

    def get_kv_cache_util(self) -> dict[str, float]:
        return {
            name: min(0.98, 0.10 + self._inflight[name] * 0.045)
            for name in self.backends
        }

    async def generate(
        self,
        backend_name: str,
        request: ChatCompletionRequest,
        features: RequestFeatures,
        simulate_sleep: bool = False,
    ) -> SimulatedGeneration:
        profile = self.backends[backend_name]
        self._inflight[backend_name] += 1
        try:
            conc = max(1, features.active_concurrency, self._inflight[backend_name])
            # MoE holds all experts in VRAM -> higher baseline memory footprint than dense models.
            base_kv_offset = 0.25 if profile.architecture == "moe" else 0.10
            kv_util = min(0.98, base_kv_offset + conc * 0.045)

            # Prefill latency (TTFT): MoE activates only ~2.7B params/token -> fast prefill like small tier.
            if profile.architecture == "moe":
                base_prefill_ms, prefill_per_1k = 36.0, 24.0
            elif profile.tier == "small":
                base_prefill_ms, prefill_per_1k = 28.0, 18.0
            else:
                base_prefill_ms, prefill_per_1k = 65.0, 55.0

            effective_prompt_k = features.prompt_tokens / 1000.0
            if profile.supports_prefix_cache and features.prefix_cache_hit:
                effective_prompt_k *= 0.30
            queue_factor = 1.0 + max(0, conc - 4) * 0.08
            ttft_ms = (base_prefill_ms + prefill_per_1k * effective_prompt_k) * queue_factor

            # Decode latency (TPOT): MoE has low active FLOPs (fast decode) with slight router overhead.
            if profile.architecture == "moe":
                base_tpot_ms = 7.8
            elif profile.tier == "small":
                base_tpot_ms = 6.0
            else:
                base_tpot_ms = 14.5
            if profile.supports_speculative:
                if conc <= 12:
                    base_tpot_ms *= 0.58
                else:
                    base_tpot_ms *= 1.18
            tpot_ms = base_tpot_ms * (1.0 + max(0, conc - 8) * 0.03)

            # Add realistic jitter
            ttft_ms *= self.rng.uniform(0.92, 1.08)
            tpot_ms *= self.rng.uniform(0.93, 1.07)

            output_tokens = max(16, int(request.max_tokens * self.rng.uniform(0.65, 0.95)))
            total_latency_ms = ttft_ms + tpot_ms * output_tokens

            if simulate_sleep:
                await asyncio.sleep(min(total_latency_ms / 10000.0, 0.05))

            effective_prompt_tokens = int(effective_prompt_k * 1000.0)
            billed_tokens = effective_prompt_tokens + output_tokens
            cost_usd = (billed_tokens / 1_000_000.0) * profile.cost_per_1m_tokens

            # Quality: small tier matches large tier on simple queries, drops on high-complexity reasoning.
            if profile.tier == "large":
                quality = 0.92 - 0.05 * features.complexity_score + self.rng.uniform(-0.02, 0.02)
            else:
                complexity_gap = max(0.0, features.complexity_score - 0.42)
                quality = 0.90 - 0.65 * complexity_gap + self.rng.uniform(-0.03, 0.03)
            quality = max(0.1, min(1.0, quality))

            return SimulatedGeneration(
                content=f"[mock:{backend_name}] Completed {output_tokens} tokens.",
                output_tokens=output_tokens,
                ttft_ms=round(ttft_ms, 2),
                tpot_ms=round(tpot_ms, 2),
                total_latency_ms=round(total_latency_ms, 2),
                cost_usd=round(cost_usd, 6),
                quality_score=round(quality, 4),
                kv_cache_util=round(kv_util, 3),
            )
        finally:
            self._inflight[backend_name] = max(0, self._inflight[backend_name] - 1)
