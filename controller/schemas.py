from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "auto"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=256, ge=1, le=8192)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    metadata: dict[str, str | float | int | bool | list[str]] = Field(default_factory=dict)


class BackendProfile(BaseModel):
    name: str
    engine: Literal["vllm", "sglang", "ollama", "openai"]
    model_id: str
    base_url: str
    cost_per_1m_tokens: float
    supports_prefix_cache: bool = False
    supports_speculative: bool = False
    tier: Literal["small", "large"] = "large"
    architecture: Literal["dense", "moe"] = "dense"


class RequestFeatures(BaseModel):
    prompt_tokens: int
    max_output_tokens: int
    prefix_hash: str
    prefix_cache_hit: bool
    complexity_score: float = Field(ge=0.0, le=1.0)
    is_prefill_heavy: bool
    is_decode_heavy: bool
    active_concurrency: int = 1

    def to_context_vector(self) -> list[float]:
        """Normalized feature vector for contextual bandit routing."""
        return [
            1.0,
            min(self.prompt_tokens / 4096.0, 2.0),
            min(self.max_output_tokens / 1024.0, 2.0),
            1.0 if self.prefix_cache_hit else 0.0,
            self.complexity_score,
            1.0 if self.is_prefill_heavy else 0.0,
            1.0 if self.is_decode_heavy else 0.0,
            min(self.active_concurrency / 32.0, 2.0),
        ]


class RoutingDecision(BaseModel):
    backend_name: str
    policy: str
    reason: str
    features: RequestFeatures


class TelemetryRecord(BaseModel):
    request_id: str
    backend_name: str
    policy: str
    workload_profile: str
    prompt_tokens: int
    output_tokens: int
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float
    cost_usd: float
    quality_score: float
    kv_cache_util: float


class FeedbackRequest(BaseModel):
    request_id: str
    backend_name: str
    context_vector: list[float]
    quality_score: float = Field(ge=0.0, le=1.0)
    total_latency_ms: float = Field(ge=0.0)
    cost_usd: float = Field(ge=0.0)
