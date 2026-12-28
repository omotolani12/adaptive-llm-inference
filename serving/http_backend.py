from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass

import httpx

from controller.features import estimate_tokens
from controller.schemas import BackendProfile, ChatCompletionRequest, RequestFeatures
from serving.mock_backend import DEFAULT_BACKENDS

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")

OLLAMA_BACKENDS: list[BackendProfile] = [
    BackendProfile(
        name="ollama_3b_fast",
        engine="ollama",
        model_id="qwen2.5:3b",
        base_url=OLLAMA_BASE_URL,
        cost_per_1m_tokens=0.18,
        supports_prefix_cache=True,
        supports_speculative=False,
        tier="small",
        architecture="dense",
    ),
    BackendProfile(
        name="ollama_7b_default",
        engine="ollama",
        model_id="qwen2.5:7b",
        base_url=OLLAMA_BASE_URL,
        cost_per_1m_tokens=0.60,
        supports_prefix_cache=True,
        supports_speculative=False,
        tier="large",
        architecture="dense",
    ),
]

KV_METRIC_NAMES = (
    "vllm:gpu_cache_usage_perc",
    "vllm:kv_cache_usage_perc",
    "sglang:token_usage",
)


def get_backends(preset: str = "vllm") -> list[BackendProfile]:
    if preset == "ollama":
        return list(OLLAMA_BACKENDS)
    return list(DEFAULT_BACKENDS)


def parse_kv_cache_metric(metrics_text: str) -> float | None:
    """Extract KV-cache utilization [0, 1] from vLLM or SGLang Prometheus /metrics text."""
    for line in metrics_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for metric in KV_METRIC_NAMES:
            if stripped.startswith(metric):
                parts = stripped.split()
                if len(parts) >= 2:
                    try:
                        val = float(parts[-1])
                        return max(0.0, min(1.0, val))
                    except ValueError:
                        continue
    return None


def _matches_expected(text_lower: str, target: str) -> bool:
    needle = target.strip().lower()
    if not needle:
        return False
    if needle.isalnum():
        return bool(re.search(rf"\b{re.escape(needle)}\b", text_lower))
    return needle in text_lower


def score_response_quality(
    content: str,
    request: ChatCompletionRequest,
    features: RequestFeatures,
) -> float:
    """Deterministic quality scorer [0, 1] for real LLM outputs.

    When `request.metadata` provides verifiable ground truth (`expected_answer`,
    `expected_keywords`, and/or `forbidden_keywords`), scores factual correctness
    directly. Otherwise falls back to a conservative structure/relevance heuristic
    capped at 0.85 (use POST /feedback or an external judge for open-ended grading).
    """
    text = content.strip()
    if not text:
        return 0.05

    lower = text.lower()
    refusal_penalty = 0.15 if lower.startswith(("i cannot", "i'm sorry, i cannot")) else 0.0
    meta = request.metadata or {}

    raw_expected = meta.get("expected_answer")
    expected_answers: list[str] = []
    if isinstance(raw_expected, str) and raw_expected.strip():
        expected_answers = [raw_expected.strip()]
    elif isinstance(raw_expected, list):
        expected_answers = [str(x).strip() for x in raw_expected if str(x).strip()]

    raw_keywords = meta.get("expected_keywords")
    expected_keywords: list[str] = (
        [str(x).strip() for x in raw_keywords if str(x).strip()]
        if isinstance(raw_keywords, list)
        else []
    )

    raw_forbidden = meta.get("forbidden_keywords")
    forbidden_keywords: list[str] = (
        [str(x).strip() for x in raw_forbidden if str(x).strip()]
        if isinstance(raw_forbidden, list)
        else []
    )

    if expected_answers or expected_keywords:
        answer_hit = (
            any(_matches_expected(lower, ans) for ans in expected_answers)
            if expected_answers
            else False
        )
        kw_recall = (
            sum(1 for kw in expected_keywords if _matches_expected(lower, kw))
            / len(expected_keywords)
            if expected_keywords
            else 0.0
        )
        forbidden_hits = sum(
            1 for kw in forbidden_keywords if _matches_expected(lower, kw)
        )

        if expected_answers and expected_keywords:
            base = (0.70 if answer_hit else 0.15) + 0.28 * kw_recall
        elif expected_answers:
            base = 0.95 if answer_hit else 0.15
        else:
            base = 0.15 + 0.80 * kw_recall

        score = base - 0.35 * forbidden_hits - refusal_penalty
        return round(max(0.05, min(0.99, score)), 4)

    # Unverified open-ended fallback heuristic (capped at 0.85 to avoid overstating confidence).
    tokens = estimate_tokens(text)
    target_min = 4 if features.complexity_score < 0.45 else 24
    length_score = min(1.0, tokens / max(target_min, 1))

    has_structure = bool(re.search(r"(\n[-*•]|\n\d+\.|step\s*\d|=)", text, re.IGNORECASE))
    structure_bonus = 0.12 if (has_structure and features.complexity_score >= 0.45) else 0.0

    prompt_words = {
        w
        for w in re.findall(r"[a-zA-Z]{4,}", " ".join(m.content.lower() for m in request.messages))
    }
    resp_words = set(re.findall(r"[a-zA-Z]{4,}", lower))
    overlap = len(prompt_words & resp_words) / max(1, min(len(prompt_words), 12))

    score = 0.40 + 0.25 * length_score + 0.12 * min(1.0, overlap) + structure_bonus - refusal_penalty
    return round(max(0.05, min(0.85, score)), 4)


@dataclass
class HTTPGeneration:
    content: str
    output_tokens: int
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float
    cost_usd: float
    quality_score: float
    kv_cache_util: float


class HTTPInferenceCluster:
    """Real OpenAI-compatible streaming client for Ollama, vLLM, SGLang, or hosted APIs."""

    def __init__(
        self,
        backends: list[BackendProfile] | None = None,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        kv_scrape_timeout_s: float = 0.5,
    ) -> None:
        self.backends = {b.name: b for b in (backends or DEFAULT_BACKENDS)}
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.timeout_s = timeout_s
        self.kv_scrape_timeout_s = kv_scrape_timeout_s
        self._inflight = {name: 0 for name in self.backends}
        self._last_kv_util: dict[str, float] = {}

    def _headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def _fallback_kv_util(self, name: str) -> float:
        return round(min(0.98, 0.10 + self._inflight[name] * 0.045), 3)

    async def get_loaded_models(self) -> set[str]:
        """Return backend names whose models are currently resident in memory.

        Queries Ollama /api/ps for ollama backends; assumes dedicated vLLM/SGLang
        servers keep their single configured model resident.
        """
        loaded: set[str] = set()
        ollama_urls: dict[str, list[tuple[str, str]]] = {}
        for name, profile in self.backends.items():
            if profile.engine == "ollama":
                root = profile.base_url.rstrip("/")
                if root.endswith("/v1"):
                    root = root[:-3]
                ollama_urls.setdefault(root, []).append((name, profile.model_id))
            else:
                loaded.add(name)

        if ollama_urls:
            async with httpx.AsyncClient(timeout=self.kv_scrape_timeout_s) as client:
                for root, entries in ollama_urls.items():
                    try:
                        resp = await client.get(f"{root}/api/ps")
                        if resp.status_code == 200:
                            data = resp.json()
                            active_models = {
                                str(m.get("name", "")) for m in (data.get("models") or [])
                            }
                            for name, model_id in entries:
                                if model_id in active_models or f"{model_id}:latest" in active_models:
                                    loaded.add(name)
                    except (httpx.HTTPError, ValueError):
                        pass
        return loaded

    async def get_kv_cache_util(self) -> dict[str, float]:
        """Scrape live KV-cache usage from vLLM/SGLang /metrics, with local fallback for Ollama."""
        results: dict[str, float] = {}
        async with httpx.AsyncClient(timeout=self.kv_scrape_timeout_s) as client:
            for name, profile in self.backends.items():
                if profile.engine not in ("vllm", "sglang"):
                    results[name] = self._fallback_kv_util(name)
                    continue
                metrics_url = profile.base_url.rstrip("/")
                if metrics_url.endswith("/v1"):
                    metrics_url = metrics_url[:-3]
                metrics_url = f"{metrics_url}/metrics"
                try:
                    resp = await client.get(metrics_url)
                    if resp.status_code == 200:
                        parsed = parse_kv_cache_metric(resp.text)
                        if parsed is not None:
                            val = round(parsed, 3)
                            self._last_kv_util[name] = val
                            results[name] = val
                            continue
                except httpx.HTTPError:
                    pass
                self._last_kv_util.pop(name, None)
                results[name] = self._fallback_kv_util(name)
        return results

    async def generate(
        self,
        backend_name: str,
        request: ChatCompletionRequest,
        features: RequestFeatures,
        temperature_override: float | None = None,
        observed_kv_util: float | None = None,
    ) -> HTTPGeneration:
        profile = self.backends[backend_name]
        self._inflight[backend_name] += 1
        try:
            payload = {
                "model": profile.model_id,
                "messages": [m.model_dump() for m in request.messages],
                "max_tokens": request.max_tokens,
                "temperature": (
                    temperature_override
                    if temperature_override is not None
                    else request.temperature
                ),
                "stream": True,
            }

            chunks: list[str] = []
            streamed_token_chunks = 0
            reported_completion_tokens: int | None = None

            t0 = time.perf_counter()
            t_first: float | None = None

            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                async with client.stream(
                    "POST",
                    f"{profile.base_url.rstrip('/')}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                ) as resp:
                    if resp.status_code >= 400:
                        body = await resp.aread()
                        raise httpx.HTTPStatusError(
                            f"Backend {backend_name} returned {resp.status_code}: {body.decode('utf-8', errors='replace')}",
                            request=resp.request,
                            response=resp,
                        )
                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[len("data:") :].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        usage = event.get("usage")
                        if isinstance(usage, dict) and usage.get("completion_tokens"):
                            reported_completion_tokens = int(usage["completion_tokens"])

                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content") or ""
                        if piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunks.append(piece)
                            streamed_token_chunks += 1

            t_end = time.perf_counter()
            content = "".join(chunks)
            total_latency_ms = (t_end - t0) * 1000.0
            ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else total_latency_ms
            output_tokens = (
                reported_completion_tokens
                if reported_completion_tokens is not None
                else max(streamed_token_chunks, estimate_tokens(content) if content else 1)
            )
            decode_ms = max(0.0, (t_end - t_first) * 1000.0) if t_first is not None else 0.0
            tpot_ms = decode_ms / max(1, output_tokens - 1) if output_tokens > 1 else 0.0

            billed_tokens = features.prompt_tokens + output_tokens
            cost_usd = (billed_tokens / 1_000_000.0) * profile.cost_per_1m_tokens
            quality = score_response_quality(content, request, features)
            if observed_kv_util is not None:
                kv_util = round(observed_kv_util, 3)
            elif backend_name in self._last_kv_util:
                kv_util = self._last_kv_util[backend_name]
            else:
                kv_util = self._fallback_kv_util(backend_name)

            return HTTPGeneration(
                content=content,
                output_tokens=output_tokens,
                ttft_ms=round(ttft_ms, 2),
                tpot_ms=round(tpot_ms, 2),
                total_latency_ms=round(total_latency_ms, 2),
                cost_usd=round(cost_usd, 6),
                quality_score=quality,
                kv_cache_util=kv_util,
            )
        finally:
            self._inflight[backend_name] = max(0, self._inflight[backend_name] - 1)
