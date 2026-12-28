from __future__ import annotations

import hashlib
from collections import OrderedDict

from controller.schemas import ChatCompletionRequest, RequestFeatures

REASONING_KEYWORDS = (
    "prove",
    "derive",
    "step by step",
    "compare",
    "analyse",
    "analyze",
    "multi-step",
    "strategy",
    "risk",
    "debug",
    "optimize",
)


class PrefixCacheTracker:
    """Tracks recently seen prompt prefixes to estimate KV-cache hit probability."""

    def __init__(self, capacity: int = 512, prefix_chars: int = 240) -> None:
        self.capacity = capacity
        self.prefix_chars = prefix_chars
        self._seen: OrderedDict[str, int] = OrderedDict()

    def check_and_record(self, text: str) -> tuple[str, bool]:
        prefix = text[: self.prefix_chars]
        digest = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16]
        hit = digest in self._seen
        if hit:
            self._seen[digest] += 1
            self._seen.move_to_end(digest)
        else:
            self._seen[digest] = 1
            if len(self._seen) > self.capacity:
                self._seen.popitem(last=False)
        return digest, hit


def estimate_tokens(text: str) -> int:
    # Fast ~4 chars/token heuristic; replace with tiktoken/HF tokenizer for exact counts.
    return max(1, len(text) // 4)


def estimate_complexity(request: ChatCompletionRequest, prompt_tokens: int) -> float:
    if "complexity" in request.metadata:
        return max(0.0, min(1.0, float(request.metadata["complexity"])))

    full_text = " ".join(m.content.lower() for m in request.messages)
    keyword_hits = sum(1 for kw in REASONING_KEYWORDS if kw in full_text)
    length_term = min(prompt_tokens / 3000.0, 0.4)
    output_term = min(request.max_tokens / 1500.0, 0.3)
    keyword_term = min(keyword_hits * 0.12, 0.45)
    return round(min(1.0, 0.15 + length_term + output_term + keyword_term), 3)


def extract_features(
    request: ChatCompletionRequest,
    prefix_tracker: PrefixCacheTracker,
    active_concurrency: int = 1,
) -> RequestFeatures:
    joined = "\n".join(f"{m.role}: {m.content}" for m in request.messages)
    prompt_tokens = estimate_tokens(joined)
    prefix_hash, prefix_hit = prefix_tracker.check_and_record(joined)
    complexity = estimate_complexity(request, prompt_tokens)

    is_prefill_heavy = prompt_tokens >= 1000 and request.max_tokens <= 256
    is_decode_heavy = request.max_tokens >= 512 and prompt_tokens < 1000

    return RequestFeatures(
        prompt_tokens=prompt_tokens,
        max_output_tokens=request.max_tokens,
        prefix_hash=prefix_hash,
        prefix_cache_hit=prefix_hit,
        complexity_score=complexity,
        is_prefill_heavy=is_prefill_heavy,
        is_decode_heavy=is_decode_heavy,
        active_concurrency=active_concurrency,
    )
