# Adaptive LLM Inference & Serving

Research codebase investigating whether an adaptive serving controller—combining workload-aware heuristics and contextual-bandit (RL) routing—improves the **latency–throughput–cost–quality** Pareto frontier over static LLM serving configurations.

## Architecture

- **`controller/`**: OpenAI-compatible FastAPI proxy (`/v1/chat/completions`) with request feature extraction, Prometheus telemetry, and three swappable routing policies:
  1. `static` — baseline sending every request to the default large model.
  2. `heuristic` — workload-aware routing (prefix cache hit, prefill vs. decode shape, complexity, KV-cache load shedding).
  3. `bandit` — online **LinUCB** contextual bandit learning `(workload context) -> backend` to maximize `quality - alpha * latency_penalty - beta * cost`.
- **`serving/`**: Mock async backend simulator (for `$0` local development) plus GPU launch scripts for **vLLM** (default, prefix caching, speculative decoding) and **SGLang** (RadixAttention).
- **`workload/`**: Async traffic generator for 4 workload profiles (`prefill_heavy`, `decode_heavy`, `shared_prefix`, `mixed_burst`) measuring **TTFT**, **TPOT**, **P50/P95/P99 latency**, **throughput**, **cost**, and **quality**.
- **`telemetry/`**: Prometheus scrape config for controller and engine `/metrics`.
- **`experiments/`**: Reproducible comparison runner (`run_comparison.py`) for static vs. heuristic vs. bandit policies.

## Quickstart (Local Mock Mode — No GPU Needed)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run unit & integration tests
pytest

# Run the Static vs. Heuristic vs. Bandit comparison benchmark in mock mode
python -m experiments.run_comparison --requests 120 --concurrency 8

# Run the Inference-Time Scaling benchmark (Small Best-of-4 vs. Large Best-of-1 vs. Adaptive)
python -m experiments.run_inference_scaling --requests 120 --concurrency 8
```

To run the FastAPI controller interactively in mock mode:

```bash
MOCK_MODE=1 ROUTER_POLICY=bandit uvicorn controller.app:app --port 8000
```

## Running on a Real GPU (RunPod / Lambda / AWS EC2 L40S or A100)

1. Launch the serving backends using `serving/launch_vllm.sh` and `serving/launch_sglang.sh` (or `serving/docker-compose.yml`).
2. Start the controller pointing at live endpoints:
   ```bash
   MOCK_MODE=0 ROUTER_POLICY=bandit uvicorn controller.app:app --port 8000
   ```
3. Run the 4 controlled experiments:
   - **Exp 1**: Static vs. Heuristic vs. LinUCB Bandit on mixed workloads.
   - **Exp 2**: Concurrency & KV-cache saturation sweep (`--concurrency 1,8,32,64`).
   - **Exp 3**: Speculative decoding break-even across prompt/output lengths.
   - **Exp 4**: vLLM prefix caching vs. SGLang RadixAttention on shared-prefix traffic.
