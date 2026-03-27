---
name: vllm-bench
description: Benchmark vLLM performance: throughput, latency, and online serving. Use when measuring tokens/sec, TTFT, TPOT, or comparing configurations. Covers GPU cleanup, warmup, vllm bench CLI, evalscope, and result reporting.
---

# vLLM Benchmarking

Run standard vLLM benchmarks to measure throughput, latency, and online serving performance.

## Step 1: Clean GPU State

Before benchmarking, always start clean:

```bash
pkill -f "vllm.entrypoints" || true
pkill -f "vllm serve" || true
sleep 3

# Verify GPU memory is free
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
```

## Step 2: Run Benchmarks

> **Note:** Legacy scripts `benchmarks/benchmark_serving.py` and `benchmarks/benchmark_latency.py` are deprecated. Use the `vllm bench` CLI instead.

### Offline Throughput

```bash
vllm bench throughput \
  --model <model> \
  --input-len 128 \
  --output-len 128 \
  --num-prompts 1000 \
  --tensor-parallel-size 1 \
  --output-json results_throughput.json
```

### Single-request Latency

```bash
vllm bench latency \
  --model <model> \
  --batch-size 1 \
  --input-len 128 \
  --output-len 128 \
  --num-iters 100 \
  --output-json results_latency.json
```

### Online Serving (requires a running server)

```bash
# Start the server first
vllm serve <model> --port 8000

# Download ShareGPT dataset (skip if you have it)
wget https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json

# Run online benchmark
vllm bench serve \
  --backend vllm \
  --model <model> \
  --dataset-name sharegpt \
  --dataset-path ShareGPT_V3_unfiltered_cleaned_split.json \
  --request-rate 10 \
  --num-prompts 500 \
  --output-json results_serve.json
```

### Sweep Multiple Configurations

```bash
vllm bench sweep \
  --model <model> \
  --input-len 128 \
  --output-len 128 \
  --num-prompts 500
```

## Step 3: Warmup (Online Benchmarks Only)

CUDA graph compilation happens on the first few requests. Always warm up before measuring:

```bash
curl -s http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "<model>", "prompt": "Warmup request", "max_tokens": 32}' > /dev/null
sleep 5
```

Offline benchmarks (`vllm bench throughput` / `vllm bench latency`) handle warmup internally.

## Alternative: EvalScope

```bash
pip install evalscope

evalscope perf \
  --url http://localhost:8000/v1/chat/completions \
  --model <model> \
  --api openai \
  --dataset openqa \
  --num 200 \
  --parallel 16 \
  --max-tokens 512 \
  --stream
```

## Key Metrics

| Metric | Unit | Description |
|--------|------|-------------|
| Throughput | tokens/s | Output tokens generated per second |
| TTFT | ms | Time to first token |
| TPOT | ms | Time per output token |
| ITL p99 | ms | Inter-token latency 99th percentile |
| Request throughput | req/s | Requests completed per second |

## Result Report Template

```markdown
## Test Environment
- Model: <model>
- GPUs: <count> × <type>
- vLLM version: <version>
- Date: <date>

## Configuration
- Input len / Output len: 128 / 128
- Num prompts: 1000
- Tensor parallel size: 1
- GPU memory utilization: 0.9

## Results

| Metric | Value |
|--------|-------|
| Throughput (tok/s) | |
| TTFT p50 (ms) | |
| TPOT p50 (ms) | |
| ITL p99 (ms) | |

## Notes
```

## Scripts

### A/B Configuration Comparison

```bash
# Run baseline vs prefix_cache vs chunked_prefill and save JSON results
bash scripts/benchmark_compare.sh Qwen/Qwen2.5-7B-Instruct 1 500
```

### Regression Detection

```bash
# Compare current results against a saved baseline
python3 scripts/regression_check.py results_dir/baseline_throughput.json \
                                     results_dir/prefix_cache_throughput.json
# Exit code 0 = no regression, 1 = regression detected
```

## Monitoring During Benchmark

```bash
# Watch GPU utilization in real-time
watch -n 1 nvidia-smi

# Monitor vLLM metrics endpoint (Prometheus format)
curl -s http://localhost:8000/metrics | grep -E "vllm:(num_requests|gpu_cache)"
```

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Slow first request | Expected — CUDA graph compilation; warmup before measuring |
| OOM during benchmark | Reduce `--gpu-memory-utilization` or `--num-prompts` |
| Port in use | `pkill -f "vllm.entrypoints"; sleep 5` |
| Low throughput | Try `--enable-chunked-prefill --max-num-batched-tokens 4096` |
| `FileNotFoundError` for bench scripts | Run `vllm bench` from any directory (no need to be in the repo) |
