---
name: vllm-dev
description: Guide for developing vLLM features including speculative decoding (Eagle3, MTP, draft model, suffix, parallel drafting), KV cache optimization (sparsity, offloading, prefix caching), attention backends, and throughput improvements. Use for architecture design, implementation, and parameter tuning of inference performance features.
---

# vLLM Development Guide

Specialized guide for vLLM inference engine development. Covers speculative decoding, KV cache optimization, attention backends, and throughput improvements.

## Repository Structure

```
vllm/
├── config/                  # All config classes (model, cache, scheduler, speculative, parallel)
├── entrypoints/             # API servers (OpenAI-compatible), CLI (vllm serve, vllm bench)
├── engine/                  # Engine implementations and argument parsing
├── v1/                      # V1 engine — active development target
│   ├── attention/backends/  # FlashAttention, FlashInfer, Triton, MLA, TreeAttention
│   ├── core/                # Scheduler, KV cache manager, block pool
│   ├── spec_decode/         # Speculative decoding: Eagle, Eagle3, MTP, draft model, suffix, ngram
│   ├── worker/gpu/          # GPU worker + spec decode speculators
│   ├── kv_offload/          # KV cache offloading (CPU, LRU, ARC)
│   └── structured_output/   # Guided generation (outlines, xgrammar)
├── model_executor/
│   ├── models/              # 260+ model implementations
│   ├── layers/              # Reusable layers (attention, linear, quantization)
│   └── model_loader/        # Model loading (default, sharded, GGUF)
├── distributed/             # Tensor/pipeline/data/expert parallelism
├── lora/                    # LoRA adapter support
└── platforms/               # Hardware backends (CUDA, ROCm, XPU, CPU, TPU)

csrc/                        # C++/CUDA kernels
tests/v1/                    # V1 engine tests (unit + e2e)
benchmarks/                  # Performance benchmarks
```

## Key Commands

```bash
# Setup
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements/lint.txt && pre-commit install

# Install (Python-only changes, fast)
VLLM_USE_PRECOMPILED=1 uv pip install -e .

# Install (with C++/CUDA changes)
uv pip install -e .

# Run tests
pytest tests/v1/spec_decode/test_eagle.py -v -s -k test_eagle3

# Lint (required before PR)
pre-commit run --all-files

# Serve
vllm serve <model> --tensor-parallel-size 2
```

## Speculative Decoding

### Architecture

```
Config:      vllm/config/speculative.py (SpeculativeConfig)
                  ↓
Engine:      vllm/engine/arg_utils.py (CLI arg parsing)
                  ↓
Proposer:    vllm/v1/spec_decode/eagle.py (Eagle/Eagle3)
             vllm/v1/spec_decode/draft_model.py
             vllm/v1/spec_decode/ngram_proposer.py
             vllm/v1/spec_decode/suffix_decoding.py
                  ↓
Worker:      vllm/v1/worker/gpu/spec_decode/eagle/speculator.py
             vllm/v1/worker/gpu/spec_decode/rejection_sampler.py
                  ↓
Attention:   vllm/v1/attention/backends/tree_attn.py
```

### All Supported Methods

| Category | Method | Config `method` |
|----------|--------|----------------|
| Eagle | Eagle | `eagle` |
| Eagle | Eagle3 | `eagle3` |
| MTP | DeepSeek V3 | `deepseek_mtp` |
| MTP | Qwen 3.5 | `qwen3_5_mtp` |
| MTP | Generic | `mtp` |
| Other | Draft Model | `draft_model` |
| Other | N-gram (CPU) | `ngram` |
| Other | N-gram (GPU) | `ngram_gpu` |
| Other | Suffix | `suffix` |
| Other | Medusa | `medusa` |

### Key Config Parameters (`vllm/config/speculative.py`)

```python
num_speculative_tokens: int        # Draft depth (required)
model: str                          # Draft model / Eagle head path
method: SpeculativeMethod           # eagle, eagle3, deepseek_mtp, ngram, suffix, etc.
draft_tensor_parallel_size: int     # TP for draft model
parallel_drafting: bool             # Parallel token generation
rejection_sample_method: str        # "strict" or "probabilistic"
```

### Adding a New Speculative Method

1. Add enum value to `SpeculativeMethod` in `vllm/config/speculative.py`
2. Create proposer in `vllm/v1/spec_decode/` (extend `SpecDecodeBaseProposer`)
3. Add worker logic in `vllm/v1/worker/gpu/spec_decode/`
4. Register in the factory/selection logic in the engine
5. Add tests in `tests/v1/spec_decode/` and `tests/v1/e2e/spec_decode/`
6. Add docs in `docs/features/speculative_decoding/`

### Performance Tuning

| Parameter | Trade-off | Guidance |
|-----------|-----------|----------|
| `num_speculative_tokens` | More = higher throughput if accepted, more waste if rejected | Start with 3–5, measure acceptance rate |
| `parallel_drafting` | Lower draft latency, more GPU memory | Enable for latency-sensitive workloads |
| `gpu_memory_utilization` | Spec decode needs extra KV cache | Use 0.85 instead of 0.9 |

## KV Cache Optimization

### Architecture

```
Config:    vllm/config/cache.py (CacheConfig)
                ↓
Manager:   vllm/v1/core/kv_cache_manager.py
           vllm/v1/core/block_pool.py
                ↓
Offload:   vllm/v1/kv_offload/  (LRU, ARC eviction; CPU backend)
                ↓
Coord:     vllm/v1/core/kv_cache_coordinator.py (multi-GPU)
```

### Key Cache Config Parameters

```python
block_size: int = 16                  # Tokens per cache block
gpu_memory_utilization: float = 0.9   # GPU memory fraction for KV cache
cache_dtype: str = "auto"             # fp16, bf16, fp8, fp8_e4m3, fp8_e5m2
enable_prefix_caching: bool = True    # Automatic prefix caching
kv_offloading_size: float             # KV offload buffer in GiB
kv_offloading_backend: str            # "native" or "lmcache"
```

## Scheduler Tuning

Key parameters in `vllm/config/scheduler.py`:

```python
max_num_batched_tokens: int = 2048    # Max tokens per iteration
max_num_seqs: int = 128                # Max concurrent sequences
enable_chunked_prefill: bool = True    # Enable prefill chunking
```

## Profiling & Debugging

### Built-in Torch Profiler

```bash
VLLM_TORCH_PROFILER_DIR=./profiles vllm serve <model>
curl http://localhost:8000/start_profile
# ... run workload ...
curl http://localhost:8000/stop_profile
# Traces saved to ./profiles/
```

### Debug Environment Variables

```bash
VLLM_LOGGING_LEVEL=DEBUG              # Verbose logging
CUDA_LAUNCH_BLOCKING=1                # Synchronous CUDA for debugging
NCCL_DEBUG=INFO                       # Debug multi-GPU communication
```

### Common Error Patterns

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `CUDA out of memory` | KV cache overallocated | Reduce `gpu_memory_utilization` |
| `Assertion in rejection sampler` | Logits shape mismatch | Verify draft/target vocab sizes match |
| `NCCL timeout` | GPU communication failure | Set `NCCL_DEBUG=INFO`, check topology |
| `KeyError in model loader` | Missing weight mapping | Check `hf_to_vllm_mapper` in model class |

## Code Quality Rules

1. **New features go in `vllm/v1/`**, not root `vllm/`
2. **Never call `torch.cuda` directly** — use `vllm.platforms` abstraction
3. **Add SPDX headers** to all new files:
   ```python
   # SPDX-License-Identifier: Apache-2.0
   # SPDX-FileCopyrightText: Copyright contributors to the vLLM project
   ```
4. **Run pre-commit** before submitting: `pre-commit run --all-files`
5. **Config-driven design** — expose new parameters via `vllm/config/` dataclasses
6. **Use `uv`** for package management, not raw `pip`
7. **Edit `requirements/test.in`**, not `test.txt` (auto-generated)
