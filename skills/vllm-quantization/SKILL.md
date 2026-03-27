---
name: vllm-quantization
description: Serve quantized models with vLLM to reduce GPU memory and increase throughput. Use when configuring FP8, AWQ, GPTQ, or BitsAndBytes quantization, or when quantizing KV cache.
---

# vLLM Quantization

Run quantized models to reduce GPU memory usage and increase inference throughput.

## FP8 (Recommended for NVIDIA H100/H800)

### Pre-quantized FP8 model (best accuracy)

```bash
vllm serve neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8 \
  --kv-cache-dtype fp8
```

Pre-quantized FP8 models are available at [Neural Magic on HuggingFace](https://huggingface.co/neuralmagic).

### On-the-fly FP8 quantization (no pre-quantized model needed)

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --quantization fp8 \
  --kv-cache-dtype fp8
```

> **Note:** On-the-fly quantization may reduce accuracy compared to pre-quantized models.

## AWQ (4-bit, works on most NVIDIA GPUs)

```bash
vllm serve casperhansen/llama-3-8b-instruct-awq \
  --quantization awq \
  --dtype float16
```

## GPTQ (4-bit, widely available)

```bash
vllm serve TheBloke/Llama-2-7B-GPTQ \
  --quantization gptq \
  --dtype float16
```

## GGUF

```bash
vllm serve bartowski/Meta-Llama-3.1-8B-Instruct-GGUF \
  --tokenizer meta-llama/Meta-Llama-3.1-8B-Instruct \
  --quantization gguf
```

## BitsAndBytes (NF4, quick experiments without pre-quantized weights)

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --quantization bitsandbytes \
  --load-format bitsandbytes
```

## KV Cache Quantization

Quantize KV cache memory independently of model weights:

```bash
# FP8 E5M2 (slightly more range)
vllm serve <model> --kv-cache-dtype fp8_e5m2

# FP8 E4M3 (slightly more precision)
vllm serve <model> --kv-cache-dtype fp8_e4m3
```

KV cache quantization can be combined with any weight quantization method.

## Memory Savings Reference

| Method | Bits | VRAM vs FP16 | Accuracy Loss | Best For |
|--------|------|--------------|---------------|----------|
| FP16 (baseline) | 16 | — | — | Max accuracy |
| FP8 (weights) | 8 | ~50% | Minimal | H100/H800 |
| AWQ | 4 | ~75% | Small | Most GPUs (A10, A100, 4090) |
| GPTQ | 4 | ~75% | Small | Wide hardware compatibility |
| BitsAndBytes NF4 | 4 | ~75% | Small | Quick experiments |

> Combined with FP8 KV cache, total memory savings can exceed 60-80% vs FP16 + auto KV cache.

## Verify Quantization is Active

```python
from vllm import LLM
llm = LLM(model="<model>", quantization="fp8")
print("Quantization:", llm.llm_engine.model_config.quantization)
```

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ValueError: Bfloat16 is not supported` | Add `--dtype float16` (AWQ/GPTQ require float16) |
| `CUDA error: no kernel image` | FP8 requires SM89+ (H100/A100); use AWQ/GPTQ on older GPUs |
| OOM even after quantization | Also quantize KV cache: `--kv-cache-dtype fp8_e4m3` |
| Accuracy regression | Switch from on-the-fly to a pre-quantized model |
| `ValueError: Unknown quantization` | Check vLLM version; some methods require vLLM ≥ 0.4.0 |
