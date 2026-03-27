---
name: vllm-lora
description: Serve vLLM with LoRA adapters alongside a base model. Use when loading fine-tuned LoRA adapters, hot-swapping adapters at runtime, or serving multiple adapters concurrently.
---

# vLLM LoRA Adapter Serving

Serve LoRA fine-tuned adapters on top of a base model with dynamic loading support.

## Start a Server with LoRA Adapters

### Single adapter

```bash
vllm serve <base_model> \
  --enable-lora \
  --lora-modules my-adapter=/path/to/adapter
```

### Multiple adapters

```bash
vllm serve <base_model> \
  --enable-lora \
  --lora-modules sql-lora=/path/to/sql-lora coding-lora=/path/to/coding-lora \
  --max-loras 2 \
  --max-lora-rank 64
```

### With HuggingFace adapter

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --enable-lora \
  --lora-modules my-lora=predibase/magicoder
```

## Use Adapters via API

Use the adapter name (not the base model ID) as the `model` field:

```bash
# Request with a specific LoRA adapter
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sql-lora",
    "messages": [{"role": "user", "content": "Write a SQL query to find top 10 users by score"}]
  }'

# Request with the base model (no LoRA)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<base_model>",
    "messages": [{"role": "user", "content": "Hello"}]
  }'
```

List all available models (base + loaded adapters):

```bash
curl http://localhost:8000/v1/models
```

## Dynamic Loading at Runtime

Add a new adapter without restarting the server:

```bash
curl -X POST http://localhost:8000/v1/load_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{
    "lora_name": "new-adapter",
    "lora_path": "/path/to/new-adapter"
  }'
```

Unload an adapter to free GPU memory:

```bash
curl -X POST http://localhost:8000/v1/unload_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "new-adapter"}'
```

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--enable-lora` | false | Enable LoRA support (required) |
| `--max-lora-rank` | 16 | Max rank supported; must be ≥ all adapter ranks |
| `--max-loras` | 1 | Max adapters loaded in GPU simultaneously |
| `--max-cpu-loras` | same as `max-loras` | Max adapters cached in CPU memory |
| `--lora-dtype` | auto | Adapter weight dtype (float16, bfloat16) |
| `--fully-sharded-loras` | false | Shard LoRA across TP workers (needed for large ranks with TP) |

## Scripts

Verify that a LoRA adapter is correctly loaded on a **running** vLLM server:

```bash
# 1. Start the server (if not already running)
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --enable-lora \
  --lora-modules my-lora=/path/to/adapter \
  --port 8000 &

# 2. Verify adapter is loaded and responding
bash scripts/test_lora.sh my-lora Qwen/Qwen2.5-7B-Instruct 8000
```

The script checks: server health → adapter in `/v1/models` → real request with the adapter.

## Notes

- Check the adapter's rank in its `adapter_config.json` (field `r`). Set `--max-lora-rank` ≥ that value.
- CPU-cached adapters (`--max-cpu-loras`) swap to GPU on demand. Setting it higher than `--max-loras` reduces reload latency when cycling through many adapters.
- For tensor parallelism (TP > 1) with high-rank adapters, add `--fully-sharded-loras`.
- Adapters must be compatible with the base model architecture.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ValueError: lora rank ... exceeds max_lora_rank` | Increase `--max-lora-rank` to match adapter rank |
| Adapter not in `/v1/models` list | Verify the path in `--lora-modules` is correct and readable |
| OOM with multiple adapters | Reduce `--max-loras` or use a smaller base model |
| TP + LoRA shape errors | Add `--fully-sharded-loras` |
| `ModuleNotFoundError: peft` | `pip install peft` |
