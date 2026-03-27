#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# benchmark_compare.sh — Run A/B throughput benchmarks across multiple configs
#
# Usage:
#   bash benchmark_compare.sh <model> [tp_size] [num_prompts]
#
# Examples:
#   bash benchmark_compare.sh Qwen/Qwen2.5-7B-Instruct
#   bash benchmark_compare.sh meta-llama/Llama-3.1-8B-Instruct 2 1000

set -euo pipefail

MODEL="${1:?Usage: $0 <model> [tp_size] [num_prompts]}"
TP="${2:-1}"
NUM_PROMPTS="${3:-500}"
INPUT_LEN=128
OUTPUT_LEN=128
RESULTS_DIR="benchmark_results_$(date +%Y%m%d_%H%M%S)"

mkdir -p "$RESULTS_DIR"

echo "================================================"
echo "vLLM Benchmark Comparison"
echo "  Model:       $MODEL"
echo "  TP size:     $TP"
echo "  Num prompts: $NUM_PROMPTS"
echo "  Results dir: $RESULTS_DIR"
echo "================================================"

# Clean up any running vLLM processes before starting
pkill -f "vllm.entrypoints" 2>/dev/null || true
pkill -f "vllm serve" 2>/dev/null || true
sleep 3

# Verify GPU state
echo ""
echo "[GPU] Current memory state:"
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader 2>/dev/null || echo "(nvidia-smi not available)"

# -------------------------------------------------------
# Define configurations
# Add or remove entries to customize what gets compared.
# -------------------------------------------------------
declare -a CONFIG_NAMES=("baseline" "prefix_cache" "chunked_prefill")
declare -a CONFIG_EXTRA=(
  ""
  "--enable-prefix-caching"
  "--enable-chunked-prefill --max-num-batched-tokens 4096"
)

# Run each configuration
for i in "${!CONFIG_NAMES[@]}"; do
  NAME="${CONFIG_NAMES[$i]}"
  EXTRA="${CONFIG_EXTRA[$i]}"
  OUT_JSON="$RESULTS_DIR/${NAME}_throughput.json"
  OUT_LOG="$RESULTS_DIR/${NAME}_throughput.log"

  echo ""
  echo "--------------------------------------------"
  echo "[RUN] Config: $NAME"
  [ -n "$EXTRA" ] && echo "      Extra flags: $EXTRA"
  echo "--------------------------------------------"

  # shellcheck disable=SC2086
  vllm bench throughput \
    --model "$MODEL" \
    --tensor-parallel-size "$TP" \
    --input-len "$INPUT_LEN" \
    --output-len "$OUTPUT_LEN" \
    --num-prompts "$NUM_PROMPTS" \
    $EXTRA \
    --output-json "$OUT_JSON" \
    2>&1 | tee "$OUT_LOG"

  echo "[DONE] $NAME → $OUT_JSON"
done

# -------------------------------------------------------
# Print summary
# -------------------------------------------------------
echo ""
echo "================================================"
echo "Results Summary"
echo "================================================"

for i in "${!CONFIG_NAMES[@]}"; do
  NAME="${CONFIG_NAMES[$i]}"
  OUT_JSON="$RESULTS_DIR/${NAME}_throughput.json"
  if [ -f "$OUT_JSON" ]; then
    THROUGHPUT=$(python3 -c "import json; d=json.load(open('$OUT_JSON')); print(f\"{d.get('throughput', 'N/A'):.1f}\")" 2>/dev/null || echo "N/A")
    echo "  $NAME: ${THROUGHPUT} tokens/s"
  fi
done

echo ""
echo "Full results saved to: $RESULTS_DIR/"
echo ""
echo "Compare all results:"
echo "  python3 -c \"import json,sys; [print(f.split('/')[-1], json.load(open(f)).get('throughput','?')) for f in sys.argv[1:]]\" $RESULTS_DIR/*.json"
echo ""
echo "Check for regressions against a baseline:"
echo "  python3 scripts/regression_check.py $RESULTS_DIR/baseline_throughput.json $RESULTS_DIR/<other>_throughput.json"
