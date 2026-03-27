#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# test_lora.sh — Verify that a LoRA adapter is loaded and responding on a
#                running vLLM server.
#
# Usage:
#   bash test_lora.sh <adapter_name> <base_model> [port]
#
# Prerequisites:
#   A vLLM server must already be running with --enable-lora and the adapter
#   loaded via --lora-modules <adapter_name>=<path>.
#
# Example:
#   vllm serve Qwen/Qwen2.5-7B-Instruct \
#     --enable-lora \
#     --lora-modules my-lora=/path/to/adapter &
#
#   bash test_lora.sh my-lora Qwen/Qwen2.5-7B-Instruct 8000

set -euo pipefail

ADAPTER_NAME="${1:?Usage: $0 <adapter_name> <base_model> [port]}"
BASE_MODEL="${2:?Provide base model name}"
PORT="${3:-8000}"
BASE_URL="http://localhost:${PORT}"
PASS=0
FAIL=0

ok()   { echo "  [PASS] $*"; PASS=$((PASS + 1)); }
fail() { echo "  [FAIL] $*"; FAIL=$((FAIL + 1)); }

echo "========================================"
echo "vLLM LoRA Verification"
echo "  Adapter: $ADAPTER_NAME"
echo "  Model:   $BASE_MODEL"
echo "  Server:  $BASE_URL"
echo "========================================"

# -------------------------------------------------------
# 1. Server health check
# -------------------------------------------------------
echo ""
echo "[1/3] Server health check..."
if curl -sf "${BASE_URL}/health" > /dev/null; then
    ok "Server is reachable at ${BASE_URL}"
else
    echo "ERROR: Cannot reach ${BASE_URL}/health"
    echo "  Make sure the vLLM server is running. Example:"
    echo "    vllm serve $BASE_MODEL --enable-lora --lora-modules ${ADAPTER_NAME}=/path/to/adapter --port $PORT"
    exit 1
fi

# -------------------------------------------------------
# 2. Check /v1/models lists adapter and base model
# -------------------------------------------------------
echo ""
echo "[2/3] Checking /v1/models..."
MODELS_JSON=$(curl -sf "${BASE_URL}/v1/models")

if echo "$MODELS_JSON" | python3 -c "
import sys, json
data = json.load(sys.stdin)
ids = [m['id'] for m in data.get('data', [])]
print('  Available models:', ', '.join(ids))
" 2>/dev/null; then
    :
fi

if echo "$MODELS_JSON" | python3 -c "
import sys, json
data = json.load(sys.stdin)
ids = [m['id'] for m in data.get('data', [])]
assert any('$ADAPTER_NAME' in i for i in ids), 'adapter not found'
" 2>/dev/null; then
    ok "Adapter '$ADAPTER_NAME' is listed in /v1/models"
else
    fail "Adapter '$ADAPTER_NAME' is NOT listed in /v1/models"
    echo "  Hint: start the server with --lora-modules ${ADAPTER_NAME}=<path>"
fi

if echo "$MODELS_JSON" | python3 -c "
import sys, json
data = json.load(sys.stdin)
ids = [m['id'] for m in data.get('data', [])]
assert any('$BASE_MODEL' in i for i in ids), 'base model not found'
" 2>/dev/null; then
    ok "Base model '$BASE_MODEL' is listed in /v1/models"
else
    fail "Base model '$BASE_MODEL' is NOT listed in /v1/models"
fi

# -------------------------------------------------------
# 3. Send a chat request using the adapter
# -------------------------------------------------------
echo ""
echo "[3/3] Sending test request with adapter '$ADAPTER_NAME'..."
RESPONSE=$(curl -sf "${BASE_URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
        \"model\": \"${ADAPTER_NAME}\",
        \"messages\": [{\"role\": \"user\", \"content\": \"Reply with exactly one word: hello\"}],
        \"max_tokens\": 8
    }" 2>/dev/null || echo "")

if [ -z "$RESPONSE" ]; then
    fail "No response from server (check server logs)"
else
    CONTENT=$(echo "$RESPONSE" | python3 -c "
import sys, json
d = json.load(sys.stdin)
print(d['choices'][0]['message']['content'].strip())
" 2>/dev/null || echo "")
    if [ -n "$CONTENT" ]; then
        ok "Got response using adapter: \"$CONTENT\""
    else
        fail "Response received but could not parse content"
        echo "  Raw response: $RESPONSE"
    fi
fi

# -------------------------------------------------------
# Summary
# -------------------------------------------------------
echo ""
echo "========================================"
echo "Results: $PASS passed, $FAIL failed"
echo "========================================"
[ "$FAIL" -eq 0 ]
