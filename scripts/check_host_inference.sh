#!/usr/bin/env bash
set -euo pipefail

# Verify native macOS Apple Silicon host inference endpoints before booting Docker workers.
HOST_URL="${INFERENCE_BASE_URL:-http://127.0.0.1:8000/v1}"
# When called from the Mac host directly, translate Docker's host alias to 127.0.0.1.
HOST_URL="${HOST_URL/host.docker.internal/127.0.0.1}"
HOST_URL="${HOST_URL%/}"

EMBED_MODEL="${EMBEDDING_MODEL:-Qwen3-Embedding-0.6B}"
RERANK_MODEL="${RERANKER_MODEL:-Qwen3-Reranker-0.6B}"
API_KEY="${INFERENCE_API_KEY:-local-no-key-required}"

echo "==> Checking host inference server at: ${HOST_URL}"

echo ""
echo "[1/3] GET ${HOST_URL}/models"
curl -fsS -H "Authorization: Bearer ${API_KEY}" "${HOST_URL}/models" | python3 -m json.tool

echo ""
echo "[2/3] POST ${HOST_URL}/embeddings (model=${EMBED_MODEL})"
curl -fsS -X POST "${HOST_URL}/embeddings" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d "{\"model\": \"${EMBED_MODEL}\", \"input\": [\"def verify_jwt_signature(): pass\"]}" \
  | python3 -c "import json,sys; d=json.load(sys.stdin); vec=d['data'][0]['embedding']; print(f'OK: embedding_dim={len(vec)}')"

echo ""
echo "[3/3] POST ${HOST_URL}/rerank (model=${RERANK_MODEL})"
HTTP_CODE=$(curl -sS -o /tmp/rerank_check.json -w "%{http_code}" -X POST "${HOST_URL}/rerank" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d "{\"model\": \"${RERANK_MODEL}\", \"query\": \"jwt token\", \"documents\": [\"def verify_jwt(): pass\", \"print('hello')\"], \"top_n\": 2}")

if [[ "${HTTP_CODE}" -ge 200 && "${HTTP_CODE}" -lt 300 ]]; then
  echo "OK (HTTP ${HTTP_CODE}): native /rerank endpoint active."
  python3 -m json.tool /tmp/rerank_check.json
else
  echo "NOTICE (HTTP ${HTTP_CODE}): native /rerank not exposed on this server."
  echo "InferenceClient will automatically use the prompt_score fallback via /chat/completions."
fi
rm -f /tmp/rerank_check.json
