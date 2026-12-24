#!/bin/bash
# Start Kyutai's moshi.server (WebSocket + web UI) with the LLM-jp-Moshi-v1.1-base files that setup.sh prepared.
# It listens on port 3000 of the GPU node; forward it to your laptop with `LocalForward 8998 localhost:3000`.
set -euo pipefail
cd "$HOME/moshi_live"
export HF_HUB_ENABLE_HF_TRANSFER=0
exec python -u -m moshi.server --port 3000 \
  --hf-repo llm-jp/llm-jp-moshi-v1.1-base \
  --moshi-weight model/model.safetensors \
  --mimi-weight model/tokenizer-e351c8d8-checkpoint125.safetensors \
  --tokenizer model/tokenizer_spm_32k_3.model
