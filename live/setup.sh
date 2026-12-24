#!/bin/bash
# Runs on the AI Runtime (serverless GPU) node over SSH. Installs moshi 0.2.2 and the server's deps without touching the
# CUDA stack, downloads the pinned LLM-jp-Moshi-v1.1-base files and fixes the checkpoint's key names.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"   # where fixkeys.py lives
W="$HOME/moshi_live"
mkdir -p "$W/model"; cd "$W"
df -h "$W" | tail -1
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_XET_HIGH_PERFORMANCE=1
# `databricks ssh connect` gives the standard serverless environment (no torch), not the AI environment, so install the
# torch build the AI Runtime verification used (databricks_ai_v6: torch 2.11.0+cu130).
python -c "import torch" 2>/dev/null || { t=$(date +%s); pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130 2>&1 | tail -2; echo "torch install $(( $(date +%s) - t )) s"; }
python - > keep.txt <<'PY'
from importlib.metadata import version, PackageNotFoundError
for p in ("torch", "torchaudio", "torchvision", "numpy", "huggingface-hub"):
    try:
        print(f"{p}=={version(p)}")
    except PackageNotFoundError:
        pass
PY
echo "keep: $(tr '\n' ' ' < keep.txt)"
python -c "import moshi" 2>/dev/null || pip install -q --no-deps "moshi==0.2.2" 2>&1 | tail -2
spec() {  # the version spec moshi 0.2.2 declares for package $1
  python - "$1" <<'PY'
import sys
from importlib.metadata import requires
r = [x.split(";")[0].replace(" ", "") for x in requires("moshi") if x.lower().startswith(sys.argv[1])]
print(r[0] if r else sys.argv[1])
PY
}
MISSING=""
for m in numpy sentencepiece einops safetensors huggingface_hub bitsandbytes; do python -c "import $m" 2>/dev/null || MISSING="$MISSING ${m/_/-}"; done
# moshi 0.2.2 declares sphn>=0.1.4, but its server uses the sphn 0.1 API (read_pcm / read_bytes), so stay below 0.2.
python -c "import sphn" 2>/dev/null || MISSING="$MISSING sphn<0.2"
python -c "import aiohttp" 2>/dev/null || MISSING="$MISSING $(spec aiohttp)"
if [ -n "$MISSING" ]; then echo "installing:$MISSING"; pip install -q -c keep.txt $MISSING 2>&1 | tail -3; fi
python - <<'PY'
from importlib.metadata import version
print({p: version(p) for p in ("moshi", "sphn", "aiohttp", "torch", "bitsandbytes", "numpy", "sentencepiece", "safetensors", "huggingface-hub")})
PY
python - <<'PY'
import os, shutil, time
from huggingface_hub import hf_hub_download
REPO, REV = "llm-jp/llm-jp-moshi-v1.1-base", "6a1dccb7f91bb882a97b0aa36ded9dbeaa2008be"
t = time.time()
for f in ["config.json", "model.safetensors", "tokenizer_spm_32k_3.model", "tokenizer-e351c8d8-checkpoint125.safetensors", "LICENSE"]:
    p = hf_hub_download(REPO, f, revision=REV, local_dir="model")
    if os.path.islink(p):
        real = os.path.realpath(p); os.unlink(p); shutil.copyfile(real, p)
    print(f, os.path.getsize(p))
print(f"download {time.time() - t:.1f} s")
PY
python "$HERE/fixkeys.py" model/model.safetensors
echo SETUP_DONE
