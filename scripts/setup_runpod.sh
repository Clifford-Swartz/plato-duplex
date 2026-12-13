#!/usr/bin/env bash
set -euo pipefail

# One-shot RunPod setup on persistent /workspace volume.
# Assembles BF16 Qwen4-35B-A3B-Plato-v3-Heretic + downloads Nemotron 3.5 0.6B streaming encoder.

export HF_HOME=/workspace/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p /workspace/models /workspace/data /workspace/runs "$HF_HOME"

echo "=== 1) Installing Python dependencies ==="
pip install -q --upgrade pip hf_transfer
pip install -q -r /workspace/plato-duplex/requirements.txt
pip install -q flash-linear-attention
# Patch transformers moe.py for CUDA 13 / PyTorch 2.8 (missing memory_clock_rate & memory_bus_width)
python3 - <<'PY'
import pathlib, transformers.integrations.moe as m
mp = pathlib.Path(m.__file__)
mt = mp.read_text(encoding="utf-8")
mt = mt.replace("properties.memory_clock_rate", 'getattr(properties, "memory_clock_rate", 2400000)')
mt = mt.replace("properties.memory_bus_width", 'getattr(properties, "memory_bus_width", 5120)')
mp.write_text(mt, encoding="utf-8")
print("Patched moe.py for CUDA 13")
PY

echo "=== 2) Downloading Plato-v3-Heretic delta & merge script ==="
python - <<'PY'
from huggingface_hub import hf_hub_download
for fn in ["merge_qwen4_hf.py", "plato_v3_heretic_v2_delta.safetensors"]:
    p = hf_hub_download("smoothovalrock/Qwen4-35B-A3B-Plato-v3", fn, local_dir="/workspace/models/plato_delta")
    print("Downloaded:", p)
PY

echo "=== 3) Merging Qwen/Qwen4-35B-A3B + plato_v3_heretic_v2_delta -> BF16 checkpoint ==="
if [ ! -f /workspace/models/Qwen4-35B-A3B-Plato-v3-Heretic/config.json ]; then
  python /workspace/models/plato_delta/merge_qwen4_hf.py \
    --base-model Qwen/Qwen4-35B-A3B \
    --delta /workspace/models/plato_delta/plato_v3_heretic_v2_delta.safetensors \
    --out-dir /workspace/models/Qwen4-35B-A3B-Plato-v3-Heretic
fi

echo "=== 4) Downloading frozen Nemotron 3.5 streaming 0.6B encoder ==="
if [ ! -f /workspace/models/nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b.nemo ]; then
  python - <<'PY'
from huggingface_hub import hf_hub_download
p = hf_hub_download(
    "nvidia/nemotron-3.5-asr-streaming-0.6b",
    "nemotron-3.5-asr-streaming-0.6b.nemo",
    local_dir="/workspace/models/nemotron-3.5-asr-streaming-0.6b",
)
print("Downloaded Nemotron:", p)
PY
fi

echo "=== SETUP COMPLETE ==="
ls -lh /workspace/models/
