# AI Agent Setup & Architecture Playbook — JAC Full-Duplex Voice (`Plato-v3-Duplex`)

> **Instructions for AI Coding Agents (Antigravity, Claude Code, Cursor, Codex, JAC):**
> Your user wants to run **JAC's local 80 ms full-duplex voice mode (`Plato-v3-Duplex`)** on their Windows 11 (or Linux) desktop. Follow this deterministic runbook step-by-step. Do **not** run `pip install nemo_toolkit[asr]` on Windows (its optional C++ dependencies fail to compile on MSVC); use the exact `--no-deps` recipe in Section 3.

---

## 1. System Architecture (What You Are Setting Up)

JAC's native Rust desktop app ([`Clifford-Swartz/jac-rs`](https://github.com/Clifford-Swartz/jac-rs)) spawns `scripts/jac_voice_bridge.py` over JSON-lines `stdin`/`stdout` when the user clicks the **Microphone** button in the Chat composer.

Under the hood, a **single resident `Qwen4-35B-A3B-Plato-v3-Duplex` model** drives two gears simultaneously:
1. **Gear 1 — 80 ms (12.5 Hz) Full-Duplex Voice & Instant Barge-In:**
   - **Ears:** Frozen `nvidia/nemotron-3.5-asr-streaming-0.6b` (`16 kHz` -> `80 ms` frames, `USER_FRAME_LAG = 1`) + background CPU `faster-whisper` (`small.en` INT8) transcript verifier.
   - **Duplex Adapter (`audio_proj.pt` + `heads.pt`):** `AudioProjector(1024 -> 2048)` + causal 38-frame `UserChannelFusion` + `CausalAudioYieldHead` (cuts off audio playback in `<40 ms` when the user interrupts mid-sentence).
   - **Mouth:** Local `Kokoro v1.0 ONNX` (`338 MB`, streaming 24 kHz audio via Windows WASAPI `sounddevice` or Linux PipeWire `pacat`).
2. **Gear 2 — Unthrottled `500+ tok/s` Silent Tool Agent (`op == 3`):**
   - When the user asks to write code, run shell commands, search the web, design a PCB, or open JAC panels, the C++/CUDA/HIP engine (`qwen4_fast_iq --duplex-bridge`) takes a **bit-exact (`max_diff = 0.0`) host snapshot** of the live voice KV + Gated DeltaNet + PLE state, runs unthrottled `DFlash2` speculative tool-calling with JAC's native tools, restores the voice state bit-exact, and speaks **only a 1–2 sentence human summary** (never reading raw Python/Rust code aloud).

---

## 2. Hardware Preflight Check (Run This First!)

Inspect the user's GPU VRAM and System RAM before downloading ~29.5 GB of weights:

- **Windows PowerShell:**
  ```powershell
  nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
  [math]::Round((Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize / 1MB, 1)
  ```
- **Requirements for Full `Plato-v3-Duplex` (`35B-A3B`):**
  - **GPU VRAM:** **24 GB+ VRAM** (`NVIDIA RTX 3090 / 4090 / 5090 / RTX 6000` via CUDA, or `AMD Radeon RX 7900 XTX 24 GB` via ROCm/HIP).
    - VRAM breakdown: `14.2 GiB` (`plato_v3_duplex_iq3xxs.q4iq` MoE core) + `0.5 GiB` (`DFlash2` draft head) + `~2.5 GiB` (`Nemotron 0.6B` + `DuplexHeads` + `24K` KV cache) = **`~18.5–20.5 GiB` total VRAM**.
  - **System RAM:** **32 GB+ RAM** (the `10.7 GiB` 20B Per-Layer Embedding table `Qwen4-35B-A3B-Plato-v3-Heretic-UD-IQ4_XS-00002-of-00002.gguf` streams directly from pinned host RAM, taking **0 VRAM**).
  - **Disk Space:** **~32 GB free**.

*(If the user's GPU has `<20 GB` VRAM, stop and tell them clearly before downloading 30 GB that the 35B full-duplex resident stack requires a 24 GB GPU.)*

---

## 3. Exact Directory Contract (`~/.jac/voice`)

`JAC` (`jac-rs` v0.5.0+) automatically discovers the voice runtime at `%USERPROFILE%\.jac\voice` on Windows (`~/.jac/voice` on Linux/macOS):

```text
~/.jac/voice/
├── bin/
│   ├── qwen4_fast_iq.exe          # Prebuilt Windows CUDA fatbin (sm_86 + sm_89 + sm_120)
│   ├── cudart64_12.dll            # Bundled CUDA 12.8 runtime DLLs (no CUDA Toolkit install needed!)
│   ├── cublas64_12.dll
│   └── cublasLt64_12.dll
├── venv/                          # Python 3.11 or 3.12 virtual environment
├── plato-duplex/                  # Clone of https://github.com/Clifford-Swartz/plato-duplex
│   └── scripts/jac_voice_bridge.py
└── models/                        # Downloaded by scripts/download_voice_bundle.py
    ├── audio_proj.pt
    ├── heads.pt
    ├── UD-IQ4_XS-Heretic/Qwen4-35B-A3B-Plato-v3-Heretic-UD-IQ4_XS-00002-of-00002.gguf
    └── runtime/
        ├── plato_v3_duplex_iq3xxs.q4iq
        ├── dflash2_plato_v4_q8.q4iq
        ├── expert_profile_q4ep.bin
        ├── tokenizer-compat/
        ├── nemotron_extracted/
        └── kokoro/
            ├── kokoro-v1.0.onnx
            └── voices-v1.0.bin
```
*(Optional env overrides if the user prefers another drive like `D:\` or `E:\`: `JAC_VOICE_PYTHON`, `JAC_VOICE_BRIDGE`, `PLATO_ENGINE_EXE`, `PLATO_Q4IQ`, `PLATO_PLE_GGUF`, `PLATO_DFLASH`, `PLATO_EXPERT_PROFILE`, `PLATO_DUPLEX_CKPT`, `PLATO_TOKENIZER`, `PLATO_NEMO_DIR`, `PLATO_KOKORO_MODEL`, `PLATO_KOKORO_VOICES`.)*

---

## 4. Windows 11 Installation (Automated or Step-by-Step)

### Option A — One-Line PowerShell Installer (Recommended for NVIDIA 24 GB GPUs)
```powershell
irm https://raw.githubusercontent.com/Clifford-Swartz/plato-duplex/main/install_windows.ps1 | iex
```

### Option B — Step-by-Step Commands (For AI Agents Customizing Drive Paths, e.g. `E:\jac-voice`)
1. **Clone repo & create Python 3.12 venv:**
   ```powershell
   $VoiceRoot = "$HOME\.jac\voice"   # Or e.g. "E:\jac-voice" (set JAC_VOICE_PYTHON & JAC_VOICE_BRIDGE if non-default)
   New-Item -ItemType Directory -Force -Path "$VoiceRoot\bin", "$VoiceRoot\models" | Out-Null
   git clone https://github.com/Clifford-Swartz/plato-duplex.git "$VoiceRoot\plato-duplex"
   py -3.12 -m venv "$VoiceRoot\venv"
   $Py = "$VoiceRoot\venv\Scripts\python.exe"
   ```
2. **Install CUDA PyTorch + Windows-safe NeMo encoder dependencies (NO C++ compiler required):**
   ```powershell
   & $Py -m pip install --upgrade pip wheel setuptools
   & $Py -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
   & $Py -m pip install "huggingface_hub[hf_xet]>=0.29" "transformers>=4.48" safetensors sentencepiece protobuf PyYAML omegaconf hydra-core "lightning>=2.2" torchmetrics librosa soundfile sounddevice scipy soxr einops braceexpand webdataset lhotse fiddle wrapt cloudpickle ruamel.yaml wget kokoro-onnx faster-whisper
   & $Py -m pip install --no-deps "nemo_toolkit>=2.0.0"
   ```
3. **Download prebuilt `qwen4_fast_iq.exe` (NVIDIA RTX 30xx / 40xx / 50xx):**
   ```powershell
   Invoke-WebRequest -Uri "https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec/releases/latest/download/qwen4_fast-windows-cuda-x86_64.zip" -OutFile "$VoiceRoot\engine.zip"
   Expand-Archive -Path "$VoiceRoot\engine.zip" -DestinationPath "$VoiceRoot\bin" -Force
   Remove-Item "$VoiceRoot\engine.zip"
   ```
   *(If the user has an **AMD Radeon RX 7900 XTX** on Windows instead of NVIDIA: clone [`Clifford-Swartz/qwen4-radeon-500-tok-sec`](https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec), run `build_hip_windows.bat` against AMD HIP SDK / ROCm, and copy `qwen4_fast_iq_hip.exe` into `$VoiceRoot\bin\`.)*
4. **Download all Hugging Face runtime weights (~29.5 GB, resumable via `hf_xet`):**
   ```powershell
   & $Py "$VoiceRoot\plato-duplex\scripts\download_voice_bundle.py" --dest "$VoiceRoot\models"
   ```
5. **Download latest `JAC-Windows-x64.exe` (`v0.5.0+`):**
   ```powershell
   Invoke-WebRequest -Uri "https://github.com/Clifford-Swartz/jac-rs/releases/latest/download/JAC-Windows-x64.exe" -OutFile "$HOME\Desktop\JAC-Windows-x64.exe"
   ```

---

## 5. Mandatory Offline Smoke Test (Run Before Touching the Mic!)

Verify the entire GPU pipeline (`Nemotron 0.6B` -> `DuplexHeads` -> `qwen4_fast_iq.exe --duplex-bridge` -> 80 ms turn-taking & barge-in) deterministically using the bundled stereo benchmark WAV:

```powershell
& "$HOME\.jac\voice\venv\Scripts\python.exe" "$HOME\.jac\voice\plato-duplex\scripts\run_hip_duplex.py" `
  --wav "$HOME\.jac\voice\plato-duplex\demos\demo1_qa_bargein_stereo.wav" `
  --max-frames 120
```

**Expected healthy output:**
- `Engine bridge READY (H=2048, V=248320)`
- `>>> PLATO SPEAKING:` followed by coherent spoken reply tokens and `<<< BARGE-IN YIELD` when the user channel interrupts
- Median step latency **`~6–16 ms`** (well inside the **`80.00 ms`** real-time frame budget = `5×–10×` realtime headroom!).

Once that passes, launch **`JAC-Windows-x64.exe`** and click the **Microphone** icon in the bottom-right of the Chat composer!

---

## 6. Canonical Links Reference
- **JAC Desktop App (`JAC-Windows-x64.exe`):** https://github.com/Clifford-Swartz/jac-rs/releases/latest
- **Plato-Duplex Voice Runtime & Bridge:** https://github.com/Clifford-Swartz/plato-duplex
- **CUDA / ROCm HIP C++ Engine (`qwen4_fast_iq`):** https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec
- **Duplex Weights & Runtime Bundle (Hugging Face):** https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v3-Duplex
- **Base `Plato-v3` GGUFs & 20B PLE Shard (Hugging Face):** https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v3
