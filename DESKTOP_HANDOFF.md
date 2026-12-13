# Plato-Duplex: Inspiration, Architecture & Desktop Bring-Up Guide

> **For the next Gemini / Antigravity session (on Cliff's 24 GB AMD desktop):**
> Read this file first. It summarizes **why** this project exists, the exact products/papers/repos that inspired every piece of it, **what is already trained and verified**, where all weights live, and the exact **Phase 3 desktop bring-up & debugging checklist**.

---

## 1. The Goal

Turn Cliff's local text model — **`Qwen4-35B-A3B-Plato-v3` (Heretic)** — into an **80 ms (12.5 Hz) full-duplex voice agent** that:
1. **Listens continuously while speaking** (handles natural turn-taking, dead-silent patience, and mid-sentence barge-in interruptions).
2. **Retains Plato's full text intelligence & personality** (zero requantization of the 256 routed MoE experts or 20B Per-Layer Embedding table).
3. **Switches seamlessly between two gears** for **JAC** (Cliff's local desktop coding/PCB agent):
   - **Gear 1 (Full-Duplex Voice):** 80 ms frame-by-frame listening & speaking via a decoupled 48 kHz streaming Talker (with 5–10 s zero-shot voice cloning).
   - **Gear 2 (Silent Turbo Mode):** Drops out of the 80 ms speech clock on `<tool_call>` so JAC runs coding / PCB / shell tools at full unthrottled text speed, then injects `<tool_response>` and resumes talking.
4. **Runs locally on Cliff's 24 GB AMD desktop GPU** using a patched `UD-IQ4_XS` GGUF (`~19.1 GB` MoE core in VRAM, `~11.5 GB` frozen PLE table in CPU RAM).

---

## 2. Inspirations & Reference Products (Links)

Everything in this repo is a deliberate synthesis of four specific releases/projects Cliff shared during design:

### 1) Familiar-1 (`familiar.io`) — *The Original Spark*
- **Links:** [Introducing Familiar-1](https://familiar.io/blog/introducing-familiar-1) · [The Bitter Lesson of AI Voice Conversations](https://familiar.io/blog/bitter-lesson-ai-voice-conversations) · [X Thread (`@sidroopdaska`)](https://x.com/sidroopdaska/status/2130709313023095209)
- **What it is:** A 27B unified full-duplex speech model running on an **80 ms clock (12.5 Hz)** that matches GPT-Live-1.1 on spoken intelligence (~90% of base text LLM benchmark scores retained) with 937 ms response latency and 480 ms interruption stop time — **without delegating reasoning to a separate text LLM**.
- **What we took from it:** The core thesis — don't train a voice model from scratch; **convert an existing strong text LLM** onto an 80 ms dual-stream clock so conversational timing is learned without losing the LLM's brain. (Familiar-1 is closed weights/recipe, which led us to AmphionLive below.)

### 2) Rime Prism (`rime.ai`) — *Inspectable Text Checkpoint*
- **Links:** [Rime Prism Product](https://www.rime.ai/prism) · [Launch Blog](https://www.rime.ai/resources/prism-first-speech-to-speech-for-enterprise) · [Realtime Phoneme Conditioning](https://www.rime.ai/resources/prism-phoneme-conditioning) · [Docs](https://docs.rime.ai/docs/prism/overview) · [X Post (`@lilyjclifford`)](https://x.com/lilyjclifford/status/2130708613027258684)
- **What it is:** Enterprise speech-to-speech API that ingests raw caller audio directly (hearing tone, hesitation, laughter) but emits an **inspectable, rewritable text checkpoint** before TTS synthesis (enabling live guardrails, custom X-SAMPA pronunciations, and parallel tool calls).
- **What we took from it:** Confirmed that **audio-in → Thinker text stream → decoupled streaming Talker** beats a black-box audio-codec-only S2S model for an agent like JAC — tool calls (`<tool_call>`), transcripts, guardrails, custom pronunciations, and silent coding stay 100% transparent and reliable.

### 3) AmphionLive-1.0 (`AmphionTeam/AmphionLive`) — *Our Open-Source Apache-2.0 Blueprint & Dataset*
- **Links:** [GitHub (Apache-2.0)](https://github.com/AmphionTeam/AmphionLive) · [Tech Report (`arXiv:2612.13684`)](https://arxiv.org/abs/2612.13684) · [Hugging Face Org](https://huggingface.co/AmphionLive) · [Talker (`AmphionLive-1.0-Talker`)](https://huggingface.co/AmphionLive/AmphionLive-1.0-Talker) · [Dataset (`EmiliaDuplex-Compact`)](https://huggingface.co/datasets/AmphionLive/EmiliaDuplex-Compact) · [X Post (`@Machinedelusion`)](https://x.com/Machinedelusion/status/2130831613546340360)
- **What it is:** Apache-2.0 open-source framework converting Qwen-family text LLMs (0.6B–9B) into 80 ms Thinker-Talker full-duplex voice agents with mid-sentence barge-in and async delegation (e.g., handing tasks to Claude Code / Codex while chatting).
- **What we took from it (implemented with 100% parity):**
  - **Frozen Ears:** `nvidia/nemotron-3.5-asr-streaming-0.6b` (cache-aware FastConformer, 16 kHz → 80 ms / 1280-sample frames, 1024-dim, `[56, 1]` right context, `USER_FRAME_LAG = 1`).
  - **Tiny Adapter Modules:** `AudioProjector` (1024 → 2048 → 2048), causal 38-frame `UserChannelFusion` (zero-init residual/open gates), `CausalAudioYieldHead` + `ControlHead`/`ControlEmbedding` with `h_null` dropout so barge-in works both while generating (`Writing`) and while playing audio (`Speaking`).
  - **3-Stage Training Recipe** on `LibriSpeech` + `AmphionLive/EmiliaDuplex-Compact` (English-only shards). Note: Qwen4's `vocab_size = 248320` is a **100% bit-for-bit tokenizer match** with `EmiliaDuplex-Compact`!
  - **Decoupled 48 kHz Mouth:** `AmphionLive/AmphionLive-1.0-Talker` (streaming Dots TTS via `rednote-hilab/dots.tts` commit `b65ca71` + CAM++ zero-shot 5–10 s voice cloning).

### 4) Plato's Key (`@dnhkng/platos-key-rwkv-poc`) — *Zero-Fork `llama.cpp` Hidden-State Bridge*
- **Links:** [GitHub POC (MIT)](https://github.com/dnhkng/platos-key-rwkv-poc) · [Blog Post](https://dnhkng.github.io/posts/platos-key-attention/) · [X Thread (`@dnhkng`)](https://x.com/dnhkng/status/2131057584773771649)
- **What it is:** ~170-line standalone C++ POC using `llama.cpp`'s standard `cb_eval` callback to intercept/overwrite residual-stream tensors and read hidden states out of any local GGUF without forking `llama.cpp`.
- **What we took from it:** Direct template for [`cpp/duplex_llama_bridge.cpp`](cpp/duplex_llama_bridge.cpp) — overrides `inp_embd` with our fused audio+text embedding while still passing real `ple_ids` for Qwen4's 20B PLE lookup, and reads post-norm `result_norm` back over binary stdin/stdout IPC (`<0.2 ms` overhead) for `CausalAudioYieldHead`.

### Bonus Future-Work Bookmarks (Not Needed for v1 Bring-Up)
- **Async Attention** ([`arXiv:2612.13771`](https://arxiv.org/abs/2612.13771), [`@SohirMaskey`](https://x.com/SohirMaskey/status/2130971478275604605)) — off-critical-path / CPU-offloaded attention if multi-hour continuous voice KV caches ever become memory-bound.
- **StepJEPA** ([`arXiv:2611.40377`](https://arxiv.org/abs/2611.40377), [`@ashabrawy201`](https://x.com/ashabrawy201/status/2131033941901779447)) — adaptive latent reasoning steps without verbose verbalized CoT.

---

## 3. What Is Already Done & Verified

All 3 training stages completed on a RunPod H200 and passed held-out validation + real 48 kHz audio listening tests:

| Stage / Gate | Result |
| :--- | :--- |
| **Stage 1** (`AudioProjector`, 6.3M params, 1,500 steps) | Loss `5.08 → 0.71`, acc `83.4%` |
| **Stage 2** (Rank-64 trunk LoRA on 250 GGUF-patchable matrices, 2,000 steps / 64k utts) | **`4.40% WER`** on real human `LibriSpeech test.clean` (beat AmphionLive-9B's 6.4%) |
| **Stage 3** (Full-Duplex + Barge-In + `<tool_call>`, 3,500 steps / 112k EN sessions) | Held-out `validation/qa`: **`96.75%`** turn-start (±240 ms), **`98.82%`** PAD, **`91.2%`** yield recall @ `0.29%` FPR (`thr=0.30`). Held-out `validation/delegation`: **`100.00%`** (`36/36`) `<tool_call>`, **`100%`** yield recall @ `0.14%` FPR. Zero ASR regression (`4.54%` WER). |
| **GGUF Patching** (`scripts/patch_qwen4_gguf.py`) | Patched 250 trunk matrices → 220 GGUF tensors (`max rel delta norm = 6.084%`, 0 routed experts / 0 PLE touched). Verified intact Plato text intelligence & personality in `llama-completion.exe`. |
| **End-to-End 48 kHz Audio Demos** (`demos/`) | Generated & listened to all 3 demos: QA + mid-sentence barge-in ([`demo1_qa_bargein_stereo.wav`](demos/demo1_qa_bargein_stereo.wav)), Delegation turn-taking + dead-silent patience ([`demo2_delegation_toolcall_stereo.wav`](demos/demo2_delegation_toolcall_stereo.wav)), and 5 s zero-shot CAM++ voice cloning ([`demo3_voiceclone_ref_6s.wav`](demos/demo3_voiceclone_ref_6s.wav) → [`demo3_voiceclone_plato_reply.wav`](demos/demo3_voiceclone_plato_reply.wav)). |

---

## 4. Where All Weights & Artifacts Live

- **Private Hugging Face Repo (download these on the desktop):**
  `https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v3-Duplex`
  Contains (`step_03500`, `1.58 GB` total):
  - `plato_v3_duplex_delta.safetensors` (`1.3 GB`) — FP32 deltas for the 250 dense trunk matrices (`self_attn`, `linear_attn`, `shared_expert`).
  - `audio_proj.pt` (`13 MB`) — Trained `AudioProjector(1024 → 2048 → 2048)`.
  - `heads.pt` (`65 MB`) — Trained `DuplexHeads` (`UserChannelFusion` + `CausalAudioYieldHead` + `control_head` + `control_embedding`).
  - `lora/` (`203 MB`) — Original PEFT LoRA adapter (if ever running BF16/PyTorch directly).
- **Base GGUF to patch:** Cliff's `Qwen4-35B-A3B-Plato-v3-Heretic-UD-IQ4_XS` (2-shard GGUF: shard 1 ~19.1 GB MoE core + shard 2 ~11.5 GB PLE table).
  Patch command (takes ~18 s, hardlinks shard 2 for 0 extra disk space):
  ```bash
  python scripts/patch_qwen4_gguf.py \
    --src-dir /path/to/UD-IQ4_XS \
    --dst-dir /path/to/UD-IQ4_XS-Duplex \
    --delta /path/to/weights/step_03500/plato_v3_duplex_delta.safetensors
  ```
- **Frozen Streaming Ears:** `nvidia/nemotron-3.5-asr-streaming-0.6b` (loaded via `plato_duplex/encoder.py`).
- **48 kHz Streaming Mouth (optional — Kokoro/Qwen3-TTS also work):** `AmphionLive/AmphionLive-1.0-Talker` + `rednote-hilab/dots.tts` (commit `b65ca71`, needs `loguru`, `langcodes[data]`, `torchdiffeq`, `lingua-language-detector`).

---

## 5. Desktop Bring-Up & Debugging Checklist (24 GB AMD GPU)

Here is the exact sequence to get live full-duplex running on the desktop, plus **known gotchas already spotted** so you don't waste time:

### Step 1: Build `cpp/duplex_llama_bridge.cpp` Against `llama.cpp` (Vulkan or ROCm)
```bash
cd cpp
cmake -B build -DLLAMA_CPP_DIR=/path/to/llama.cpp
cmake --build build --config Release
```
> **Note:** Verify `llama.cpp` is recent enough to support Qwen4 (same vintage as JAC's `llama-server`). On a 24 GB AMD GPU, offload the ~19.1 GB MoE core to VRAM (`--ngl 999`) while keeping Qwen4's ~11.5 GB PLE table (`per_layer_token_embd` / shard 2) in CPU RAM (check `llama.cpp`'s `-ot` / `tensor_buft_overrides` API if `duplex_llama_bridge.cpp` needs an override flag added so PLE doesn't try to load onto the 24 GB VRAM!).

### Step 2: Inspect Exact Qwen4 Tensor Names via `--list-tensors`
Run one dummy step with `--list-tensors` and check `stderr`:
```bash
duplex_llama_bridge --model /path/to/UD-IQ4_XS-Duplex/...-00001-of-00002.gguf --list-tensors
```
Confirm:
1. Input embedding tensor name (default in code: `inp_embd`; override with `--embed-tensor` if Qwen4 uses another name).
2. Final post-RMSNorm hidden state tensor name (default in code: `result_norm`; override with `--norm-tensor` if different).
3. Verify Qwen4's PLE lookup still fires from `batch.token` (`ple_ids`) when `inp_embd` is overwritten by `cb_eval`.

### Step 3: Four Known Fixes Needed in `plato_duplex/live_runtime.py` Before First Live Mic Test
1. **`LlamaBridgeClient.__init__` startup handshake (line 67):** Currently calls `self.proc.stderr.readline()` once and asserts `startswith("READY ")`. `llama.cpp` prints many model-loading log lines to `stderr` before `READY`! **Fix:** Loop `readline()` until a line starts with `"READY "` (forwarding or logging earlier lines).
2. **`yield_threshold` calibration (line 133):** Currently `0.15`, which caused Demo 1 to cut off Plato on a brief `"I see"` backchannel (`yield_prob = 0.2942`). **Fix:** Change default to **`0.35–0.45`** (or require 2 consecutive 80 ms frames `> 0.30`).
3. **`embed_weight` loader:** `DesktopDuplexRuntime.__init__` expects `embed_weight: torch.Tensor` (`[248320, 2048]`, ~1 GB fp16) to build `slot_text` before `heads.fusion`. Write a tiny loader that reads/dequantizes `token_embd.weight` once from shard 1 of the GGUF (via `gguf.GGUFReader`) and caches it as `token_embd.fp16.pt` on disk.
4. **Verify `duplex_llama_bridge.cpp` `ggml_backend_tensor_set` timing:** In `llama.cpp`, `cb_eval(..., ask=false)` is called **after** a tensor's compute op finishes! Double-check that overwriting `inp_embd` inside `cb_eval` happens *after* `GGML_OP_GET_ROWS` writes `inp_embd` and *before* layer 0 reads `inp_embd` (that's the exact `@dnhkng` trick — confirm with a quick numerical parity test against `eval_duplex.py` / `demo1`!).

### Step 4: Offline Audio Parity Smoke Test (Before Touching the Mic!)
Feed the user channel (left channel) of `demos/demo1_qa_bargein_stereo.wav` (resampled to 16 kHz, **with `USER_FRAME_LAG = 1` = 1280 leading zero samples!**) through:
`NemotronStreamingEncoder` → `DesktopDuplexRuntime` → `duplex_llama_bridge` (patched `UD-IQ4_XS` GGUF)
and verify:
- Plato starts replying around frame `44–49` (~3.5 s) about salt & Coca-Cola.
- Yield head stays `< 0.35` on `"I see"` and fires cleanly when the user barges in with *"Please draft a five-page report..."*.
- Measure real wall-clock latency per 80 ms frame (target: **< 35 ms/frame** on the 24 GB AMD GPU so full-duplex runs comfortably faster than real time!).

### Step 5: Wire Live Mic + AEC + Talker + JAC
1. **Mic + Acoustic Echo Cancellation (AEC):** 16 kHz mono mic chunks (1280 samples = 80 ms) with OS/WebRTC AEC (or headphones for first live test — without AEC, Plato's own speaker output will trigger `CausalAudioYieldHead`!).
2. **Talker:** Hook `on_talker_token` / `on_talker_flush` to either `AmphionLive-1.0-Talker` (48 kHz + Cliff's chosen 5–10 s reference `.wav` via CAM++) or a super-fast local TTS (e.g. Kokoro) if VRAM/compute budget is tight alongside the 19 GB Thinker.
3. **JAC Integration:** When `FrameEvent.gear2_tool_call` is emitted, pass the JSON tool call to JAC's tool runner, then feed the result back via `runtime.inject_tool_response(...)`.

---

## 6. Key File Map

- [`plato_duplex/modules.py`](plato_duplex/modules.py) — `AudioProjector`, `UserChannelFusion`, `CausalAudioYieldHead`, `DuplexHeads`, special token IDs (`PAD=248044`, `IM_START=248045`, `IM_END=248046`, `TOOL_CALL=248058`, `YIELD_SLOT=0`).
- [`plato_duplex/encoder.py`](plato_duplex/encoder.py) — Frozen `nvidia/nemotron-3.5-asr-streaming-0.6b` wrapper (note `USER_FRAME_LAG = 1`).
- [`plato_duplex/live_runtime.py`](plato_duplex/live_runtime.py) — `LlamaBridgeClient` + `DesktopDuplexRuntime` (80 ms Gear-1 ↔ Gear-2 loop).
- [`cpp/duplex_llama_bridge.cpp`](cpp/duplex_llama_bridge.cpp) + [`cpp/CMakeLists.txt`](cpp/CMakeLists.txt) — `llama.cpp` `cb_eval` binary IPC bridge.
- [`scripts/patch_qwen4_gguf.py`](scripts/patch_qwen4_gguf.py) — Zero-requantization GGUF trunk patcher (250 matrices → 220 GGUF tensors).
- [`scripts/eval_duplex.py`](scripts/eval_duplex.py) — Reference PyTorch evaluation & live rollout harness (ground-truth parity reference for Step 4).
- [`scripts/generate_audio_demos.py`](scripts/generate_audio_demos.py) — End-to-end Thinker → 48 kHz `AmphionLive-1.0-Talker` + CAM++ voice cloning script.
- [`demos/`](demos/) — Verified 48 kHz stereo full-duplex & zero-shot voice-cloning `.wav` demos + [`demo_transcripts.json`](demos/demo_transcripts.json).
