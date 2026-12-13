# plato-duplex

> **Debugging or bringing this up on the desktop?** Start with **[`DESKTOP_HANDOFF.md`](DESKTOP_HANDOFF.md)** — it covers all inspirations & product links (Familiar-1, Rime Prism, AmphionLive-1.0, Plato's Key `cb_eval`), verified training results, Hugging Face weight links, and the step-by-step 24 GB AMD desktop debugging checklist (including known gotchas).

Adapts **Qwen4-35B-A3B-Plato-v3-Heretic** into an 80 ms (12.5 Hz) full-duplex voice interaction Thinker following the Apache-2.0 **AmphionLive-1.0** (`arXiv:2612.13684`) recipe, while keeping all 256 routed MoE experts and the 20B PLE table frozen so the trained trunk LoRA patches directly back into your local desktop GGUF via `patch_qwen4_gguf.py` in ~18s.

## Architecture
- **Ears:** Frozen `nvidia/nemotron-3.5-asr-streaming-0.6b` (cache-aware FastConformer, 16 kHz → 80 ms frames, 1024-dim, `[56, 1]` right context, `USER_FRAME_LAG = 1`).
- **Projector & Duplex Heads:** 2-layer `AudioProjector(1024 → 2048 → 2048)`, causal 38-frame `UserChannelFusion` (zero-init gates), and `CausalAudioYieldHead` with `h_null` dropout for active-writing barge-in detection.
- **Thinker:** `Qwen4-35B-A3B-Plato-v3-Heretic` (`vocab_size=248320`, 100% bit-for-bit tokenizer match with `EmiliaDuplex-Compact`!), rank-64 LoRA on the 250 GGUF-patchable dense trunk matrices (`self_attn`, `linear_attn`, `shared_expert`).
- **Mouth (Decoupled, Frozen):** `AmphionLive/AmphionLive-1.0-Talker` (48 kHz causal Dots TTS) or local streaming TTS (Kokoro / Qwen3-TTS) driven purely by the Thinker's text stream.
- **Silent Turbo Mode (`<tool_call>`):** Unthrottled text generation when emitting tool calls or reasoning — Talker stays silent and audio frames queue until tool output returns.

## 3-Stage Training Pipeline
1. **Stage 1 (`--stage 1`):** AudioProjector alignment (3,000 updates on English ASR; backbone + encoder frozen).
2. **Stage 2 (`--stage 2`):** Rank-64 trunk LoRA ASR adaptation (English ASR; encoder frozen).
3. **Stage 3 (`--stage 3`):** Full-duplex LoRA + `UserChannelFusion` + `CausalAudioYieldHead` on `AmphionLive/EmiliaDuplex-Compact` (`PAD` weight `0.05`, `h_null` dropout `0.3/0.5`).

## Quick Start on RunPod (1× H200 / B200)
```bash
bash scripts/setup_runpod.sh
python scripts/verify_qwen4_ple.py --model /workspace/models/Qwen4-35B-A3B-Plato-v3-Heretic
python -m plato_duplex.train --stage 1 --model /workspace/models/Qwen4-35B-A3B-Plato-v3-Heretic --out /workspace/runs/stage1
```
