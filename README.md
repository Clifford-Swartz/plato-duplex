# plato-duplex — 80 ms Full-Duplex Voice + `500 tok/s` Gear-2 Tool Agent for JAC

Turns **`Qwen4-35B-A3B-Plato-v3`** into a local **80 ms (12.5 Hz) full-duplex voice agent** with mid-sentence barge-in and unthrottled **`500+ tok/s` `DFlash2` Gear-2 tool execution** inside **[JAC (`jac-rs`)](https://github.com/Clifford-Swartz/jac-rs)** on **Windows 11 (NVIDIA CUDA / AMD HIP)** and **Linux (AMD ROCm / NVIDIA CUDA)**.

- **Using an AI coding agent (Antigravity, Claude Code, Cursor, Codex) to set this up?** Point it straight at **[`AI_SETUP_GUIDE.md`](AI_SETUP_GUIDE.md)**.
- **Deep architectural & training notes:** See **[`DESKTOP_HANDOFF.md`](DESKTOP_HANDOFF.md)**.

---

## Windows 11 Quickstart (24 GB NVIDIA RTX 3090 / 4090 / 5090 + 32 GB RAM)

Open PowerShell and run:

```powershell
irm https://raw.githubusercontent.com/Clifford-Swartz/plato-duplex/main/install_windows.ps1 | iex
```

This automatically:
1. Creates `%USERPROFILE%\.jac\voice\venv` with CUDA PyTorch + Windows-safe NeMo streaming encoder, `Kokoro v1.0 ONNX`, and `faster-whisper` (**no Visual Studio or CUDA Toolkit installation needed**).
2. Downloads prebuilt **`qwen4_fast_iq.exe`** (+ bundled CUDA 12.8 DLLs) from [`Clifford-Swartz/qwen4-radeon-500-tok-sec`](https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec/releases/latest).
3. Downloads the ready-to-run **`Plato-v3-Duplex`** runtime bundle from [`smoothovalrock/Qwen4-35B-A3B-Plato-v3-Duplex`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v3-Duplex) + the 20B host-RAM PLE shard from [`smoothovalrock/Qwen4-35B-A3B-Plato-v3`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v3).
4. Drops **`JAC-Windows-x64.exe`** onto your Desktop — open JAC and click the **Microphone** button!

---

## Architecture Highlights

- **Ears:** Frozen `nvidia/nemotron-3.5-asr-streaming-0.6b` (cache-aware FastConformer, 16 kHz → 80 ms frames, 1024-dim, `USER_FRAME_LAG = 1`, **`4.40% WER`** on `LibriSpeech test.clean`).
- **Projector & Duplex Heads (`audio_proj.pt` + `heads.pt`):** 2-layer `AudioProjector(1024 → 2048 → 2048)`, causal 38-frame `UserChannelFusion`, and `CausalAudioYieldHead` (`h_null` dropout) for `<40 ms` mid-sentence barge-in cutoff.
- **Thinker + Two-Gear Engine (`qwen4_fast_iq --duplex-bridge`):**
  - **Gear 1 (Voice):** Runs at `~8–12 ms` per `80 ms` frame (`14.2 GiB` VRAM MoE trunk + `10.7 GiB` 20B PLE in host RAM).
  - **Gear 2 (`op == 3` Silent Turbo Tool Runner):** Takes a bit-exact (`max_diff = 0.0`) host snapshot of live KV/GDN/PLE state, executes multi-step JAC coding/shell/PCB/datasheet/web tools at `500+ tok/s` with `DFlash2`, restores the voice session bit-exact, and speaks **only a crisp 1–2 sentence summary** via `Kokoro v1.0 ONNX`.

## License

MIT + NO CLAUDE License (`MITNC-1.0` / `LicenseRef-MITNC-1.0`) — see [`LICENSE`](./LICENSE).