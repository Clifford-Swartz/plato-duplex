#!/usr/bin/env python3
"""Live & Offline 80 ms Full-Duplex Voice Runner on AMD RX 7900 XTX (qwen4_fast_hip + ROCm PyTorch).

Uses:
  - Frozen Nemotron 3.5 ASR Streaming 0.6B (`nemotron-3.5-asr-streaming-0.6b.nemo`) on ROCm GPU
  - Trained `audio_proj.pt` + `heads.pt` (UserChannelFusion + CausalAudioYieldHead) on ROCm GPU
  - `qwen4_fast_iq_hip_714 --duplex-bridge` running `plato_v3_duplex_iq3xxs.q4iq` (14.19 GiB VRAM)
    with 20B PLE active in host RAM (~8-10 ms/frame inside an 80 ms real-time budget!)
  - Optional Kokoro ONNX streaming TTS mouth for live `--mic` PipeWire conversation with instant barge-in!
"""
from __future__ import annotations

import argparse
import queue
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plato_duplex.encoder import FRAME_SAMPLES, SAMPLE_RATE, NemotronStreamingEncoder
from plato_duplex.live_runtime import DesktopDuplexRuntime, LlamaBridgeClient
from plato_duplex.modules import IM_END_ID, IM_START_ID, PAD_TOKEN_ID

DEFAULT_HIP_EXE = Path("/home/blackmamba/qwen4_fast_hip/qwen4_fast_iq_hip_714")
DEFAULT_Q4IQ = Path("/mnt/e/models/qwen4-35b-a3b/qwen4_fast/plato_v3_duplex_iq3xxs.q4iq")
DEFAULT_PLE = Path("/home/blackmamba/models/ple_iq4_nl.gguf")
DEFAULT_CKPT = Path("/home/blackmamba/models/plato-v3-duplex")
DEFAULT_TOK = Path("/home/blackmamba/models/tokenizer-compat")
DEFAULT_NEMO = Path("/mnt/e/models/plato-duplex/nemotron_extracted")

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful voice assistant. You talk with the user by voice and answer their questions directly."
)


def load_embed_from_q4iq(q4iq_path: Path) -> torch.Tensor:
    """Fast 0.2s load of BF16 `embed_tokens` [248320, 2048] directly from `.q4iq`."""
    t0 = time.perf_counter()
    with open(q4iq_path, "rb") as f:
        magic, ver, nt, _, _ = struct.unpack("<QIIQQ", f.read(32))
        assert magic == 0x31514934514E434E and ver == 1, f"Bad q4iq: {q4iq_path}"
        for _ in range(nt):
            raw = f.read(184)
            name = raw[:128].split(b"\x00", 1)[0].decode("ascii")
            off, nbytes, gtype, ndim, s0, s1, s2, s3 = struct.unpack("<QQII4q", raw[128:])
            if name == "embed_tokens":
                f.seek(off)
                buf = bytearray(f.read(nbytes))
                # gtype 30 = BF16
                t = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(s0, s1)
                print(
                    f"[duplex] Loaded embed_tokens {tuple(t.shape)} BF16 from {q4iq_path.name} "
                    f"in {time.perf_counter() - t0:.2f}s",
                    flush=True,
                )
                return t
    raise RuntimeError(f"embed_tokens not found in {q4iq_path}")


class HipDuplexBridgeClient(LlamaBridgeClient):
    """Drop-in `LlamaBridgeClient` backed by `qwen4_fast_iq_hip_714 --duplex-bridge`."""

    def __init__(
        self,
        hip_exe: Path,
        q4iq_path: Path,
        ple_path: Path,
        *,
        ctx_size: int = 8192,
        vram_reserve_mb: int = 4096,
    ):
        cmd = [
            str(hip_exe),
            "--duplex-bridge",
            "--model", str(q4iq_path),
            "--ple-gguf", str(ple_path),
            "--ctx", str(ctx_size),
            "--vram-reserve-mb", str(vram_reserve_mb),
            "--pad-id", str(PAD_TOKEN_ID),
        ]
        t0 = time.perf_counter()
        sp = Path.home() / "venvs/rocm714/lib/python3.14/site-packages"
        rocm_ld = ":".join([
            str(sp / "_rocm_sdk_libraries_gfx110X_all/lib"),
            str(sp / "_rocm_sdk_core/lib"),
            str(sp / "_rocm_sdk_devel/lib"),
        ])
        import os
        bridge_env = os.environ.copy()
        bridge_env["LD_LIBRARY_PATH"] = f"{rocm_ld}:{bridge_env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        bridge_env["ROCR_VISIBLE_DEVICES"] = "0"
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=bridge_env
        )
        assert self.proc.stderr is not None
        ready = self.proc.stderr.readline().decode("utf-8", errors="replace").strip()
        if not ready.startswith("READY "):
            err = self.proc.stderr.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"qwen4_fast_iq_hip_714 --duplex-bridge failed: {ready!r}\n{err}")
        parts = ready.split()
        self.hidden_size = int(parts[1])
        self.vocab_size = int(parts[2])
        print(
            f"[duplex] HIP bridge READY (H={self.hidden_size}, V={self.vocab_size}) "
            f"in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )


def run_wav_benchmark(
    wav_path: Path,
    rt: DesktopDuplexRuntime,
    encoder: NemotronStreamingEncoder,
    device: torch.device,
    *,
    system_prompt: str,
    max_frames: int = 350,
    channel: int = 0,
) -> None:
    samples, sr = sf.read(str(wav_path), dtype="float32")
    if samples.ndim > 1:
        samples = samples[:, channel]
    if sr != SAMPLE_RATE:
        g = int(np.gcd(sr, SAMPLE_RATE))
        samples = resample_poly(samples, SAMPLE_RATE // g, sr // g).astype(np.float32)

    # Apply USER_FRAME_LAG = 1 frame (80 ms = 1280 samples) matching training & demos
    lag_wav = np.concatenate([np.zeros(FRAME_SAMPLES, dtype=np.float32), samples])
    wav_t = torch.from_numpy(lag_wav)[None].to(device)
    wlen = torch.tensor([wav_t.shape[1]], dtype=torch.long, device=device)

    t_enc = time.perf_counter()
    with torch.no_grad():
        enc_all, _ = encoder.encode_batch(wav_t, wlen)
    enc_ms = (time.perf_counter() - t_enc) * 1000.0
    nf = min(enc_all.shape[1], max_frames)
    print(
        f"[duplex] Encoded {len(samples)/SAMPLE_RATE:.2f}s audio -> {enc_all.shape[1]} frames "
        f"in {enc_ms:.1f} ms ({enc_ms/max(1, enc_all.shape[1]):.2f} ms/frame on {device})",
        flush=True,
    )

    t_pf = time.perf_counter()
    rt.prefill_system_prompt(system_prompt)
    print(f"[duplex] Prefilled system prompt in {(time.perf_counter()-t_pf)*1000:.1f} ms", flush=True)

    step_times: list[float] = []
    cur_text: list[str] = []
    turns = 0
    yields = 0
    for f in range(nf):
        ts = time.perf_counter()
        ev = rt.step_audio_frame(enc_all[0, f])
        step_times.append((time.perf_counter() - ts) * 1000.0)
        if ev.token_id == IM_START_ID:
            turns += 1
            cur_text.clear()
            print(f"\n[frame {f:03d} | {f*0.08:5.2f}s] >>> PLATO SPEAKING:", end=" ", flush=True)
        if ev.text_piece:
            cur_text.append(ev.text_piece)
            print(ev.text_piece, end="", flush=True)
        if ev.gear2_tool_call:
            print(f"\n[frame {f:03d} | {f*0.08:5.2f}s] [GEAR-2 TOOL] {ev.gear2_tool_call}", flush=True)
        if ev.yield_fired:
            yields += 1
            print(f"\n[frame {f:03d} | {f*0.08:5.2f}s] <<< BARGE-IN YIELD (p={ev.yield_prob:.3f}) — CUT OFF!", flush=True)
        if ev.turn_finished:
            print(f"\n[frame {f:03d} | {f*0.08:5.2f}s] <<< TURN END", flush=True)

    arr = np.array(step_times)
    print("\n" + "=" * 64)
    print(
        f"BENCHMARK COMPLETE: {nf} frames ({nf*0.08:.2f}s audio) | turns={turns} | yields={yields}\n"
        f"  HIP+Duplex step latency: median={np.median(arr):.2f} ms | "
        f"mean={np.mean(arr):.2f} ms | p95={np.percentile(arr, 95):.2f} ms "
        f"(budget = 80.00 ms -> {80.0/np.median(arr):.1f}x realtime headroom!)"
    )
    print("=" * 64, flush=True)


def _ensure_bluez_msbc() -> None:
    """AirPods Pro 2 default to LC3-24kHz HFP on Linux which sends all-zero mic frames;
    force 16 kHz mSBC HFP automatically if a Bluetooth headset card is active."""
    try:
        out = subprocess.check_output(["pactl", "list", "short", "cards"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[1].startswith("bluez_card."):
                card = parts[1]
                subprocess.run(
                    ["pactl", "set-card-profile", card, "headset-head-unit-msbc"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                )
                print(f"[duplex] Switched {card} -> headset-head-unit-msbc (16 kHz wideband mic)", flush=True)
    except Exception:
        pass


def run_live_mic(
    rt: DesktopDuplexRuntime,
    encoder: NemotronStreamingEncoder,
    device: torch.device,
    *,
    system_prompt: str,
    kokoro_model: Path | None = None,
    kokoro_voices: Path | None = None,
) -> None:
    _ensure_bluez_msbc()

    # Optional Kokoro ONNX streaming TTS playback via native PipeWire `pw-play` (instant <1ms kill on barge-in!)
    tts = None
    tts_q: queue.Queue[str | None] = queue.Queue()
    stop_play = threading.Event()
    play_proc_lock = threading.Lock()
    play_proc: list[subprocess.Popen | None] = [None]
    text_buf: list[str] = []

    if kokoro_model and kokoro_voices and kokoro_model.exists() and kokoro_voices.exists():
        from kokoro_onnx import Kokoro
        tts = Kokoro(str(kokoro_model), str(kokoro_voices))
        tts.create("Ready.", voice="af_heart", speed=1.05, lang="en-us")
        print("[duplex] Kokoro ONNX streaming TTS enabled (voice=af_heart, native PipeWire pw-play)", flush=True)

    def _kill_active_play():
        with play_proc_lock:
            p = play_proc[0]
            if p is not None and p.poll() is None:
                try:
                    p.terminate()
                    p.kill()
                except Exception:
                    pass
            play_proc[0] = None

    def flush_audio():
        stop_play.set()
        text_buf.clear()
        while not tts_q.empty():
            try:
                tts_q.get_nowait()
            except queue.Empty:
                break
        _kill_active_play()
        print("\n[BARGE-IN] Stopped speaking — listening!", flush=True)

    def speak_chunk(text: str):
        if tts and text.strip():
            stop_play.clear()
            tts_q.put(text.strip())

    def playback_worker():
        while True:
            text = tts_q.get()
            if text is None:
                break
            if stop_play.is_set():
                continue
            try:
                samples, sr = tts.create(text, voice="af_heart", speed=1.05, lang="en-us")
            except Exception as e:
                print(f"[tts err] {e}", file=sys.stderr)
                continue
            if stop_play.is_set():
                continue
            pcm = np.clip(samples, -0.98, 0.98).astype(np.float32).tobytes()
            proc = subprocess.Popen(
                ["pacat", "--playback", "--format=float32le", f"--rate={int(sr)}", "--channels=1", "--latency-msec=40"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            with play_proc_lock:
                play_proc[0] = proc
            try:
                if proc.stdin:
                    proc.stdin.write(pcm)
                    proc.stdin.close()
                proc.wait()
            except Exception:
                pass
            finally:
                with play_proc_lock:
                    if play_proc[0] is proc:
                        play_proc[0] = None

    if tts:
        threading.Thread(target=playback_worker, daemon=True).start()

    def on_token(piece: str):
        if not on_token.turn_started:
            print("\nPlato: ", end="", flush=True)
            on_token.turn_started = True
        print(piece, end="", flush=True)
        if tts:
            text_buf.append(piece)
            joined = "".join(text_buf)
            words = joined.strip().split()
            if (any(joined.endswith(p) for p in (".", "!", "?", ",", ";", "\n")) and len(joined.strip()) >= 8) or len(words) >= 8:
                speak_chunk(joined)
                text_buf.clear()
    on_token.turn_started = False  # type: ignore[attr-defined]

    def flush_audio_and_reset():
        on_token.turn_started = False  # type: ignore[attr-defined]
        flush_audio()

    rt.on_talker_token = on_token
    rt.on_talker_flush = flush_audio_and_reset
    rt.prefill_system_prompt(system_prompt)

    # Native PipeWire/PulseAudio 16 kHz f32le mono capture (verified live on AirPods Pro 2 mSBC!)
    rec_proc = subprocess.Popen(
        ["parec", "--format=float32le", f"--rate={SAMPLE_RATE}", "--channels=1", "--latency-msec=40"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    assert rec_proc.stdout is not None
    audio_q: queue.Queue[np.ndarray] = queue.Queue()
    chunk_bytes = FRAME_SAMPLES * 4  # 1280 float32 samples = 80 ms

    def rec_reader():
        while True:
            buf = rec_proc.stdout.read(chunk_bytes)
            if not buf or len(buf) < chunk_bytes:
                break
            audio_q.put(np.frombuffer(buf, dtype=np.float32).copy())

    threading.Thread(target=rec_reader, daemon=True).start()

    hist = np.zeros(FRAME_SAMPLES * 60, dtype=np.float32)
    print("\n[LIVE FULL-DUPLEX READY] Talk into your AirPods (Ctrl+C to quit)...", flush=True)
    try:
        frame_count = 0
        while True:
            chunk = audio_q.get()
            while audio_q.qsize() > 2:
                chunk = audio_q.get_nowait()
            hist = np.roll(hist, -len(chunk))
            hist[-len(chunk):] = chunk
            frame_count += 1
            t_step = time.perf_counter()
            wav_t = torch.from_numpy(hist)[None].to(device)
            wlen = torch.tensor([len(hist)], dtype=torch.long, device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                enc_all, _ = encoder.encode_batch(wav_t, wlen)
            # Use frame -2 to match training's USER_FRAME_LAG = 1 (80 ms)
            ef = enc_all[0, -2 if enc_all.shape[1] >= 2 else -1].float()
            ev = rt.step_audio_frame(ef)
            step_ms = (time.perf_counter() - t_step) * 1000.0
            if frame_count % 25 == 0 and not rt.state.is_open:
                rms = float(np.sqrt(np.mean(chunk ** 2)))
                print(
                    f"  [listening f={frame_count:04d} | mic_rms={rms:.4f} | y={ev.yield_prob:.2f} | {step_ms:.1f}ms]",
                    flush=True,
                )
            if ev.turn_finished:
                if tts and text_buf:
                    speak_chunk("".join(text_buf))
                    text_buf.clear()
                on_token.turn_started = False  # type: ignore[attr-defined]
                print("", flush=True)
    except KeyboardInterrupt:
        print("\n[duplex] Shutting down cleanly...", flush=True)
    finally:
        rec_proc.terminate()
        _kill_active_play()
        if tts:
            tts_q.put(None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hip-exe", type=Path, default=DEFAULT_HIP_EXE)
    ap.add_argument("--q4iq", type=Path, default=DEFAULT_Q4IQ)
    ap.add_argument("--ple", type=Path, default=DEFAULT_PLE)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOK)
    ap.add_argument("--nemo", type=Path, default=DEFAULT_NEMO)
    ap.add_argument("--wav", type=Path, default=None, help="Offline replay/benchmark WAV file (uses channel 0)")
    ap.add_argument("--max-frames", type=int, default=350)
    ap.add_argument("--yield-threshold", type=float, default=0.15)
    ap.add_argument("--system", type=str, default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--kokoro-model", type=Path, default=Path("/mnt/e/models/plato-duplex/kokoro/kokoro-v1.0.onnx"))
    ap.add_argument("--kokoro-voices", type=Path, default=Path("/mnt/e/models/plato-duplex/kokoro/voices-v1.0.bin"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[duplex] PyTorch device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    tok = AutoTokenizer.from_pretrained(str(args.tokenizer), trust_remote_code=True)
    embed_w = load_embed_from_q4iq(args.q4iq)

    print(f"[duplex] Loading Nemotron 0.6B encoder from {args.nemo.name}...", flush=True)
    t_n = time.perf_counter()
    encoder = NemotronStreamingEncoder(str(args.nemo), att_context_size=(56, 0)).to(device)
    print(f"[duplex] Nemotron encoder ready in {time.perf_counter() - t_n:.2f}s", flush=True)

    bridge = HipDuplexBridgeClient(args.hip_exe, args.q4iq, args.ple)
    try:
        # Keep embed_weight on CPU (1 GB BF16, zero VRAM!) while AudioProjector + DuplexHeads run on ROCm GPU
        rt = DesktopDuplexRuntime(
            args.ckpt,
            tok,
            torch.empty((1, 2048), dtype=torch.float32),
            bridge,
            yield_threshold=args.yield_threshold,
            device=str(device),
        )
        rt.embed_weight = embed_w
        def _fast_cpu_embed(ids: list[int]) -> torch.Tensor:
            t = torch.tensor(ids, dtype=torch.long)
            return rt.embed_weight[t].to(device=rt.device, dtype=torch.float32).unsqueeze(0)
        rt._embed = _fast_cpu_embed  # type: ignore[method-assign]

        if args.wav:
            run_wav_benchmark(
                args.wav, rt, encoder, device, system_prompt=args.system, max_frames=args.max_frames
            )
        else:
            run_live_mic(
                rt, encoder, device,
                system_prompt=args.system,
                kokoro_model=args.kokoro_model,
                kokoro_voices=args.kokoro_voices,
            )
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
