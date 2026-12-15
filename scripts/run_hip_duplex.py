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
import os
import queue
import shutil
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

from plato_duplex.encoder import FRAME_SAMPLES, SAMPLE_RATE, NemotronLiveStreamer, NemotronStreamingEncoder
from plato_duplex.live_runtime import DesktopDuplexRuntime, LlamaBridgeClient
from plato_duplex.modules import IM_END_ID, IM_START_ID, PAD_TOKEN_ID

def _pick_path(env_key: str, *candidates: Path, marker: str | None = None) -> Path:
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        return Path(env_val).expanduser()
    for c in candidates:
        if marker is not None:
            if (c / marker).is_file():
                return c
        elif c.is_file():
            return c
    return candidates[0]


_HOME = Path.home()
_JAC_VOICE = _HOME / ".jac" / "voice"
_JAC_MODELS = _JAC_VOICE / "models"
_JAC_BIN = _JAC_VOICE / "bin"

DEFAULT_HIP_EXE = _pick_path(
    "PLATO_ENGINE_EXE",
    _JAC_BIN / "qwen4_fast_iq.exe",
    _JAC_BIN / "qwen4_fast_iq_hip.exe",
    _JAC_BIN / "qwen4_fast_iq_hip_714",
    _JAC_BIN / "qwen4_fast_iq",
    _HOME / "qwen4_fast_hip" / "qwen4_fast_iq_hip_714",
    _HOME / "qwen4_fast_hip" / "qwen4_fast_iq_hip",
)
DEFAULT_Q4IQ = _pick_path(
    "PLATO_Q4IQ",
    _JAC_MODELS / "runtime" / "plato_v3_duplex_iq3xxs.q4iq",
    _HOME / "models" / "plato_v3_duplex_iq3xxs.q4iq",
    Path("/mnt/e/models/qwen4-35b-a3b/qwen4_fast/plato_v3_duplex_iq3xxs.q4iq"),
)
DEFAULT_PLE = _pick_path(
    "PLATO_PLE_GGUF",
    _JAC_MODELS / "ple_iq4_nl.gguf",
    _JAC_MODELS / "UD-IQ4_XS-Heretic" / "Qwen4-35B-A3B-Plato-v3-Heretic-UD-IQ4_XS-00002-of-00002.gguf",
    _HOME / "models" / "ple_iq4_nl.gguf",
    Path("/mnt/e/models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"),
)
DEFAULT_DFLASH = _pick_path(
    "PLATO_DFLASH",
    _JAC_MODELS / "runtime" / "dflash2_plato_v4_q8.q4iq",
    _HOME / "models" / "dflash2_plato_v4_q8.q4iq",
)
DEFAULT_EXP_PROF = _pick_path(
    "PLATO_EXPERT_PROFILE",
    _JAC_MODELS / "runtime" / "expert_profile_q4ep.bin",
    _HOME / "models" / "expert_profile_q4ep.bin",
)
DEFAULT_CKPT = _pick_path(
    "PLATO_DUPLEX_CKPT",
    _JAC_MODELS,
    _HOME / "models" / "plato-v3-duplex",
    marker="audio_proj.pt",
)
DEFAULT_TOK = _pick_path(
    "PLATO_TOKENIZER",
    _JAC_MODELS / "runtime" / "tokenizer-compat",
    _HOME / "models" / "tokenizer-compat",
    marker="tokenizer.json",
)
DEFAULT_NEMO = _pick_path(
    "PLATO_NEMO_DIR",
    _JAC_MODELS / "runtime" / "nemotron_extracted",
    Path("/mnt/e/models/plato-duplex/nemotron_extracted"),
    marker="model_weights.ckpt",
)
DEFAULT_KOKORO_MODEL = _pick_path(
    "PLATO_KOKORO_MODEL",
    _JAC_MODELS / "runtime" / "kokoro" / "kokoro-v1.0.onnx",
    Path("/mnt/e/models/plato-duplex/kokoro/kokoro-v1.0.onnx"),
)
DEFAULT_KOKORO_VOICES = _pick_path(
    "PLATO_KOKORO_VOICES",
    _JAC_MODELS / "runtime" / "kokoro" / "voices-v1.0.bin",
    Path("/mnt/e/models/plato-duplex/kokoro/voices-v1.0.bin"),
)


def has_pipewire_cli() -> bool:
    return (
        sys.platform.startswith("linux")
        and shutil.which("pacat") is not None
        and shutil.which("parec") is not None
    )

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
        ctx_size: int = 24576,
        vram_reserve_mb: int = 3584,
        dflash_path: Path | None = None,
        expert_profile_path: Path | None = None,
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
        if dflash_path is not None and Path(dflash_path).is_file():
            cmd.extend(["--dflash", str(dflash_path)])
        if expert_profile_path is not None and Path(expert_profile_path).is_file():
            cmd.extend(["--expert-profile", str(expert_profile_path)])
        t0 = time.perf_counter()
        bridge_env = os.environ.copy()
        if os.name == "nt":
            exe_dir = str(Path(hip_exe).resolve().parent)
            bridge_env["PATH"] = f"{exe_dir};{bridge_env.get('PATH', '')}"
        else:
            for py_ver in ("python3.14", "python3.13", "python3.12", "python3.11"):
                sp = Path.home() / f"venvs/rocm714/lib/{py_ver}/site-packages"
                if (sp / "_rocm_sdk_core/lib").is_dir():
                    rocm_ld = ":".join([
                        str(sp / "_rocm_sdk_libraries_gfx110X_all/lib"),
                        str(sp / "_rocm_sdk_core/lib"),
                        str(sp / "_rocm_sdk_devel/lib"),
                    ])
                    bridge_env["LD_LIBRARY_PATH"] = f"{rocm_ld}:{bridge_env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
                    bridge_env.setdefault("ROCR_VISIBLE_DEVICES", "0")
                    break
        popen_kwargs: dict = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=bridge_env, **popen_kwargs
        )
        assert self.proc.stderr is not None
        pre_lines: list[str] = []
        ready = ""
        while True:
            raw_line = self.proc.stderr.readline()
            if not raw_line:
                break
            line_s = raw_line.decode("utf-8", errors="replace").strip()
            if line_s.startswith("READY "):
                ready = line_s
                break
            if line_s:
                pre_lines.append(line_s)
        if not ready.startswith("READY "):
            tail = "\n".join(pre_lines[-30:])
            raise RuntimeError(f"{Path(hip_exe).name} --duplex-bridge failed to start:\n{tail}")
        parts = ready.split()
        self.hidden_size = int(parts[1])
        self.vocab_size = int(parts[2])
        print(
            f"[duplex] Engine bridge READY (H={self.hidden_size}, V={self.vocab_size}) "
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


def _ensure_bluez_msbc() -> tuple[str | None, str | None]:
    """AirPods Pro 2 default to LC3-24kHz HFP on Linux which sends all-zero mic frames;
    force 16 kHz mSBC HFP automatically and return (bluez_source, bluez_sink) if active."""
    if not sys.platform.startswith("linux") or shutil.which("pactl") is None:
        return None, None
    bt_src = None
    bt_sink = None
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
        time.sleep(0.3)
        srcs = subprocess.check_output(["pactl", "list", "short", "sources"], text=True, stderr=subprocess.DEVNULL)
        for line in srcs.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[1].startswith("bluez_input."):
                bt_src = parts[1]
                break
        sinks = subprocess.check_output(["pactl", "list", "short", "sinks"], text=True, stderr=subprocess.DEVNULL)
        for line in sinks.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[1].startswith("bluez_output."):
                bt_sink = parts[1]
                break
    except Exception:
        pass
    return bt_src, bt_sink


def run_live_mic(
    rt: DesktopDuplexRuntime,
    encoder: NemotronStreamingEncoder,
    device: torch.device,
    *,
    system_prompt: str,
    kokoro_model: Path | None = None,
    kokoro_voices: Path | None = None,
    mic_gain: float = 4.0,
) -> None:
    bt_src, bt_sink = _ensure_bluez_msbc()
    if bt_src or bt_sink:
        print(f"[duplex] Audio route: mic={bt_src or '@DEFAULT_SOURCE@'} | speaker={bt_sink or '@DEFAULT_SINK@'} | gain={mic_gain:.1f}x", flush=True)

    # Optional Kokoro ONNX streaming TTS playback via native PipeWire `pacat` (instant <1ms kill on barge-in!)
    tts = None
    tts_g2p = None
    tts_q: queue.Queue[tuple[str, bool] | None] = queue.Queue()
    stop_play = threading.Event()
    tts_turn_active = threading.Event()
    play_proc_lock = threading.Lock()
    play_proc: list[subprocess.Popen | None] = [None]
    text_buf: list[str] = []

    if kokoro_model and kokoro_voices and kokoro_model.exists() and kokoro_voices.exists():
        from kokoro_onnx import Kokoro
        tts = Kokoro(str(kokoro_model), str(kokoro_voices))
        try:
            from misaki import en as _misaki_en, espeak as _misaki_espeak
            tts_g2p = _misaki_en.G2P(
                trf=False,
                british=False,
                fallback=_misaki_espeak.EspeakFallback(british=False),
            )
            tts_g2p.lexicon.golds.update({
                "Qwen": "kwˈɛn",
                "qwen": "kwˈɛn",
                "ROCm": "ɹˈɑk ˈɛm",
                "rocm": "ɹˈɑk ˈɛm",
            })
            print("[duplex] Kokoro ONNX streaming TTS enabled (voice=af_heart, misaki G2P, native PipeWire pacat)", flush=True)
        except Exception:
            print("[duplex] Kokoro ONNX streaming TTS enabled (voice=af_heart, espeak-ng, native PipeWire pacat)", flush=True)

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
        tts_turn_active.clear()
        text_buf.clear()
        while not tts_q.empty():
            try:
                tts_q.get_nowait()
            except queue.Empty:
                break
        _kill_active_play()
        print("\n[BARGE-IN] Stopped speaking — listening!", flush=True)

    def speak_chunk(text: str, *, is_turn_audio: bool = True):
        if tts and text.strip():
            stop_play.clear()
            if is_turn_audio:
                tts_turn_active.set()
            tts_q.put((text.strip(), is_turn_audio))

    def is_talker_playing() -> bool:
        return tts_turn_active.is_set()

    def playback_worker():
        while True:
            item = tts_q.get()
            if item is None:
                break
            text, is_turn_audio = item
            if stop_play.is_set():
                if tts_q.empty():
                    tts_turn_active.clear()
                continue
            try:
                if tts_g2p is not None:
                    ph, _ = tts_g2p(text)
                    ph = (ph or "").strip()
                    if ph:
                        samples, sr = tts.create(ph, voice="af_heart", speed=1.05, is_phonemes=True)
                    else:
                        samples, sr = tts.create(text, voice="af_heart", speed=1.05, lang="en-us")
                else:
                    samples, sr = tts.create(text, voice="af_heart", speed=1.05, lang="en-us")
            except Exception as e:
                print(f"[tts err] {e}", file=sys.stderr)
                if tts_q.empty():
                    tts_turn_active.clear()
                continue
            if stop_play.is_set():
                if tts_q.empty():
                    tts_turn_active.clear()
                continue
            if has_pipewire_cli():
                pcm = np.clip(samples, -0.98, 0.98).astype(np.float32).tobytes()
                cmd = ["pacat", "--playback", "--format=float32le", f"--rate={int(sr)}", "--channels=1", "--latency-msec=40"]
                if bt_sink:
                    cmd.extend(["-d", bt_sink])
                proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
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
                    if tts_q.empty():
                        tts_turn_active.clear()
            else:
                import sounddevice as sd
                arr = np.clip(samples, -0.98, 0.98).astype(np.float32).reshape(-1, 1)
                step_n = max(256, int(sr * 0.04))
                try:
                    with sd.OutputStream(samplerate=int(sr), channels=1, dtype="float32") as out_s:
                        for off in range(0, len(arr), step_n):
                            if stop_play.is_set():
                                out_s.abort()
                                break
                            out_s.write(arr[off : off + step_n])
                except Exception as e:
                    print(f"[tts audio err] {e}", file=sys.stderr)
                finally:
                    if tts_q.empty():
                        tts_turn_active.clear()

    if tts:
        threading.Thread(target=playback_worker, daemon=True).start()

    # Lightweight background CPU transcriber (`faster-whisper tiny.en`, zero VRAM!) so we print
    # exact `[You]: ...` transcripts right after each spoken phrase without stalling the 80 ms loop.
    user_asr_q: queue.Queue[np.ndarray | None] = queue.Queue()
    latest_cli_tx = ["", 0.0]
    cli_tx_lock = threading.Lock()
    try:
        from faster_whisper import WhisperModel
        _wmodel = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=6)
        def _asr_worker():
            while True:
                wav = user_asr_q.get()
                if wav is None:
                    break
                try:
                    segs, _ = _wmodel.transcribe(
                        wav,
                        language="en",
                        beam_size=1,
                        vad_filter=True,
                        condition_on_previous_text=False,
                        no_speech_threshold=0.6,
                    )
                    txt = " ".join(s.text.strip() for s in segs).strip()
                    if txt.lower().strip(" .!?") in ("thanks for watching", "thank you for watching", "you"):
                        txt = ""
                    if txt:
                        with cli_tx_lock:
                            latest_cli_tx[0] = txt
                            latest_cli_tx[1] = time.monotonic()
                        print(f"\nYou: {txt}", flush=True)
                except Exception:
                    pass
        threading.Thread(target=_asr_worker, daemon=True).start()
        has_user_asr = True
    except Exception:
        has_user_asr = False

    last_open_ts = [0.0]

    def on_token(piece: str):
        if not on_token.turn_started:
            print("\nPlato: ", end="", flush=True)
            on_token.turn_started = True
            last_open_ts[0] = time.monotonic()
        print(piece, end="", flush=True)
        if tts:
            text_buf.append(piece)
            joined = "".join(text_buf)
            words = joined.strip().split()
            if (any(joined.endswith(p) for p in (".", "!", "?", ",", ";", "\n")) and len(joined.strip()) >= 4) or len(words) >= 8:
                speak_chunk(joined)
                text_buf.clear()
    on_token.turn_started = False  # type: ignore[attr-defined]

    def flush_audio_and_reset():
        on_token.turn_started = False  # type: ignore[attr-defined]
        flush_audio()

    rt.on_talker_token = on_token
    rt.on_talker_flush = flush_audio_and_reset
    rt.is_talker_playing = is_talker_playing
    rt.prefill_system_prompt(system_prompt)

    audio_q: queue.Queue[np.ndarray] = queue.Queue()
    rec_proc: subprocess.Popen | None = None
    sd_in_stream = None
    if has_pipewire_cli():
        rec_cmd = ["parec", "--format=float32le", f"--rate={SAMPLE_RATE}", "--channels=1", "--latency-msec=40"]
        if bt_src:
            rec_cmd.extend(["-d", bt_src])
        rec_proc = subprocess.Popen(rec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert rec_proc.stdout is not None
        chunk_bytes = FRAME_SAMPLES * 4  # 1280 float32 samples = 80 ms

        def rec_reader():
            assert rec_proc is not None and rec_proc.stdout is not None
            while True:
                buf = rec_proc.stdout.read(chunk_bytes)
                if not buf or len(buf) < chunk_bytes:
                    break
                audio_q.put(np.frombuffer(buf, dtype=np.float32).copy())

        threading.Thread(target=rec_reader, daemon=True).start()
        print("[duplex] Waiting for audio mic link...", flush=True)
        for _ in range(15):
            c = audio_q.get()
            if float(np.max(np.abs(c))) > 1e-5:
                break
    else:
        import sounddevice as sd

        def _sd_cb(indata, _frames, _time_info, _status):
            audio_q.put(indata[:, 0].astype(np.float32, copy=True))

        sd_in_stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=FRAME_SAMPLES,
            callback=_sd_cb,
        )
        sd_in_stream.start()
        print("[duplex] Windows/PortAudio sounddevice mic stream active (16 kHz, 80 ms frames)", flush=True)

    # Now that Bluetooth SCO is live, speak audible greeting into AirPods!
    if tts:
        speak_chunk("Plato voice is ready.", is_turn_audio=False)

    # True cache-aware Nemotron 0.6B streamer (0.998 parity with batch, zero drift, ~23 ms/frame!)
    streamer = NemotronLiveStreamer(encoder, device)

    print("\n[LIVE FULL-DUPLEX READY] Talk into your AirPods (Ctrl+C to quit)...", flush=True)
    try:
        frame_count = 0
        was_talking = False
        speech_chunks: list[np.ndarray] = []
        silence_run = 0
        user_has_spoken = False
        quiet_after_speech = 0
        utt_start_ts = 0.0
        last_wake_ts = 0.0
        wake_counter = 0
        while True:
            if (
                not rt.state.is_open
                and not rt.state.is_speaking
                and quiet_after_speech >= 7
            ):
                with cli_tx_lock:
                    lt_txt, lt_ts = str(latest_cli_tx[0]), float(latest_cli_tx[1])
                replied = utt_start_ts > 0.0 and last_open_ts[0] >= (utt_start_ts - 0.15)
                if not replied and lt_txt.strip() and lt_ts > last_wake_ts and (time.monotonic() - lt_ts) <= 12.0:
                    last_wake_ts = lt_ts
                    user_has_spoken = False
                    quiet_after_speech = 0
                    wake_counter += 1
                    rt.inject_user_text(wake_counter, lt_txt)
                    ev0 = rt.open_assistant_reply()
                    if ev0.turn_finished:
                        if tts and text_buf:
                            speak_chunk("".join(text_buf))
                            text_buf.clear()
                        on_token.turn_started = False  # type: ignore[attr-defined]
                        print("", flush=True)

            chunk = audio_q.get()
            while audio_q.qsize() > 6:
                chunk = audio_q.get_nowait()
            raw_rms = float(np.sqrt(np.mean(chunk ** 2)))
            scaled = np.clip(chunk * mic_gain, -0.98, 0.98)
            eff_rms = float(np.sqrt(np.mean(scaled ** 2)))
            is_talking = eff_rms >= 0.010
            if is_talking:
                user_has_spoken = True
                quiet_after_speech = 0
                if not was_talking and not rt.state.is_speaking:
                    if not speech_chunks:
                        utt_start_ts = time.monotonic()
                    print(f"\n[mic hearing speech rms={eff_rms:.3f}...]", flush=True)
                speech_chunks.append(scaled)
                silence_run = 0
            elif speech_chunks:
                if user_has_spoken:
                    quiet_after_speech += 1
                speech_chunks.append(scaled)
                silence_run += 1
                # After ~0.48s pause (6 frames), send captured utterance to background CPU Whisper
                if silence_run >= 6 or len(speech_chunks) >= 120:
                    if has_user_asr and len(speech_chunks) >= 4:
                        user_asr_q.put(np.concatenate(speech_chunks))
                    speech_chunks.clear()
                    silence_run = 0
            else:
                if user_has_spoken:
                    quiet_after_speech += 1
            was_talking = is_talking

            allow_open = (not is_talking) and (not user_has_spoken or quiet_after_speech >= 3)
            force_open = (not is_talking) and user_has_spoken and (quiet_after_speech >= 6)

            frame_count += 1
            t_step = time.perf_counter()
            ef = streamer.push_80ms(torch.from_numpy(scaled))
            ev = rt.step_audio_frame(ef, allow_turn_open=allow_open, force_open_if_suppressed=force_open)
            if rt.state.is_speaking:
                user_has_spoken = False
                quiet_after_speech = 0
            step_ms = (time.perf_counter() - t_step) * 1000.0
            if frame_count % 40 == 0 and not rt.state.is_speaking:
                print(
                    f"  [listening f={frame_count:04d} | raw_rms={raw_rms:.4f} -> {eff_rms:.4f} | y={ev.yield_prob:.2f} | {step_ms:.1f}ms]",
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
        if rec_proc is not None:
            rec_proc.terminate()
        if sd_in_stream is not None:
            try:
                sd_in_stream.stop()
                sd_in_stream.close()
            except Exception:
                pass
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
    ap.add_argument("--yield-threshold", type=float, default=0.25)
    ap.add_argument("--mic-gain", type=float, default=2.5)
    ap.add_argument("--system", type=str, default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--kokoro-model", type=Path, default=DEFAULT_KOKORO_MODEL)
    ap.add_argument("--kokoro-voices", type=Path, default=DEFAULT_KOKORO_VOICES)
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
                mic_gain=args.mic_gain,
            )
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
