#!/usr/bin/env python3
"""JAC <-> Plato-v3-Duplex Bidirectional JSON-Lines Full-Duplex Voice Bridge.

Spawned and lifecycle-managed directly by `jac-core`:
  - stdin:  newline-delimited JSON commands from JAC (`start`, `user_text`,
            `tool_response`, `mute`, `barge_in`, `reset`, `stop`)
  - stdout: newline-delimited JSON events to JAC (`status`, `user_speech_start`,
            `user_transcript`, `assistant_start`, `assistant_delta`,
            `assistant_done`, `barge_in`, `tool_call`, `error`)
  - stderr: all library logs (NeMo, PyTorch, ROCm, diagnostics) — never pollutes stdout!
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

# Redirect stdout -> stderr BEFORE importing NeMo / PyTorch / ONNX so stray
# library banners can NEVER corrupt our JSON-lines protocol on the real stdout fd.
_REAL_STDOUT_FD = os.dup(1)
os.dup2(2, 1)
_JSON_OUT = os.fdopen(_REAL_STDOUT_FD, "w", buffering=1, encoding="utf-8")
_JSON_LOCK = threading.Lock()


def emit(obj: dict[str, Any]) -> None:
    line = json.dumps(obj, ensure_ascii=False)
    with _JSON_LOCK:
        try:
            _JSON_OUT.write(line + "\n")
            _JSON_OUT.flush()
        except Exception:
            pass


import numpy as np
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plato_duplex.encoder import FRAME_SAMPLES, SAMPLE_RATE, NemotronLiveStreamer, NemotronStreamingEncoder
from plato_duplex.live_runtime import DesktopDuplexRuntime
from plato_duplex.modules import IM_START_ID
from scripts.run_hip_duplex import (
    DEFAULT_CKPT,
    DEFAULT_HIP_EXE,
    DEFAULT_NEMO,
    DEFAULT_PLE,
    DEFAULT_Q4IQ,
    DEFAULT_TOK,
    HipDuplexBridgeClient,
    _ensure_bluez_msbc,
    load_embed_from_q4iq,
)

DEFAULT_KOKORO_MODEL = Path("/mnt/e/models/plato-duplex/kokoro/kokoro-v1.0.onnx")
DEFAULT_KOKORO_VOICES = Path("/mnt/e/models/plato-duplex/kokoro/voices-v1.0.bin")


def _coerce_param(raw_val: str) -> Any:
    s = raw_val.strip()
    if not s:
        return ""
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.lower() == "null":
        return None
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except Exception:
            return s
    try:
        if "." in s:
            return float(s)
        return int(s)
    except Exception:
        return s


def parse_duplex_tool_call(raw: str) -> tuple[str, dict[str, Any]] | None:
    """Parse both Qwen4 XML `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`
    and JSON `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` payloads."""
    text = raw.strip()
    m_inner = re.search(r"<tool_call>([\s\S]*?)(?:</tool_call>|$)", text)
    body = m_inner.group(1).strip() if m_inner else text
    if not body:
        return None

    # 1. Qwen4 native XML format
    m_fn = re.search(r"<function=([^>\s]+)>([\s\S]*?)(?:</function>|$)", body)
    if m_fn:
        fn_name = m_fn.group(1).strip()
        fn_body = m_fn.group(2)
        args: dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)>\r?\n?([\s\S]*?)\r?\n?</parameter>", fn_body):
            args[pm.group(1).strip()] = _coerce_param(pm.group(2))
        return fn_name, args

    # 2. JSON format (used by EmiliaDuplex delegation / tool_use shards)
    try:
        obj = json.loads(body)
        if isinstance(obj, dict) and obj.get("name"):
            raw_args = obj.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except Exception:
                    raw_args = {"raw": raw_args}
            if not isinstance(raw_args, dict):
                raw_args = {}
            return str(obj["name"]).strip(), raw_args
    except Exception:
        pass
    return None


def main() -> int:
    emit({"type": "status", "state": "loading", "detail": "Waiting for JAC start packet..."})

    cmd_q: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def _stdin_reader() -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                cmd_q.put(json.loads(line))
            except Exception as e:
                emit({"type": "error", "message": f"Bad JSON command: {e}"})
        cmd_q.put(None)

    threading.Thread(target=_stdin_reader, daemon=True).start()

    # Wait for initial `start` command from JAC
    start_cmd: dict[str, Any] | None = None
    while True:
        item = cmd_q.get()
        if item is None or item.get("type") == "stop":
            return 0
        if item.get("type") == "start":
            start_cmd = item
            break

    system_prompt = str(start_cmd.get("system") or "You are Plato, Cliff's local voice assistant inside JAC.")
    yield_threshold = float(start_cmd.get("yield_threshold", 0.25))
    mic_gain = float(start_cmd.get("mic_gain", 2.5))
    greet = bool(start_cmd.get("greet", True))

    try:
        emit({"type": "status", "state": "loading", "detail": "Loading Nemotron 0.6B + Plato-v3-Duplex on RX 7900 XTX..."})
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(str(DEFAULT_TOK), trust_remote_code=True)
        embed_w = load_embed_from_q4iq(DEFAULT_Q4IQ)
        encoder = NemotronStreamingEncoder(str(DEFAULT_NEMO), att_context_size=(56, 0)).to(device)
        bridge = HipDuplexBridgeClient(DEFAULT_HIP_EXE, DEFAULT_Q4IQ, DEFAULT_PLE)
    except Exception as e:
        emit({"type": "error", "message": f"Voice model load failed: {e}"})
        return 1

    rec_proc: subprocess.Popen | None = None
    play_proc_lock = threading.Lock()
    play_proc: list[subprocess.Popen | None] = [None]
    tts_q: queue.Queue[tuple[str, bool] | None] = queue.Queue()
    stop_play = threading.Event()
    tts_turn_active = threading.Event()
    muted_flag = threading.Event()

    def _kill_active_play() -> None:
        with play_proc_lock:
            p = play_proc[0]
            if p is not None and p.poll() is None:
                try:
                    p.terminate()
                    p.kill()
                except Exception:
                    pass
            play_proc[0] = None

    try:
        rt = DesktopDuplexRuntime(
            DEFAULT_CKPT,
            tok,
            torch.empty((1, 2048), dtype=torch.float32),
            bridge,
            yield_threshold=yield_threshold,
            device=str(device),
        )
        rt.embed_weight = embed_w
        rt._embed = lambda ids: rt.embed_weight[torch.tensor(ids, dtype=torch.long)].to(
            device=rt.device, dtype=torch.float32
        ).unsqueeze(0)  # type: ignore[method-assign]

        bt_src, bt_sink = _ensure_bluez_msbc()
        emit({
            "type": "status",
            "state": "loading",
            "detail": f"Audio routed ({bt_src or 'default mic'}) — waking AirPods...",
        })

        # Kokoro ONNX streaming TTS -> PipeWire `pacat`
        tts = None
        text_buf: list[str] = []
        turn_full_text: list[str] = []
        turn_started = [False]

        if DEFAULT_KOKORO_MODEL.exists() and DEFAULT_KOKORO_VOICES.exists():
            from kokoro_onnx import Kokoro
            tts = Kokoro(str(DEFAULT_KOKORO_MODEL), str(DEFAULT_KOKORO_VOICES))

        def flush_audio(notify_barge_in: bool = True, yield_prob: float = 0.0) -> None:
            stop_play.set()
            tts_turn_active.clear()
            text_buf.clear()
            while not tts_q.empty():
                try:
                    tts_q.get_nowait()
                except queue.Empty:
                    break
            _kill_active_play()
            if turn_started[0]:
                turn_started[0] = False
                full = "".join(turn_full_text)
                turn_full_text.clear()
                if notify_barge_in:
                    emit({"type": "barge_in", "yield_prob": round(yield_prob, 3), "partial_text": full})
                else:
                    emit({"type": "assistant_done", "text": full})
            elif notify_barge_in:
                emit({"type": "barge_in", "yield_prob": round(yield_prob, 3), "partial_text": ""})

        def speak_chunk(text: str, *, is_turn_audio: bool = True) -> None:
            if tts and text.strip():
                stop_play.clear()
                if is_turn_audio:
                    tts_turn_active.set()
                tts_q.put((text.strip(), is_turn_audio))

        def is_talker_playing() -> bool:
            return tts_turn_active.is_set()

        def playback_worker() -> None:
            while True:
                item = tts_q.get()
                if item is None:
                    break
                text, _is_turn = item
                if stop_play.is_set():
                    if tts_q.empty():
                        tts_turn_active.clear()
                    continue
                try:
                    samples, sr = tts.create(text, voice="af_heart", speed=1.05, lang="en-us")
                except Exception as e:
                    print(f"[tts err] {e}", file=sys.stderr, flush=True)
                    if tts_q.empty():
                        tts_turn_active.clear()
                    continue
                if stop_play.is_set():
                    if tts_q.empty():
                        tts_turn_active.clear()
                    continue
                pcm = np.clip(samples, -0.98, 0.98).astype(np.float32).tobytes()
                cmd = ["pacat", "--playback", "--format=float32le", f"--rate={int(sr)}", "--channels=1", "--latency-msec=40"]
                if bt_sink:
                    cmd.extend(["-d", bt_sink])
                proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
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

        if tts:
            threading.Thread(target=playback_worker, daemon=True).start()

        # Background CPU Whisper tiny.en transcriber -> emits real `user_transcript` bubbles to JAC!
        user_asr_q: queue.Queue[np.ndarray | None] = queue.Queue()
        has_user_asr = False
        try:
            from faster_whisper import WhisperModel
            _wmodel = WhisperModel("tiny.en", device="cpu", compute_type="int8", cpu_threads=4)

            def _asr_worker() -> None:
                while True:
                    wav = user_asr_q.get()
                    if wav is None:
                        break
                    try:
                        segs, _ = _wmodel.transcribe(wav, language="en", beam_size=1, vad_filter=False)
                        txt = " ".join(s.text.strip() for s in segs).strip()
                        if txt:
                            emit({"type": "user_transcript", "text": txt})
                    except Exception:
                        pass

            threading.Thread(target=_asr_worker, daemon=True).start()
            has_user_asr = True
        except Exception as e:
            print(f"[asr warn] faster-whisper unavailable: {e}", file=sys.stderr, flush=True)

        def on_token(piece: str) -> None:
            if not turn_started[0]:
                turn_started[0] = True
                turn_full_text.clear()
                emit({"type": "assistant_start"})
            turn_full_text.append(piece)
            emit({"type": "assistant_delta", "delta": piece})
            if tts:
                text_buf.append(piece)
                joined = "".join(text_buf)
                words = joined.strip().split()
                if (any(joined.endswith(p) for p in (".", "!", "?", ",", ";", "\n")) and len(joined.strip()) >= 4) or len(words) >= 8:
                    speak_chunk(joined, is_turn_audio=True)
                    text_buf.clear()

        rt.on_talker_token = on_token
        rt.on_talker_flush = lambda: flush_audio(notify_barge_in=True)
        rt.is_talker_playing = is_talker_playing
        rt.prefill_system_prompt(system_prompt)

        rec_cmd = ["parec", "--format=float32le", f"--rate={SAMPLE_RATE}", "--channels=1", "--latency-msec=40"]
        if bt_src:
            rec_cmd.extend(["-d", bt_src])
        rec_proc = subprocess.Popen(rec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert rec_proc.stdout is not None

        audio_q: queue.Queue[np.ndarray] = queue.Queue()
        chunk_bytes = FRAME_SAMPLES * 4

        def rec_reader() -> None:
            assert rec_proc is not None and rec_proc.stdout is not None
            while True:
                buf = rec_proc.stdout.read(chunk_bytes)
                if not buf or len(buf) < chunk_bytes:
                    break
                audio_q.put(np.frombuffer(buf, dtype=np.float32).copy())

        threading.Thread(target=rec_reader, daemon=True).start()

        # Wait up to 1.2s for Bluetooth SCO link wakeup
        for _ in range(15):
            c = audio_q.get()
            if float(np.max(np.abs(c))) > 1e-5:
                break

        if greet and tts:
            speak_chunk("Plato voice is ready.", is_turn_audio=False)

        streamer = NemotronLiveStreamer(encoder, device)
        emit({"type": "status", "state": "listening", "rms": 0.0, "step_ms": 0.0})

        frame_count = 0
        was_talking = False
        speech_chunks: list[np.ndarray] = []
        silence_run = 0
        last_status_state = "listening"
        running = True

        while running:
            # Drain all pending control commands from JAC (non-blocking)
            while True:
                try:
                    cmsg = cmd_q.get_nowait()
                except queue.Empty:
                    break
                if cmsg is None or cmsg.get("type") == "stop":
                    running = False
                    break
                ctype = cmsg.get("type")
                if ctype == "mute":
                    if cmsg.get("muted"):
                        muted_flag.set()
                    else:
                        muted_flag.clear()
                    emit({"type": "status", "state": "muted" if muted_flag.is_set() else "listening", "rms": 0.0})
                elif ctype == "barge_in":
                    flush_audio(notify_barge_in=True, yield_prob=1.0)
                    rt.state.is_open = False
                    rt.state.is_speaking = False
                    rt.state.yield_consumed = True
                elif ctype == "reset":
                    flush_audio(notify_barge_in=False)
                    new_sys = str(cmsg.get("system") or system_prompt)
                    system_prompt = new_sys
                    rt.prefill_system_prompt(system_prompt)
                    streamer = NemotronLiveStreamer(encoder, device)
                    speech_chunks.clear()
                    silence_run = 0
                    emit({"type": "status", "state": "listening", "rms": 0.0})
                elif ctype == "user_text":
                    utext = str(cmsg.get("text") or "").strip()
                    if utext:
                        flush_audio(notify_barge_in=False)
                        rt.inject_tool_response(utext)
                elif ctype == "tool_response":
                    tcontent = str(cmsg.get("content") or "")
                    # Cap huge tool outputs so we never blow through the 8k duplex KV cache
                    if len(tcontent) > 3500:
                        tcontent = tcontent[:3200] + "\n...[truncated]..."
                    wrapped = f"<tool_response>\n{tcontent}\n</tool_response>"
                    rt.inject_tool_response(wrapped)

            if not running:
                break

            try:
                chunk = audio_q.get(timeout=0.15)
            except queue.Empty:
                continue
            while audio_q.qsize() > 6:
                chunk = audio_q.get_nowait()

            if muted_flag.is_set():
                scaled = np.zeros_like(chunk)
                raw_rms = 0.0
            else:
                raw_rms = float(np.sqrt(np.mean(chunk ** 2)))
                if raw_rms < 0.0008:
                    scaled = np.zeros_like(chunk)
                else:
                    scaled = np.tanh(chunk * mic_gain)

            eff_rms = float(np.sqrt(np.mean(scaled ** 2)))
            is_talking = (not muted_flag.is_set()) and (eff_rms >= 0.012)

            if is_talking:
                if not was_talking and not rt.state.is_speaking:
                    emit({"type": "user_speech_start", "rms": round(eff_rms, 4)})
                speech_chunks.append(scaled)
                silence_run = 0
            elif speech_chunks:
                speech_chunks.append(scaled)
                silence_run += 1
                if silence_run >= 6 or len(speech_chunks) >= 120:
                    if has_user_asr and len(speech_chunks) >= 4:
                        user_asr_q.put(np.concatenate(speech_chunks))
                    speech_chunks.clear()
                    silence_run = 0
            was_talking = is_talking

            frame_count += 1
            t_step = time.perf_counter()
            ef = streamer.push_80ms(torch.from_numpy(scaled))
            ev = rt.step_audio_frame(ef)
            step_ms = (time.perf_counter() - t_step) * 1000.0

            if ev.gear2_tool_call:
                parsed = parse_duplex_tool_call(ev.gear2_tool_call)
                if parsed is not None:
                    fn_name, fn_args = parsed
                    call_id = f"vcall_{uuid.uuid4().hex[:12]}"
                    emit({
                        "type": "tool_call",
                        "id": call_id,
                        "name": fn_name,
                        "arguments": fn_args,
                        "raw": ev.gear2_tool_call,
                    })
                else:
                    print(f"[duplex] Unparsed Gear-2 tool_call: {ev.gear2_tool_call!r}", file=sys.stderr, flush=True)

            if ev.turn_finished:
                if tts and text_buf:
                    speak_chunk("".join(text_buf), is_turn_audio=True)
                    text_buf.clear()
                if turn_started[0]:
                    turn_started[0] = False
                    full = "".join(turn_full_text)
                    turn_full_text.clear()
                    emit({"type": "assistant_done", "text": full})

            cur_state = (
                "muted"
                if muted_flag.is_set()
                else ("speaking" if (rt.state.is_speaking or is_talker_playing()) else "listening")
            )
            if cur_state != last_status_state or frame_count % 5 == 0:
                last_status_state = cur_state
                emit({
                    "type": "status",
                    "state": cur_state,
                    "rms": round(eff_rms, 4),
                    "step_ms": round(step_ms, 1),
                })

        return 0
    finally:
        if rec_proc is not None:
            try:
                rec_proc.terminate()
            except Exception:
                pass
        _kill_active_play()
        tts_q.put(None)
        bridge.close()
        emit({"type": "status", "state": "stopped"})


if __name__ == "__main__":
    raise SystemExit(main())
