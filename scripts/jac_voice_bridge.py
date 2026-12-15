#!/usr/bin/env python3
"""JAC <-> Plato-v3-Duplex Unified Full-Duplex Voice + Local Gear-2 Tool Agent.

Runs a SINGLE resident `Qwen4-35B-A3B-Plato-v3-Duplex` model on AMD RX 7900 XTX:
  - Gear-1 (80 ms Full-Duplex Voice): Frozen Nemotron 0.6B cache-aware streamer +
    `UserChannelFusion` + `CausalAudioYieldHead` (instant barge-in) using the exact
    2-block `EmiliaDuplex` `delegate` protocol (`100%` trained delegation trigger).
  - Gear-2 (Unthrottled Local Tool Agent via `op == 3`): Bit-exact (`max_diff = 0.0`)
    host snapshot of live voice KV/GDN/PLE state -> unthrottled Qwen4 tool-calling
    generation with JAC's real tools (`jac__run_shell`, `jac__list_dir`, `jac__read_file`,
    `jac__ui_open_panel`, Microchip/PCB/Sim/MCP tools) -> bit-exact voice state restore ->
    `<|im_start|>tool\nresult done\n...<|im_end|>` -> Plato speaks the real live result!

Protocol:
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Redirect stdout -> stderr BEFORE importing NeMo / PyTorch / ONNX so stray
# library banners can NEVER corrupt our JSON-lines protocol on the real stdout fd.
try:
    _REAL_STDOUT_FD = os.dup(1)
    os.dup2(2, 1)
    _JSON_OUT = os.fdopen(_REAL_STDOUT_FD, "w", buffering=1, encoding="utf-8")
except OSError:
    # Fallback on Windows GUI subsystem when fd 2 has no console handle
    _JSON_OUT = sys.stdout
    sys.stdout = sys.stderr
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
from plato_duplex.modules import IM_END_ID
from scripts.run_hip_duplex import (
    DEFAULT_CKPT,
    DEFAULT_DFLASH,
    DEFAULT_EXP_PROF,
    DEFAULT_HIP_EXE,
    DEFAULT_KOKORO_MODEL,
    DEFAULT_KOKORO_VOICES,
    DEFAULT_NEMO,
    DEFAULT_PLE,
    DEFAULT_Q4IQ,
    DEFAULT_TOK,
    HipDuplexBridgeClient,
    _ensure_bluez_msbc,
    has_pipewire_cli,
    load_embed_from_q4iq,
)

_OS_LABEL = (
    "Windows"
    if os.name == "nt"
    else ("macOS" if sys.platform == "darwin" else "Pop!_OS Linux")
)

# Clean QA system prompt (empirically verified: keeps full Qwen4-35B-A3B-Plato intelligence
# without EmiliaDuplex delegation's 1-word guess bias, while handing live/local requests to Gear-2!)
QA_VOICE_SYSTEM_PROMPT = (
    "You are a helpful voice assistant. You talk with the user by voice and answer their questions directly. "
    "If the user asks for live information (like weather or web search) or local computer actions "
    "(files, folders, shell, opening panels, hardware, PCBs), say 'Let me check that.' so your local tool runner can fetch it."
)

# Model-driven Gear-2 router prompt (zero regexes!): runs on resident Qwen4-35B-A3B via op=3
# in ~60 ms once per completed turn to decide DONE vs TOOL vs THINK with full context awareness.
PRE_ROUTER_SYSTEM_PROMPT = (
    f"You are the gear-shift router for JAC, a local {_OS_LABEL} desktop & electrical engineering assistant "
    "with tools for shell, files, code execution, web/weather search, browser, PCB/schematic/CAD panels, "
    "Microchip datasheets, and an MCU simulator.\n"
    "Look at the User's latest spoken request below (note: speech recognition may have minor phonetic typos like 'PyCon' for 'Python', or 'Watch'/'Once' for 'What's', e.g. 'Watch the capital of France' means 'What's the capital of France').\n"
    "Reply with ONLY ONE word:\n"
    "- CHAT: general knowledge, conversation, greetings, or conceptual explanations that require NO local tools, NO live web/weather/file lookup, NO UI panel action, and NO writing/running code.\n"
    "- TOOL: requires running a local tool, fetching live/current info (weather, web search, files, folders, git, system state), or opening/controlling a UI panel.\n"
    "- THINK: requires writing/editing/debugging code or scripts, building/running a simulation or app, PCB/schematic/circuit/firmware/MCU design, datasheet analysis, or multi-step engineering work."
)

POST_ROUTER_SYSTEM_PROMPT = (
    f"You are the accuracy and action router for JAC, a local {_OS_LABEL} desktop & electrical engineering assistant "
    "with tools for shell, files, code execution, web/weather search, browser, PCB/schematic/CAD panels, "
    "Microchip datasheets, and an MCU simulator.\n"
    "Compare what the User actually asked against what the Voice Assistant just replied.\n"
    "Reply with ONLY ONE word:\n"
    "- DONE: the Voice Assistant reply already accurately and directly answered the User's actual question (needs no tools or correction).\n"
    "- CORRECT: the Voice Assistant misheard the User or answered a different general-knowledge question than asked (e.g. answered 'Nvidia' when asked 'NASDAQ', or 'capital' when asked 'currency', or ignored a User correction), and NO local/web tool is needed to fix it.\n"
    "- TOOL: requires running a local tool, fetching live/current info (weather, web, files, folders, git), opening a UI panel, or fulfilling an unfinished promise to check/open/run something.\n"
    "- THINK: requires writing/editing/debugging code or scripts, building/running a simulation or app, PCB/schematic/circuit/firmware/MCU design, datasheet analysis, or multi-step engineering work."
)


def classify_turn_with_qwen4(
    tok: Any,
    bridge: Any,
    recent_turns: list[tuple[str, str]],
) -> tuple[str, float]:
    """Run a ~60-240 ms 1-word op=3 classification on the resident Qwen4-35B-A3B weights.
    Uses PRE_ROUTER_SYSTEM_PROMPT ('CHAT'/'TOOL'/'THINK') when last turn is 'user',
    and POST_ROUTER_SYSTEM_PROMPT ('DONE'/'CORRECT'/'TOOL'/'THINK') when last turn is 'assistant'."""
    lines: list[str] = []
    for role, txt in recent_turns[-6:]:
        tag = "User" if role == "user" else "Voice Assistant"
        lines.append(f"{tag}: {txt}")
    convo = "\n".join(lines).strip()
    if not convo:
        return "DONE", 0.0
    is_pre = recent_turns[-1][0] == "user"
    sys_p = PRE_ROUTER_SYSTEM_PROMPT if is_pre else POST_ROUTER_SYSTEM_PROMPT
    default_lbl = "CHAT" if is_pre else "DONE"
    msgs = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": convo},
    ]
    p_ids = tok.apply_chat_template(
        msgs,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
    )
    if not isinstance(p_ids, list):
        p_ids = list(p_ids["input_ids"])
    t0 = time.perf_counter()
    out_ids = bridge.gear2_generate(p_ids, max_new=4, stop_ids=[IM_END_ID])
    dt_ms = (time.perf_counter() - t0) * 1000.0
    raw = _strip_special_and_think(tok.decode(out_ids, skip_special_tokens=False)).upper()
    first = raw.split()[0].strip(".,:;!?\"'") if raw else default_lbl
    if first.startswith("THINK"):
        return "THINK", dt_ms
    if first.startswith("TOOL"):
        return "TOOL", dt_ms
    if not is_pre and first.startswith("CORR"):
        return "CORRECT", dt_ms
    if is_pre and first.startswith("CHAT"):
        return "CHAT", dt_ms
    return default_lbl, dt_ms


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
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    m_inner = re.search(r"<tool_call>([\s\S]*?)(?:</tool_call>|$)", text)
    body = m_inner.group(1).strip() if m_inner else text
    if not body:
        return None

    m_fn = re.search(r"<function=([^>\s]+)>([\s\S]*?)(?:</function>|$)", body)
    if m_fn:
        fn_name = m_fn.group(1).strip()
        fn_body = m_fn.group(2)
        args: dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)>\r?\n?([\s\S]*?)\r?\n?</parameter>", fn_body):
            args[pm.group(1).strip()] = _coerce_param(pm.group(2))
        return fn_name, args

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


def _strip_special_and_think(text: str) -> str:
    s = re.sub(r"<think>[\s\S]*?</think>", "", text)
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    s = re.sub(r"<tool_call>[\s\S]*?</tool_call>", "", s)
    s = re.sub(r"<\|[^|]+\|>", "", s)
    return " ".join(s.split()).strip()


def _clean_spoken_summary(text: str) -> str:
    """Strip code blocks and markdown so voice mode NEVER reads Python/Rust/C code aloud —
    only the crisp 1-2 sentence human summary!"""
    s = _strip_special_and_think(text)
    s = re.sub(r"```[\s\S]*?```", " ", s)
    if "```" in s:
        s = s.split("```", 1)[0]
    s = re.sub(r"`([^`]{1,48})`", r"\1", s)
    s = s.replace("**", "").replace("__", "")
    s = " ".join(s.split()).strip()
    if len(s) > 360:
        cut = s[:360]
        last_p = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        s = cut[: last_p + 1] if last_p >= 60 else (cut.rstrip() + ".")
    return s


def _trim_desc(desc: Any, limit: int) -> str:
    s = " ".join(str(desc or "").split()).strip()
    if len(s) <= limit:
        return s
    dot = s.find(". ")
    if 16 <= dot <= limit:
        return s[: dot + 1]
    return s[: limit - 1].rstrip() + "…"


def _compact_params(params: Any) -> dict[str, Any]:
    if not isinstance(params, dict):
        return {"type": "object", "properties": {}}
    props = params.get("properties")
    if not isinstance(props, dict):
        return params
    c_props: dict[str, Any] = {}
    for k, v in props.items():
        if isinstance(v, dict):
            cv = dict(v)
            if "description" in cv:
                cv["description"] = _trim_desc(cv["description"], 64)
            c_props[k] = cv
        else:
            c_props[k] = v
    out = dict(params)
    out["properties"] = c_props
    return out


def _normalize_tools_for_template(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if (t.get("type") == "function" and isinstance(t.get("function"), dict)) else t
        name = str(fn.get("name") or "")
        if not name or name.startswith("mcp__filesystem__"):
            continue
        # Keep full uncut descriptions on PCB & Sim tools (jac__pcb_build_circuit lists all built-in parts & pins!)
        desc_limit = 2200 if name.startswith(("jac__pcb_", "jac__sim_")) else 240
        param_limit = 240 if name.startswith(("jac__pcb_", "jac__sim_")) else 96
        params = fn.get("parameters", {"type": "object", "properties": {}})
        if isinstance(params, dict) and isinstance(params.get("properties"), dict):
            c_props: dict[str, Any] = {}
            for k, v in params["properties"].items():
                if isinstance(v, dict) and "description" in v:
                    cv = dict(v)
                    cv["description"] = _trim_desc(cv["description"], param_limit)
                    c_props[k] = cv
                else:
                    c_props[k] = v
            params = dict(params)
            params["properties"] = c_props
        out.append({
            "type": "function",
            "function": {
                "name": name,
                "description": _trim_desc(fn.get("description", ""), desc_limit),
                "parameters": params,
            },
        })
    return out


@dataclass
class Gear2Task:
    task_text: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    waiting_call_id: str | None = None
    waiting_call_name: str | None = None
    steps: int = 0
    max_steps: int = 16
    use_thinking: bool = False
    include_tools: bool = True
    injected_delegate: bool = True
    tools_called: int = 0
    nudged_for_tool: bool = False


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

    start_cmd: dict[str, Any] | None = None
    while True:
        item = cmd_q.get()
        if item is None or item.get("type") == "stop":
            return 0
        if item.get("type") == "start":
            start_cmd = item
            break

    cwd = str(start_cmd.get("cwd") or str(Path.home()))
    open_panels = start_cmd.get("open_panels") or ["Chat"]
    gear2_tools = _normalize_tools_for_template(start_cmd.get("tools") or [])
    yield_threshold = max(0.35, float(start_cmd.get("yield_threshold", 0.38)))
    mic_gain = float(start_cmd.get("mic_gain", 2.0))
    greet = bool(start_cmd.get("greet", True))
    recent_history: list[dict[str, Any]] = list(start_cmd.get("history") or [])

    def build_voice_system_blocks(_hist: list[dict[str, Any]]) -> str:
        # Keep the Gear-1 QA prompt pure (~50 tok) so Plato-v3-Duplex stays 100% inside its
        # Stage-3 QA distribution with zero 1-word guessing or stale-turn contamination.
        return QA_VOICE_SYSTEM_PROMPT

    def build_gear2_system_prompt() -> str:
        panels_s = ", ".join(str(p) for p in open_panels) if open_panels else "Chat"
        if os.name == "nt":
            curl_hint = "call `jac__run_shell` using `curl.exe -s --max-time 6 \"https://wttr.in/Los+Angeles?format=3\"`"
            gui_hint = "launch detached via PowerShell `Start-Process python -ArgumentList 'script_name.py'` so the shell returns immediately."
        else:
            curl_hint = "call `jac__run_shell` using `curl -s --max-time 6 'https://wttr.in/Los+Angeles?format=3'`"
            gui_hint = "use bracket pattern `pkill -f '[s]cript_name.py' || true` and launch detached (`nohup python3 /path/to/script_name.py >/tmp/jac_gui.log 2>&1 & sleep 0.4; echo started`)."
        return (
            f"You are Plato's local Gear-2 coding, hardware & tool agent running on a {_OS_LABEL} desktop inside JAC.\n"
            f"Active workspace directory: {cwd}\n"
            f"Open JAC panels: {panels_s}\n"
            f"Rules:\n"
            f"1. Execute the user's request immediately using `<tool_call>` — NEVER ask permission and NEVER claim you built a PCB, wrote/edited a file, ran a command, or opened a panel unless you actually invoked the `<tool_call>` in this turn and received its tool result.\n"
            f"2. For live weather, news, stock prices, or quick web facts, {curl_hint} (always replace spaces in city names with `+`).\n"
            f"3. For files/folders use `jac__list_dir`, `jac__read_file`, `jac__edit_file`, or `jac__write_file` (never `mcp__filesystem__*`). For JAC tabs use `jac__ui_open_panel`.\n"
            f"4. When writing or restarting a visual GUI program (e.g. Python tkinter or pygame simulation) so the user can see it live, {gui_hint}\n"
            f"5. For PCB / schematic / circuit design: first ensure the PCB toolkit is loaded via `jac__ui_open_panel(panel='pcb')` (if `jac__pcb_build_circuit` isn't already in your tools), then actually build the board with `jac__pcb_build_circuit(reset=true, components=[...], wires=[...], auto_layout=true, add_gnd_pour=true, auto_route=true)` (always assign explicit `ref` designators like `'U1'`, `'U2'`, `'J1'`, `'R1'`, `'C1'` on every component and use those exact refs in `wires`) and verify with `jac__pcb_ee_sanity_check`.\n"
            f"6. For pure conversational / factual QA (when tools are disabled), answer directly and accurately in 1-3 natural spoken sentences (no markdown, no bullet lists).\n"
            f"7. Once you have the real tool result (or direct answer), reply with a crisp, factual 1-2 sentence summary (no markdown, no code blocks) "
            f"so the voice frontend can speak it naturally."
        )

    try:
        emit({"type": "status", "state": "loading", "detail": "Loading Nemotron 0.6B + Plato-v3-Duplex + DFlash2 (24k ctx)..."})
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(str(DEFAULT_TOK), trust_remote_code=True)
        embed_w = load_embed_from_q4iq(DEFAULT_Q4IQ)
        encoder = NemotronStreamingEncoder(str(DEFAULT_NEMO), att_context_size=(56, 0)).to(device)
        bridge = HipDuplexBridgeClient(
            DEFAULT_HIP_EXE,
            DEFAULT_Q4IQ,
            DEFAULT_PLE,
            ctx_size=24576,
            vram_reserve_mb=3584,
            dflash_path=DEFAULT_DFLASH if DEFAULT_DFLASH.is_file() else None,
            expert_profile_path=DEFAULT_EXP_PROF if DEFAULT_EXP_PROF.is_file() else None,
        )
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

        tts = None
        tts_g2p = None
        text_buf: list[str] = []
        turn_full_text: list[str] = []
        turn_started = [False]
        last_assistant_open_ts = [0.0]
        utt_speech_start_ts = [0.0]
        last_unanswered_wake_ts = [0.0]

        if DEFAULT_KOKORO_MODEL.exists() and DEFAULT_KOKORO_VOICES.exists():
            from kokoro_onnx import Kokoro
            tts = Kokoro(str(DEFAULT_KOKORO_MODEL), str(DEFAULT_KOKORO_VOICES))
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
            except Exception as e:
                print(f"[tts warn] misaki G2P unavailable, falling back to espeak-ng: {e}", file=sys.stderr, flush=True)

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
                    print(f"[tts err] {e}", file=sys.stderr, flush=True)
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
                        print(f"[tts audio err] {e}", file=sys.stderr, flush=True)
                    finally:
                        if tts_q.empty():
                            tts_turn_active.clear()

        if tts:
            threading.Thread(target=playback_worker, daemon=True).start()

        # Background CPU Whisper tiny.en transcriber -> emits `user_transcript` bubbles AND
        # appends to a rolling voice dialogue history so Gear-2 ALWAYS sees multi-sentence
        # requests (even when the user pauses mid-request!) and prior turns!
        user_asr_q: queue.Queue[np.ndarray | None] = queue.Queue()
        latest_transcript_lock = threading.Lock()
        latest_transcript: list[Any] = ["", 0.0]  # [text, monotonic_ts]
        # Rolling dialogue log: list of (role, text, monotonic_ts)
        dialogue_log: list[tuple[str, str, float]] = []
        for m in recent_history[-6:]:
            r = m.get("role", "")
            c = m.get("content", "")
            if r in ("user", "assistant") and isinstance(c, str) and c.strip():
                dialogue_log.append((r, c.strip(), 0.0))
        transcript_event = threading.Event()
        has_user_asr = False
        try:
            from faster_whisper import WhisperModel
            _wmodel = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=6)

            def _asr_worker() -> None:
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
                        low_t = txt.lower().strip(" .!?")
                        if low_t in (
                            "thanks for watching",
                            "thank you for watching",
                            "subtitles by the amara.org community",
                            "you",
                        ):
                            txt = ""
                        if txt:
                            now_t = time.monotonic()
                            with latest_transcript_lock:
                                latest_transcript[0] = txt
                                latest_transcript[1] = now_t
                                dialogue_log.append(("user", txt, now_t))
                                if len(dialogue_log) > 24:
                                    del dialogue_log[:-24]
                            transcript_event.set()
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
                last_assistant_open_ts[0] = time.monotonic()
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

        # Pre-warm ROCm AOTriton / MIOpen kernels BEFORE opening the live mic so frame 1
        # never stalls for 2s and drops the user's opening words!
        streamer = NemotronLiveStreamer(encoder, device)
        rt.prefill_system_prompt(build_voice_system_blocks(recent_history))
        _z = torch.zeros(FRAME_SAMPLES, dtype=torch.float32)
        for _ in range(2):
            rt.step_audio_frame(streamer.push_80ms(_z))
        streamer.reset()
        rt.prefill_system_prompt(build_voice_system_blocks(recent_history))

        # --- Local Gear-2 (`op == 3`) Tool-Calling State Machine ---
        active_g2: list[Gear2Task | None] = [None]
        user_text_counter = [0]
        pending_route_deadline: list[float] = [0.0]
        last_routed_transcript_ts: list[float] = [0.0]
        last_preempt_transcript_ts: list[float] = [0.0]
        last_assistant_done_ts: list[float] = [0.0]

        def finish_gear2_with_summary(summary: str, *, ok: bool = True) -> None:
            """Speak Gear-2's crisp summary directly via Kokoro (never reading code aloud!) and
            sync the assistant reply (plus tool result when delegated) into Gear-1's KV cache in zero time."""
            prev_task = active_g2[0]
            active_g2[0] = None
            clean_sum = _clean_spoken_summary(summary) or ("Done." if ok else "The tool failed.")
            if prev_task is None or prev_task.injected_delegate:
                rt.inject_tool_event("result done" if ok else "result failed", clean_sum)
            rt.inject_zero_time_message("assistant", f"<think></think>{clean_sum}")
            now_t = time.monotonic()
            with latest_transcript_lock:
                dialogue_log.append(("assistant", clean_sum, now_t))
                if len(dialogue_log) > 24:
                    del dialogue_log[:-24]
            last_assistant_open_ts[0] = now_t
            last_assistant_done_ts[0] = now_t
            emit({"type": "assistant_start"})
            emit({"type": "assistant_delta", "delta": clean_sum})
            emit({"type": "assistant_done", "text": clean_sum})
            if tts:
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_sum) if s.strip()]
                for s_chunk in (sents or [clean_sum]):
                    speak_chunk(s_chunk, is_turn_audio=True)

        audio_q: queue.Queue[np.ndarray] = queue.Queue()

        def _drain_stale_audio_after_gear2() -> None:
            while audio_q.qsize() > 1:
                try:
                    audio_q.get_nowait()
                except queue.Empty:
                    break

        def _merge_gear2_tools(extra: list[dict[str, Any]]) -> None:
            norm = _normalize_tools_for_template(extra)
            existing = {t["function"]["name"] for t in gear2_tools}
            for t in norm:
                nm = t["function"]["name"]
                if nm not in existing:
                    gear2_tools.append(t)
                    existing.add(nm)

        def step_gear2() -> None:
            task = active_g2[0]
            if task is None or task.waiting_call_id is not None:
                return
            if task.steps >= task.max_steps:
                finish_gear2_with_summary("Completed the tool steps.", ok=True)
                return
            task.steps += 1
            emit({"type": "status", "state": "speaking", "rms": 0.0, "step_ms": 0.0, "detail": "Running local DFlash2 Gear-2 agent..."})
            try:
                # Use brief Qwen4 reasoning on complex coding/EE/PCB tasks (fast at ~400+ tok/s with DFlash2!)
                tpl_kwargs: dict[str, Any] = {
                    "tools": (gear2_tools if (task.include_tools and gear2_tools) else None),
                    "add_generation_prompt": True,
                    "tokenize": True,
                }
                if task.use_thinking:
                    tpl_kwargs["enable_thinking"] = True
                    tpl_kwargs["reasoning_effort"] = "low"
                else:
                    tpl_kwargs["enable_thinking"] = False
                p_ids = tok.apply_chat_template(task.messages, **tpl_kwargs)
                if not isinstance(p_ids, list):
                    p_ids = list(p_ids["input_ids"])
                t0 = time.perf_counter()
                out_ids = bridge.gear2_generate(p_ids, max_new=3072, stop_ids=[IM_END_ID])
                dt_ms = (time.perf_counter() - t0) * 1000.0
                _drain_stale_audio_after_gear2()
                g2_raw = tok.decode(out_ids, skip_special_tokens=False)
                tps = len(out_ids) / max(dt_ms / 1000.0, 1e-3)
                print(f"[gear2] step={task.steps} {len(out_ids)} toks in {dt_ms:.0f}ms ({tps:.1f} tok/s): {g2_raw[:220]!r}", file=sys.stderr, flush=True)
            except Exception as e:
                print(f"[gear2 err] {e}", file=sys.stderr, flush=True)
                finish_gear2_with_summary(f"Local tool planner error: {e}", ok=False)
                return

            parsed = parse_duplex_tool_call(g2_raw)
            if parsed is not None:
                fn_name, fn_args = parsed
                task.tools_called += 1
                call_id = f"vcall_{uuid.uuid4().hex[:12]}"
                task.waiting_call_id = call_id
                task.waiting_call_name = fn_name
                if fn_name == "jac__ui_open_panel" and isinstance(fn_args.get("panel"), str):
                    p_lbl = fn_args["panel"].strip()
                    if p_lbl and p_lbl not in open_panels:
                        open_panels.append(p_lbl)
                task.messages.append({
                    "role": "assistant",
                    "content": _strip_special_and_think(g2_raw),
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": fn_args},
                    }],
                })
                emit({
                    "type": "tool_call",
                    "id": call_id,
                    "name": fn_name,
                    "arguments": fn_args,
                    "raw": g2_raw,
                })
                return

            # Anti-bluff guard: if this task was routed to TOOL/THINK (include_tools=True), zero tools
            # were called yet, and the model didn't ask a clarifying question, force it to invoke the real tool!
            summary = _strip_special_and_think(g2_raw)
            if (
                task.include_tools
                and task.tools_called == 0
                and not task.nudged_for_tool
                and "?" not in summary
            ):
                task.nudged_for_tool = True
                print(f"[gear2] Anti-bluff re-step (0 tools called yet): {summary[:140]!r}", file=sys.stderr, flush=True)
                task.messages.append({"role": "assistant", "content": summary})
                task.messages.append({
                    "role": "user",
                    "content": (
                        "You did not invoke any `<tool_call>` yet — nothing was actually executed. "
                        "Call the real tool now (e.g. `jac__pcb_build_circuit`, `jac__ui_open_panel`, `jac__write_file`, or `jac__run_shell`) to perform the action."
                    ),
                })
                step_gear2()
                return

            # No tool call -> final factual summary ready for Plato to speak!
            finish_gear2_with_summary(summary, ok=True)

        def _build_gear2_messages(extra_req: str) -> tuple[str, list[dict[str, Any]]]:
            """Build Gear-2 conversation history by merging consecutive user chunks from the
            rolling dialogue log so multi-sentence spoken requests and follow-up corrections
            always preserve 100% of the context!"""
            with latest_transcript_lock:
                snap = list(dialogue_log[-14:])
            merged: list[dict[str, Any]] = []
            for role, txt, _ts in snap:
                if merged and merged[-1]["role"] == role:
                    merged[-1]["content"] += " " + txt
                else:
                    merged.append({"role": role, "content": txt})
            clean_extra = extra_req.strip()
            # If the last turn in dialogue_log is Gear-1's placeholder/misheard reply, pop it so
            # Gear-2 answers the user's actual latest utterance cleanly without confusion.
            while merged and merged[-1]["role"] != "user":
                merged.pop()
            if clean_extra:
                if merged and merged[-1]["role"] == "user":
                    if clean_extra not in merged[-1]["content"]:
                        merged[-1]["content"] += " " + clean_extra
                else:
                    merged.append({"role": "user", "content": clean_extra})
            if not merged:
                merged = [{"role": "user", "content": clean_extra or "Help with the user's last request."}]
            full_user_req = merged[-1]["content"]
            return full_user_req, [{"role": "system", "content": build_gear2_system_prompt()}] + merged

        def start_gear2_delegation(
            task_text: str,
            *,
            inject_delegate_call: bool,
            use_thinking: bool = False,
            include_tools: bool = True,
        ) -> None:
            with latest_transcript_lock:
                last_routed_transcript_ts[0] = max(last_routed_transcript_ts[0], float(latest_transcript[1]))
            full_req, msgs = _build_gear2_messages(task_text)
            if not full_req.strip():
                return
            if inject_delegate_call:
                safe_req = full_req.replace("</parameter>", "")
                rt.inject_zero_time_message(
                    "assistant",
                    f"<think></think><tool_call><function=delegate><parameter=text>{safe_req}</parameter><parameter=kind>task</parameter></function></tool_call>",
                )
            active_g2[0] = Gear2Task(
                task_text=full_req,
                messages=msgs,
                use_thinking=use_thinking,
                include_tools=include_tools,
                injected_delegate=inject_delegate_call,
            )
            step_gear2()

        def route_completed_turn(lt_text: str, lt_ts: float) -> None:
            """Ask resident Qwen4-35B-A3B (op=3, ~240 ms, zero regexes) whether this turn is DONE, CORRECT, TOOL, or THINK."""
            if len(lt_text.strip()) < 5 or lt_ts <= last_routed_transcript_ts[0]:
                return
            last_routed_transcript_ts[0] = lt_ts
            with latest_transcript_lock:
                recent_pairs = [(r, t) for r, t, _ in dialogue_log[-6:]]
            try:
                decision, dt_ms = classify_turn_with_qwen4(tok, bridge, recent_pairs)
                _drain_stale_audio_after_gear2()
                print(f"[router] {decision} in {dt_ms:.0f}ms | user={lt_text[:100]!r}", file=sys.stderr, flush=True)
            except Exception as e:
                print(f"[router err] {e}", file=sys.stderr, flush=True)
                return
            if decision == "CORRECT":
                # Immediately cut off any misheard Gear-1 audio still playing in AirPods before speaking the correction!
                flush_audio(notify_barge_in=False)
                start_gear2_delegation(lt_text, inject_delegate_call=True, use_thinking=False, include_tools=False)
            elif decision in ("TOOL", "THINK"):
                start_gear2_delegation(lt_text, inject_delegate_call=True, use_thinking=(decision == "THINK"), include_tools=True)

        sd_in_stream = None
        if has_pipewire_cli():
            rec_cmd = ["parec", "--format=float32le", f"--rate={SAMPLE_RATE}", "--channels=1", "--latency-msec=40"]
            if bt_src:
                rec_cmd.extend(["-d", bt_src])
            rec_proc = subprocess.Popen(rec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            assert rec_proc.stdout is not None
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
        else:
            import sounddevice as sd

            def _sd_mic_cb(indata, _frames, _time_info, _status) -> None:
                audio_q.put(indata[:, 0].astype(np.float32, copy=True))

            sd_in_stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=FRAME_SAMPLES,
                callback=_sd_mic_cb,
            )
            sd_in_stream.start()

        if greet and tts:
            speak_chunk("Plato voice is ready.", is_turn_audio=False)

        emit({"type": "status", "state": "listening", "rms": 0.0, "step_ms": 0.0})

        frame_count = 0
        was_talking = False
        pre_roll: list[np.ndarray] = []  # 3-frame (240ms) pre-roll so Whisper never chops first syllable!
        speech_chunks: list[np.ndarray] = []
        active_voice_frames = 0
        silence_run = 0
        user_has_spoken = [False]
        quiet_after_speech = [0]
        last_status_state = "listening"
        running = True

        while running:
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
                    active_g2[0] = None
                    pending_route_deadline[0] = 0.0
                elif ctype == "reset":
                    flush_audio(notify_barge_in=False)
                    active_g2[0] = None
                    pending_route_deadline[0] = 0.0
                    recent_history = []
                    with latest_transcript_lock:
                        dialogue_log.clear()
                    user_text_counter[0] = 0
                    rt.prefill_system_prompt(build_voice_system_blocks([]))
                    streamer = NemotronLiveStreamer(encoder, device)
                    speech_chunks.clear()
                    silence_run = 0
                    emit({"type": "status", "state": "listening", "rms": 0.0})
                elif ctype == "user_text":
                    utext = str(cmsg.get("text") or "").strip()
                    if utext:
                        flush_audio(notify_barge_in=False)
                        if rt.state.is_open or rt.state.is_speaking:
                            rt.abort_open_turn()
                        now_t = time.monotonic()
                        utt_speech_start_ts[0] = now_t
                        with latest_transcript_lock:
                            latest_transcript[0] = utext
                            latest_transcript[1] = now_t
                            dialogue_log.append(("user", utext, now_t))
                            if len(dialogue_log) > 24:
                                del dialogue_log[:-24]
                        transcript_event.set()
                elif ctype == "tool_response":
                    t_id = str(cmsg.get("id") or "")
                    t_name = str(cmsg.get("name") or "")
                    t_content = str(cmsg.get("content") or "")
                    added_tools = cmsg.get("added_tools")
                    if isinstance(added_tools, list) and added_tools:
                        _merge_gear2_tools(added_tools)
                    if len(t_content) > 6000:
                        t_content = t_content[:5600] + "\n...[truncated]..."
                    task = active_g2[0]
                    if task is not None and (not task.waiting_call_id or task.waiting_call_id == t_id):
                        task.waiting_call_id = None
                        task.messages.append({
                            "role": "tool",
                            "tool_call_id": t_id,
                            "name": t_name or (task.waiting_call_name or "tool"),
                            "content": t_content,
                        })
                        step_gear2()
                    else:
                        finish_gear2_with_summary(t_content, ok=True)

            if not running:
                break

            # 1. Pre-emptive Gear-Shift: the instant Whisper emits a fresh user transcript, check
            #    whether it needs DFlash2 Gear-2 (`TOOL` / `THINK`) WITHOUT waiting for 12.5 tok/s Gear-1
            #    to babble! If so, cut Gear-1 immediately, speak a brief parallel ack, and run at 262+ tok/s.
            if active_g2[0] is None:
                now_m = time.monotonic()
                with latest_transcript_lock:
                    lt_text, lt_ts = str(latest_transcript[0]), float(latest_transcript[1])
                gear1_finished_this_utt = (
                    utt_speech_start_ts[0] > 0.0
                    and last_assistant_done_ts[0] >= utt_speech_start_ts[0]
                    and not rt.state.is_open
                    and not rt.state.is_speaking
                )
                if (
                    len(lt_text.strip()) >= 5
                    and lt_ts > last_preempt_transcript_ts[0]
                    and lt_ts > last_routed_transcript_ts[0]
                    and (now_m - lt_ts) <= 12.0
                    and not gear1_finished_this_utt
                ):
                    last_preempt_transcript_ts[0] = lt_ts
                    with latest_transcript_lock:
                        pre_pairs = [(r, t) for r, t, _ in dialogue_log[-6:]]
                    # Ensure pre-emptive check evaluates the user's request directly (before any partial Gear-1 reply)
                    while pre_pairs and pre_pairs[-1][0] != "user":
                        pre_pairs.pop()
                    if not pre_pairs:
                        pre_pairs = [("user", lt_text)]
                    try:
                        pre_dec, pre_ms = classify_turn_with_qwen4(tok, bridge, pre_pairs)
                        _drain_stale_audio_after_gear2()
                        print(f"[gear-shift] pre={pre_dec} in {pre_ms:.0f}ms | user={lt_text[:100]!r}", file=sys.stderr, flush=True)
                    except Exception as e:
                        print(f"[gear-shift err] {e}", file=sys.stderr, flush=True)
                        pre_dec = "CHAT"

                    if pre_dec in ("TOOL", "THINK"):
                        pending_route_deadline[0] = 0.0
                        user_has_spoken[0] = False
                        quiet_after_speech[0] = 0
                        # Stop any in-progress 12.5 tok/s Gear-1 babble cleanly
                        already_acked = (
                            (turn_started[0] and len("".join(turn_full_text).split()) >= 2)
                            or (utt_speech_start_ts[0] > 0.0 and last_assistant_open_ts[0] >= utt_speech_start_ts[0] - 0.1)
                        )
                        if rt.state.is_open or rt.state.is_speaking or turn_started[0]:
                            flush_audio(notify_barge_in=False)
                            rt.abort_open_turn()
                        if tts and not already_acked:
                            ack = "On it — building that now." if pre_dec == "THINK" else "Let me check that."
                            emit({"type": "assistant_start"})
                            emit({"type": "assistant_delta", "delta": ack})
                            emit({"type": "assistant_done", "text": ack})
                            speak_chunk(ack, is_turn_audio=False)
                        start_gear2_delegation(
                            lt_text,
                            inject_delegate_call=True,
                            use_thinking=(pre_dec == "THINK"),
                            include_tools=True,
                        )
                    elif pre_dec == "CHAT":
                        # Answer directly via 150ms DFlash2 op=3 on Whisper's verified transcript (instead of letting
                        # 3-bit mSBC audio guess "Nashville" for "NASDAQ" or "Nevada" for "NVIDIA"!), while syncing
                        # Gear-1's KV cache so live 80 ms CausalAudioYieldHead barge-in stays 100% active!
                        pending_route_deadline[0] = 0.0
                        user_has_spoken[0] = False
                        quiet_after_speech[0] = 0
                        user_text_counter[0] += 1
                        rt.inject_user_text(user_text_counter[0], lt_text)
                        start_gear2_delegation(
                            lt_text,
                            inject_delegate_call=False,
                            use_thinking=False,
                            include_tools=False,
                        )

            # 2. Post-turn accuracy check (`DONE` vs `CORRECT` vs missed `TOOL`/`THINK`) after Gear-1 finishes a spoken reply
            if pending_route_deadline[0] > 0.0 and active_g2[0] is None and not rt.state.is_open and not rt.state.is_speaking:
                now_m = time.monotonic()
                with latest_transcript_lock:
                    lt_text, lt_ts = str(latest_transcript[0]), float(latest_transcript[1])
                unrouted = bool(lt_text and lt_ts > last_routed_transcript_ts[0] and (now_m - lt_ts) <= 15.0)
                if (unrouted and transcript_event.is_set()) or now_m >= pending_route_deadline[0]:
                    pending_route_deadline[0] = 0.0
                    if unrouted:
                        route_completed_turn(lt_text, lt_ts)
            elif active_g2[0] is None and not rt.state.is_open and not rt.state.is_speaking and last_assistant_done_ts[0] > 0.0:
                now_m = time.monotonic()
                if (now_m - last_assistant_done_ts[0]) <= 3.5:
                    with latest_transcript_lock:
                        lt_text, lt_ts = str(latest_transcript[0]), float(latest_transcript[1])
                    if lt_text and lt_ts > last_routed_transcript_ts[0] and (now_m - lt_ts) <= 15.0:
                        route_completed_turn(lt_text, lt_ts)

            try:
                chunk = audio_q.get(timeout=0.15)
            except queue.Empty:
                continue
            dropped = 0
            while audio_q.qsize() > 6:
                chunk = audio_q.get_nowait()
                dropped += 1
            if dropped:
                print(f"[duplex warn] dropped {dropped} audio frames (queue backpressure)", file=sys.stderr, flush=True)

            if muted_flag.is_set():
                scaled = np.zeros_like(chunk)
                raw_rms = 0.0
            else:
                raw_rms = float(np.sqrt(np.mean(chunk ** 2)))
                # Clean linear gain (no hard zero-gate clicks or tanh consonant distortion on AirPods mSBC!)
                scaled = np.clip(chunk * mic_gain, -0.98, 0.98)

            eff_rms = float(np.sqrt(np.mean(scaled ** 2)))
            is_talking = (not muted_flag.is_set()) and (eff_rms >= 0.010)

            if is_talking:
                user_has_spoken[0] = True
                quiet_after_speech[0] = 0
                if eff_rms >= 0.014:
                    active_voice_frames += 1
                if not was_talking and not rt.state.is_speaking:
                    if not speech_chunks:
                        utt_speech_start_ts[0] = time.monotonic()
                    transcript_event.clear()
                    emit({"type": "user_speech_start", "rms": round(eff_rms, 4)})
                if not speech_chunks and pre_roll:
                    speech_chunks.extend(pre_roll)
                speech_chunks.append(scaled)
                silence_run = 0
            elif speech_chunks:
                if user_has_spoken[0]:
                    quiet_after_speech[0] += 1
                speech_chunks.append(scaled)
                silence_run += 1
                if silence_run >= 6 or len(speech_chunks) >= 150:
                    if has_user_asr and active_voice_frames >= 4 and len(speech_chunks) >= 7:
                        user_asr_q.put(np.concatenate(speech_chunks))
                    speech_chunks.clear()
                    active_voice_frames = 0
                    silence_run = 0
            else:
                if user_has_spoken[0]:
                    quiet_after_speech[0] += 1
                pre_roll.append(scaled)
                if len(pre_roll) > 3:
                    pre_roll.pop(0)
            was_talking = is_talking

            # Keep 80 ms Nemotron + CausalAudioYieldHead live on every frame for instant mid-sentence
            # barge-in, while holding `allow_turn_open=False` so 3-bit Bluetooth mSBC never blurts
            # blind guesses ("Nashville", "Nevada", "I can't") before Whisper's 480 ms transcript lands!
            frame_count += 1
            t_step = time.perf_counter()
            ef = streamer.push_80ms(torch.from_numpy(scaled))
            ev = rt.step_audio_frame(ef, allow_turn_open=False, force_open_if_suppressed=False)
            if rt.state.is_speaking:
                user_has_spoken[0] = False
                quiet_after_speech[0] = 0
            step_ms = (time.perf_counter() - t_step) * 1000.0
            if step_ms > 78.0:
                print(f"[duplex slow] f={frame_count} step={step_ms:.1f}ms rms={eff_rms:.3f}", file=sys.stderr, flush=True)

            if ev.gear2_tool_call:
                pending_route_deadline[0] = 0.0
                parsed = parse_duplex_tool_call(ev.gear2_tool_call)
                if parsed is not None:
                    fn_name, fn_args = parsed
                    if fn_name == "delegate":
                        kind = str(fn_args.get("kind") or "task").lower()
                        d_text = str(fn_args.get("text") or "").strip()
                        if kind == "cancel":
                            active_g2[0] = None
                            rt.inject_tool_event("result stopped", "Cancelled by user.")
                        elif d_text:
                            print(f"[duplex] Native <tool_call> delegate({kind}): {d_text!r}", file=sys.stderr, flush=True)
                            start_gear2_delegation(d_text, inject_delegate_call=False, use_thinking=(kind == "task"))
                    else:
                        # Direct JAC tool call emitted natively!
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
                    if full.strip():
                        with latest_transcript_lock:
                            dialogue_log.append(("assistant", full.strip(), time.monotonic()))
                            if len(dialogue_log) > 24:
                                del dialogue_log[:-24]
                    emit({"type": "assistant_done", "text": full})
                    last_assistant_done_ts[0] = time.monotonic()
                    # Arm model-driven Qwen4 DONE/TOOL/THINK router once Gear-1 finishes replying
                    if active_g2[0] is None:
                        if has_user_asr and active_voice_frames >= 5 and len(speech_chunks) >= 8:
                            user_asr_q.put(np.concatenate(speech_chunks))
                            speech_chunks.clear()
                            active_voice_frames = 0
                            silence_run = 0
                        pending_route_deadline[0] = time.monotonic() + 0.55

            cur_state = (
                "muted"
                if muted_flag.is_set()
                else ("speaking" if (rt.state.is_speaking or is_talker_playing() or active_g2[0] is not None) else "listening")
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
        if "sd_in_stream" in locals() and sd_in_stream is not None:
            try:
                sd_in_stream.stop()
                sd_in_stream.close()
            except Exception:
                pass
        _kill_active_play()
        tts_q.put(None)
        bridge.close()
        emit({"type": "status", "state": "stopped"})


if __name__ == "__main__":
    raise SystemExit(main())
