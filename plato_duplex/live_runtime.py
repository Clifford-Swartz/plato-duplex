"""Phase 3 Desktop Full-Duplex Runtime (80 ms Gear-1 Voice <-> Unthrottled Gear-2 <tool_call>).

Connects:
  1. Frozen Nemotron 0.6B streaming encoder (80 ms / 1280 samples @ 16 kHz, USER_FRAME_LAG=1)
  2. Trained `audio_proj.pt` + `heads.pt` (UserChannelFusion + CausalAudioYieldHead + ControlHead/Emb)
  3. `duplex_llama_bridge` subprocess running the patched Qwen4-35B-A3B-Plato-v3-Duplex GGUF
     via llama.cpp's standard `cb_eval` hook (keeps 20B PLE active in CPU RAM!)
  4. Pluggable decoupled Talker callback (AmphionLive-1.0-Talker 48 kHz Dots TTS / Kokoro / Qwen3-TTS)
"""
from __future__ import annotations

import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from plato_duplex.modules import (
    AudioProjector,
    DuplexHeads,
    IM_END_ID,
    IM_START_ID,
    PAD_TOKEN_ID,
    TOOL_CALL_ID,
    YIELD_SLOT,
)


@dataclass
class FrameEvent:
    frame_idx: int
    token_id: int
    text_piece: str = ""
    yield_prob: float = 0.0
    yield_fired: bool = False
    gear2_tool_call: Optional[str] = None
    turn_finished: bool = False


class LlamaBridgeClient:
    """Zero-overhead binary IPC client to `duplex_llama_bridge`."""

    def __init__(
        self,
        bridge_exe: str | Path,
        gguf_path: str | Path,
        *,
        ctx_size: int = 8192,
        ngl: int = 999,
        threads: int = 8,
    ):
        cmd = [
            str(bridge_exe),
            "--model", str(gguf_path),
            "--ctx", str(ctx_size),
            "--ngl", str(ngl),
            "--threads", str(threads),
            "--pad-id", str(PAD_TOKEN_ID),
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        assert self.proc.stderr is not None
        ready = self.proc.stderr.readline().decode("utf-8", errors="replace").strip()
        if not ready.startswith("READY "):
            err = self.proc.stderr.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"duplex_llama_bridge failed to start: {ready!r}\n{err}")
        parts = ready.split()
        self.hidden_size = int(parts[1])
        self.vocab_size = int(parts[2])

    def reset_kv(self) -> None:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(struct.pack("<I", 2))
        self.proc.stdin.flush()
        self.proc.stdout.read(4)

    def step_batch(self, ple_ids: list[int], fused_embeds: np.ndarray) -> tuple[int, float, float, np.ndarray]:
        """Send `N` slots `(ple_ids[N], fused_embeds[N, H] float32)` and receive
        `(argmax_token_id, argmax_logit, pad_logit, last_hidden[H])`."""
        assert self.proc.stdin and self.proc.stdout
        n = len(ple_ids)
        arr = np.ascontiguousarray(fused_embeds, dtype=np.float32)
        assert arr.shape == (n, self.hidden_size)
        hdr = struct.pack("<II", 1, n)
        ids_bytes = np.asarray(ple_ids, dtype=np.int32).tobytes()
        self.proc.stdin.write(hdr + ids_bytes + arr.tobytes())
        self.proc.stdin.flush()
        resp_hdr = self.proc.stdout.read(12)
        tok_id, top_logit, pad_logit = struct.unpack("<iff", resp_hdr)
        h_raw = self.proc.stdout.read(self.hidden_size * 4)
        last_h = np.frombuffer(h_raw, dtype=np.float32).copy()
        return tok_id, top_logit, pad_logit, last_h

    def gear2_generate(
        self,
        prompt_ids: list[int],
        *,
        max_new: int = 384,
        stop_ids: list[int] | None = None,
    ) -> list[int]:
        """Unthrottled Gear-2 text/tool generation (`op == 3`) on the exact same resident weights,
        preserving the live 80 ms voice KV/GDN/PLE state bit-exact."""
        assert self.proc.stdin and self.proc.stdout
        stops = stop_ids if stop_ids is not None else [IM_END_ID]
        hdr = struct.pack("<IIII", 3, len(prompt_ids), int(max_new), len(stops))
        s_bytes = np.asarray(stops, dtype=np.int32).tobytes() if stops else b""
        p_bytes = np.asarray(prompt_ids, dtype=np.int32).tobytes() if prompt_ids else b""
        self.proc.stdin.write(hdr + s_bytes + p_bytes)
        self.proc.stdin.flush()
        (n_out,) = struct.unpack("<I", self.proc.stdout.read(4))
        if n_out == 0:
            return []
        raw = self.proc.stdout.read(n_out * 4)
        return np.frombuffer(raw, dtype=np.int32).tolist()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin
                self.proc.stdin.write(struct.pack("<I", 0))
                self.proc.stdin.flush()
            except Exception:
                pass
            self.proc.terminate()


@dataclass
class DuplexSessionState:
    frame_idx: int = 0
    prev_token_id: int = PAD_TOKEN_ID
    is_open: bool = False
    is_speaking: bool = False
    yield_consumed: bool = False
    suppressed_open: bool = False
    in_think: bool = False
    spoken_chars: str = ""
    fusion_history: Optional[torch.Tensor] = None       # [1, <=37, 1024]
    yield_audio_buf: list[torch.Tensor] = field(default_factory=list)  # last 38 raw 1024-dim frames
    yield_hidden_buf: list[torch.Tensor] = field(default_factory=list) # last 38 thinker 2048-dim h states
    active_tokens: list[int] = field(default_factory=list)


class DesktopDuplexRuntime:
    """Real-time 80 ms full-duplex loop for Plato-v3-Duplex with Gear-1 <-> Gear-2 switching."""

    def __init__(
        self,
        ckpt_dir: str | Path,
        tokenizer,
        embed_weight: torch.Tensor,
        bridge: LlamaBridgeClient,
        *,
        hidden_size: int = 2048,
        audio_dim: int = 1024,
        yield_threshold: float = 0.15,
        device: str = "cpu",
        on_talker_token: Optional[Callable[[str], None]] = None,
        on_talker_flush: Optional[Callable[[], None]] = None,
        is_talker_playing: Optional[Callable[[], bool]] = None,
    ):
        self.device = torch.device(device)
        self.tokenizer = tokenizer
        self.embed_weight = embed_weight.to(self.device, dtype=torch.float32)
        self.bridge = bridge
        self.yield_threshold = yield_threshold
        self.on_talker_token = on_talker_token
        self.on_talker_flush = on_talker_flush
        self.is_talker_playing = is_talker_playing
        self.tool_end_id = int(tokenizer.convert_tokens_to_ids("</tool_call>"))

        ckpt = Path(ckpt_dir)
        self.audio_proj = AudioProjector(audio_dim, hidden_size).to(self.device)
        self.audio_proj.load_state_dict(torch.load(ckpt / "audio_proj.pt", map_location="cpu"))
        self.audio_proj.eval()

        self.heads = DuplexHeads(hidden_size, audio_dim).to(self.device)
        self.heads.load_state_dict(torch.load(ckpt / "heads.pt", map_location="cpu"))
        self.heads.eval()

        self.state = DuplexSessionState()

    def _embed(self, ids: list[int]) -> torch.Tensor:
        t = torch.tensor(ids, dtype=torch.long, device=self.device)
        return self.embed_weight[t].unsqueeze(0)  # [1, N, H]

    def _push_fusion_history(self, z: torch.Tensor) -> None:
        keep = self.heads.fusion.window_frames - 1
        if self.state.fusion_history is None:
            self.state.fusion_history = z[:, -keep:].detach()
        else:
            cat = torch.cat([self.state.fusion_history, z.detach()], dim=1)
            self.state.fusion_history = cat[:, -keep:]

    @torch.no_grad()
    def prefill_system_prompt(self, system_text: str | list[str]) -> None:
        """Prefill one or more `<|im_start|>system\n...<|im_end|>` blocks (matches EmiliaDuplex
        2-block `[tools_block, role_block]` delegation prompt token-for-token!)."""
        self.bridge.reset_kv()
        self.state = DuplexSessionState()
        blocks = [system_text] if isinstance(system_text, str) else list(system_text)
        ids: list[int] = []
        for blk in blocks:
            ids.extend(
                [IM_START_ID]
                + self.tokenizer.encode("system\n" + blk, add_special_tokens=False)
                + [IM_END_ID]
            )
        emb = self._embed(ids)
        zeros = torch.zeros_like(emb)
        closed = torch.zeros((1, len(ids)), dtype=torch.bool, device=self.device)
        fused, z = self.heads.fusion(emb, zeros, closed, history=None)
        self._push_fusion_history(z)
        self.bridge.step_batch(ids, fused[0].cpu().numpy())

    @torch.no_grad()
    def inject_zero_time_message(self, role: str, content: str) -> None:
        """Zero-time injection (`kind == 'in'`, closed=False, user=0) of any chat turn:
        - `role="tool"`, `content="progress\n..."` or `"result done\n..."` (exact EmiliaDuplex!)
        - `role="user"`, `content="[USER TEXT #1]\n..."` (exact EmiliaDuplex typed text!)"""
        ids = (
            [IM_START_ID]
            + self.tokenizer.encode(f"{role}\n{content}", add_special_tokens=False)
            + [IM_END_ID]
        )
        emb = self._embed(ids)
        zeros = torch.zeros_like(emb)
        closed = torch.zeros((1, len(ids)), dtype=torch.bool, device=self.device)
        fused, z = self.heads.fusion(emb, zeros, closed, history=self.state.fusion_history)
        self._push_fusion_history(z)
        self.bridge.step_batch(ids, fused[0].cpu().numpy())

    @torch.no_grad()
    def inject_tool_event(self, status_header: str, body: str) -> None:
        """Exact EmiliaDuplex `<|im_start|>tool\n{status_header}\n{body}<|im_end|>` injection
        (`status_header` in `'progress'`, `'result done'`, `'result failed'`, `'result stopped'`)."""
        self.inject_zero_time_message("tool", f"{status_header}\n{body}")

    @torch.no_grad()
    def inject_user_text(self, text_idx: int, text: str) -> None:
        """Exact EmiliaDuplex `<|im_start|>user\n[USER TEXT #{n}]\n{text}<|im_end|>` injection."""
        self.inject_zero_time_message("user", f"[USER TEXT #{text_idx}]\n{text}")

    @torch.no_grad()
    def open_assistant_reply(self) -> FrameEvent:
        """Zero-time open of an assistant spoken turn (`<|im_start|>assistant\n<think></think>`)
        right after injecting `<|im_start|>tool\nresult done\n...` or `[USER TEXT #n]`.
        Returns the first spoken piece immediately; subsequent tokens stream on 80 ms frames
        with full live `CausalAudioYieldHead` barge-in active!"""
        st = self.state
        st.is_open = True
        st.is_speaking = True
        st.suppressed_open = False
        st.in_think = False
        st.spoken_chars = ""
        hdr_ids = (
            [IM_START_ID]
            + self.tokenizer.encode("assistant\n", add_special_tokens=False)
            + [248068, 248069]  # <think></think>
        )
        st.active_tokens = list(hdr_ids)
        emb = self._embed(hdr_ids)
        zeros = torch.zeros_like(emb)
        closed = torch.zeros((1, len(hdr_ids)), dtype=torch.bool, device=self.device)
        fused, z = self.heads.fusion(emb, zeros, closed, history=st.fusion_history)
        self._push_fusion_history(z)
        first_tok, _, _, _ = self.bridge.step_batch(hdr_ids, fused[0].cpu().numpy())
        st.prev_token_id = first_tok
        ev = FrameEvent(frame_idx=st.frame_idx, token_id=IM_START_ID)
        if first_tok in (IM_END_ID, PAD_TOKEN_ID):
            st.is_speaking = False
            st.active_tokens.clear()
            if first_tok == PAD_TOKEN_ID:
                st.is_open = False
            else:
                ev.turn_finished = True
            return ev
        st.active_tokens.append(first_tok)
        piece = self.tokenizer.decode([first_tok], skip_special_tokens=True)
        if piece:
            st.spoken_chars += piece
            ev.text_piece = piece
            if self.on_talker_token:
                self.on_talker_token(piece)
        return ev

    @torch.no_grad()
    def abort_open_turn(self) -> None:
        """Cleanly close an in-progress Gear-1 voice turn (`<|im_end|>`) when pre-emptively
        shifting into DFlash2 Gear-2 so no dangling assistant block remains in the voice KV cache."""
        st = self.state
        if st.is_open:
            end_emb = self._embed([IM_END_ID])
            zeros = torch.zeros_like(end_emb)
            closed = torch.zeros((1, 1), dtype=torch.bool, device=self.device)
            fused, z = self.heads.fusion(end_emb, zeros, closed, history=st.fusion_history)
            self._push_fusion_history(z)
            self.bridge.step_batch([IM_END_ID], fused[0].cpu().numpy())
        st.is_open = False
        st.is_speaking = False
        st.suppressed_open = False
        st.in_think = False
        st.spoken_chars = ""
        st.prev_token_id = PAD_TOKEN_ID
        st.active_tokens.clear()

    @torch.no_grad()
    def inject_tool_response(self, tool_response_text: str) -> None:
        """Back-compat wrapper for zero-time user/tool injection."""
        self.inject_zero_time_message("user", tool_response_text)

    @torch.no_grad()
    def step_audio_frame(
        self,
        enc_frame_1024: torch.Tensor,
        *,
        allow_turn_open: bool = True,
        force_open_if_suppressed: bool = False,
    ) -> FrameEvent:
        """Advance full-duplex session by one 80 ms Nemotron frame (`[1024]`)."""
        st = self.state
        f_idx = st.frame_idx
        st.frame_idx += 1

        enc_1 = enc_frame_1024.to(self.device, dtype=torch.float32).view(1, 1, -1)
        u_proj = self.audio_proj(enc_1)  # [1, 1, H]

        token_in = st.prev_token_id
        consumed = st.yield_consumed
        if token_in == IM_START_ID:
            st.is_open = True
        is_closed = (not (st.is_open or consumed)) or (token_in == PAD_TOKEN_ID and not consumed)
        if token_in == IM_END_ID or consumed:
            st.is_open = False

        if consumed:
            slot_text = self.heads.control_embedding.weight[YIELD_SLOT].view(1, 1, -1)
            ple_id = PAD_TOKEN_ID
        else:
            slot_text = self._embed([token_in])
            ple_id = token_in

        closed_t = torch.tensor([[is_closed]], dtype=torch.bool, device=self.device)
        fused, z = self.heads.fusion(slot_text, u_proj, closed_t, history=st.fusion_history)
        self._push_fusion_history(z)

        nxt_tok, _, _, last_h_np = self.bridge.step_batch([ple_id], fused[0].cpu().numpy())

        # Yield head readout (rolling 38-frame real hidden buffer + h_null on active Writing frames)
        st.yield_audio_buf.append(enc_1.squeeze(0))  # [1, 1024]
        h_last = torch.from_numpy(last_h_np).to(self.device).view(1, -1)  # [1, 2048]
        st.yield_hidden_buf.append(h_last)
        w_max = self.heads.yield_head.window_frames
        if len(st.yield_audio_buf) > w_max:
            st.yield_audio_buf.pop(0)
        if len(st.yield_hidden_buf) > w_max:
            st.yield_hidden_buf.pop(0)
        a_win = torch.cat(st.yield_audio_buf, dim=0).unsqueeze(0)   # [1, W, 1024]
        h_win = torch.cat(st.yield_hidden_buf, dim=0).unsqueeze(0)  # [1, W, 2048]
        drop_mask = torch.zeros((1, a_win.shape[1]), dtype=torch.bool, device=self.device)
        if not is_closed:
            drop_mask[0, -1] = True
        y_logit = self.heads.yield_logits(h_win, a_win, drop_hidden_mask=drop_mask)[0, -1]
        y_prob = float(torch.sigmoid(y_logit).item())

        ev = FrameEvent(frame_idx=f_idx, token_id=nxt_tok, yield_prob=y_prob)
        st.yield_consumed = False

        currently_speaking = st.is_speaking or (
            bool(self.is_talker_playing()) if self.is_talker_playing is not None else False
        )
        if currently_speaking and not consumed and y_prob >= self.yield_threshold:
            ev.yield_fired = True
            st.yield_consumed = True
            st.is_open = False
            st.is_speaking = False
            st.suppressed_open = False
            st.in_think = False
            st.spoken_chars = ""
            st.prev_token_id = PAD_TOKEN_ID
            st.active_tokens.clear()
            if self.on_talker_flush:
                self.on_talker_flush()
            return ev

        if consumed:
            nxt_tok = PAD_TOKEN_ID

        # While listening (not in an open assistant turn), only <|im_start|> or <tool_call> can open a turn;
        # ignore any stray non-PAD token so it never leaks into speech or PLE state.
        if not st.is_open:
            if nxt_tok not in (PAD_TOKEN_ID, IM_START_ID, TOOL_CALL_ID):
                nxt_tok = PAD_TOKEN_ID
                ev.token_id = PAD_TOKEN_ID
            elif nxt_tok in (IM_START_ID, TOOL_CALL_ID):
                if not allow_turn_open:
                    # User is still actively mid-sentence — keep encoding their speech into KV
                    # instead of interrupting them prematurely (e.g. guessing "capital" before "currency"!).
                    st.suppressed_open = True
                    nxt_tok = PAD_TOKEN_ID
                    ev.token_id = PAD_TOKEN_ID
                else:
                    st.suppressed_open = False
            elif force_open_if_suppressed and st.suppressed_open and allow_turn_open:
                st.suppressed_open = False
                nxt_tok = IM_START_ID
                ev.token_id = IM_START_ID

        st.prev_token_id = nxt_tok
        if nxt_tok == PAD_TOKEN_ID:
            return ev

        # Gear-2 silent unthrottled burst if `<tool_call>` opens!
        if nxt_tok == TOOL_CALL_ID:
            tool_toks = [TOOL_CALL_ID]
            for _ in range(256):
                t_emb = self._embed([st.prev_token_id])
                z_u = torch.zeros_like(t_emb)
                cl0 = torch.zeros((1, 1), dtype=torch.bool, device=self.device)
                f_b, z_b = self.heads.fusion(t_emb, z_u, cl0, history=st.fusion_history)
                self._push_fusion_history(z_b)
                btok, _, _, _ = self.bridge.step_batch([st.prev_token_id], f_b[0].cpu().numpy())
                st.prev_token_id = btok
                tool_toks.append(btok)
                if btok in (IM_END_ID, PAD_TOKEN_ID):
                    break
            ev.gear2_tool_call = self.tokenizer.decode(tool_toks, skip_special_tokens=False)
            if st.prev_token_id == IM_END_ID:
                st.is_speaking = False
                st.active_tokens.clear()
                ev.turn_finished = True
            return ev

        # Gear-1 spoken token: always feed deterministic `<|im_start|>assistant\n<think></think>` header
        # in one batch so Gear-1 NEVER enters an open `<think>` chain-of-thought on the 12.5 tok/s speech clock!
        if nxt_tok == IM_START_ID:
            st.is_open = True
            st.is_speaking = True
            st.in_think = False
            st.spoken_chars = ""
            hdr_ids = (
                [IM_START_ID]
                + self.tokenizer.encode("assistant\n", add_special_tokens=False)
                + [248068, 248069]  # <think></think>
            )
            st.active_tokens = list(hdr_ids)
            h_emb = self._embed(hdr_ids)
            h_zeros = torch.zeros_like(h_emb)
            h_closed = torch.zeros((1, len(hdr_ids)), dtype=torch.bool, device=self.device)
            f_h, z_h = self.heads.fusion(h_emb, h_zeros, h_closed, history=st.fusion_history)
            self._push_fusion_history(z_h)
            btok, _, _, _ = self.bridge.step_batch(hdr_ids, f_h[0].cpu().numpy())
            st.prev_token_id = btok
            st.active_tokens.append(btok)
            if btok == TOOL_CALL_ID:
                cl0 = torch.zeros((1, 1), dtype=torch.bool, device=self.device)
                tool_toks = [TOOL_CALL_ID]
                for _ in range(256):
                    te = self._embed([st.prev_token_id])
                    fb2, zb2 = self.heads.fusion(te, torch.zeros_like(te), cl0, history=st.fusion_history)
                    self._push_fusion_history(zb2)
                    bt2, _, _, _ = self.bridge.step_batch([st.prev_token_id], fb2[0].cpu().numpy())
                    st.prev_token_id = bt2
                    tool_toks.append(bt2)
                    if bt2 in (IM_END_ID, PAD_TOKEN_ID):
                        break
                ev.gear2_tool_call = self.tokenizer.decode(tool_toks, skip_special_tokens=False)
                if st.prev_token_id == IM_END_ID:
                    st.is_speaking = False
                    st.active_tokens.clear()
                    ev.turn_finished = True
            elif btok in (IM_END_ID, PAD_TOKEN_ID):
                st.is_open = False
                st.is_speaking = False
                st.active_tokens.clear()
                if btok == IM_END_ID:
                    ev.turn_finished = True
            else:
                p = self.tokenizer.decode([btok], skip_special_tokens=True)
                if p:
                    st.spoken_chars += p
                    ev.text_piece = p
                    if self.on_talker_token:
                        self.on_talker_token(p)
        elif nxt_tok == IM_END_ID:
            # Keep `st.prev_token_id = IM_END_ID` AND `st.is_open = True` for one frame so the
            # next frame feeds `<|im_end|>` into the model with `is_closed=False` and then closes
            # `st.is_open = False` — matching `train.py` & `generate_audio_demos.py` 1-to-1!
            if st.is_speaking:
                st.is_speaking = False
                st.in_think = False
                st.spoken_chars = ""
                st.active_tokens.clear()
                ev.turn_finished = True
        else:
            st.active_tokens.append(nxt_tok)
            if nxt_tok == 248068:
                st.in_think = True
            elif nxt_tok == 248069:
                st.in_think = False
            elif not st.in_think:
                piece = self.tokenizer.decode([nxt_tok], skip_special_tokens=True)
                candidate = st.spoken_chars + piece
                # Never let Gear-1 read raw markdown code fences out loud or ramble indefinitely at 12.5 tok/s;
                # cap spoken voice turns cleanly so DFlash2 Gear-2 handles coding/tools at 262 tok/s!
                hit_code_fence = "```" in candidate
                hit_len_cap = len(st.active_tokens) >= 96 and any(piece.endswith(c) for c in (".", "!", "?", "\n"))
                hard_len_cap = len(st.active_tokens) >= 120
                if hit_code_fence:
                    clean_tail = piece.replace("`", "")
                    if clean_tail and self.on_talker_token:
                        st.spoken_chars += clean_tail
                        ev.text_piece = clean_tail
                        self.on_talker_token(clean_tail)
                    st.prev_token_id = IM_END_ID
                    st.is_speaking = False
                    st.in_think = False
                    st.spoken_chars = ""
                    st.active_tokens.clear()
                    ev.turn_finished = True
                else:
                    if piece:
                        st.spoken_chars = candidate
                        ev.text_piece = piece
                        if self.on_talker_token:
                            self.on_talker_token(piece)
                    if hit_len_cap or hard_len_cap:
                        st.prev_token_id = IM_END_ID
                        st.is_speaking = False
                        st.in_think = False
                        st.spoken_chars = ""
                        st.active_tokens.clear()
                        ev.turn_finished = True
        return ev
