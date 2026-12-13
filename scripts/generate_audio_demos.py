"""End-to-End 48 kHz Full-Duplex Audio-In -> Plato-v3-Duplex Thinker -> AmphionLive-1.0-Talker Demo Generator.

Produces 3 real audio demos ready for multimodal listening & human playback:
  1. `demo1_qa_bargein_stereo.wav`: Multi-turn EN QA with real user barge-in interruption
     (Left = user mic, Right = Plato-v3-Duplex 48 kHz voice cutting off on CausalAudioYieldHead!).
  2. `demo2_delegation_toolcall_stereo.wav`: EN delegation session showing spoken Gear-1 reply +
     silent Gear-2 `<tool_call>` (never spoken aloud) + follow-up after `<tool_response>`.
  3. `demo3_voiceclone_ref_6s.wav` + `demo3_voiceclone_plato_reply.wav`: Zero-shot CAM++ voice
     cloning from an unseen 6-second real-human LibriSpeech clip!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from transformers import AutoTokenizer

from plato_duplex.dataset import (
    EmiliaDuplexDataset,
    LibriSpeechASRDataset,
    download_librispeech_shards,
)
from plato_duplex.encoder import NemotronStreamingEncoder
from plato_duplex.modules import IM_END_ID, IM_START_ID, PAD_TOKEN_ID, TOOL_CALL_ID, YIELD_SLOT
from plato_duplex.qwen4_thinker import Qwen4DuplexThinker
from plato_duplex.train import USER_FRAME_LAG_SAMPLES
from scripts.eval_duplex import download_en_val_shards

SR_IN = 16000
SR_OUT = 48000
FRAME_SAMPLES_OUT = int(SR_OUT * 0.08)  # 3840 samples per 80 ms frame at 48 kHz


def strip_think_and_special(text: str) -> str:
    import re
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    s = re.sub(r"<tool_call>.*?</tool_call>", "", s, flags=re.S)
    s = re.sub(r"<\|[^|]+\|>", "", s)
    s = re.sub(r"^\s*assistant\s*", "", s)
    return " ".join(s.split()).strip()


@torch.no_grad()
def synth_48k(dots, prompt_audio_48k: torch.Tensor, text: str, seed: int = 42) -> np.ndarray:
    from dots_tts.data.pipelines.tokenizing import build_generation_schedule
    from dots_tts.data.pipelines.tts_pipeline import DEFAULT_TRAIN_TEMPLATE

    clean = strip_think_and_special(text)
    if not clean:
        return np.zeros((0,), dtype=np.float32)
    max_toks = max(40, min(260, int(len(clean.split()) * 6 + 35)))
    schedule = build_generation_schedule(
        text=clean,
        tokenizer=dots.tokenizer,
        template=DEFAULT_TRAIN_TEMPLATE,
        max_audio_tokens=max_toks,
    )
    inputs = {
        "generation_schedule": torch.tensor([schedule["schedule_ids"]], device=prompt_audio_48k.device),
        "prompt_audio": prompt_audio_48k,
    }
    for attempt in range(4):
        torch.manual_seed(seed + attempt * 1337)
        audio = dots.generate_audio(
            inputs, precision="bfloat16", ode_method="euler", num_steps=10, guidance_scale=1.2
        )
        pcm = audio.float().cpu().numpy().reshape(-1)
        if np.isfinite(pcm).all() and len(pcm) > SR_OUT // 4:
            active = np.flatnonzero(np.abs(pcm) >= 0.005)
            if len(active):
                pcm = pcm[max(0, active[0] - SR_OUT // 25) : active[-1] + SR_OUT // 12]
            return np.clip(pcm, -0.98, 0.98).astype(np.float32)
    return np.zeros((0,), dtype=np.float32)


def load_ref_48k(wav_path: Path, device: torch.device) -> torch.Tensor:
    from dots_tts.utils.audio import high_quality_resample
    samples, sr = sf.read(str(wav_path), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=-1)
    # Cap at 10s (CAM++ max window)
    samples = samples[: int(sr * 10)]
    t = torch.from_numpy(samples.copy())[None]
    if sr != SR_OUT:
        t = high_quality_resample(t, orig_sr=sr, target_sr=SR_OUT)
    return t[0].to(device)


@torch.no_grad()
def run_duplex_audio_session(
    item: dict,
    thinker: Qwen4DuplexThinker,
    encoder: NemotronStreamingEncoder,
    dots,
    prompt_audio_48k: torch.Tensor,
    tok,
    device: torch.device,
    *,
    max_frames: int = 340,
    yield_threshold: float = 0.15,
) -> tuple[np.ndarray, dict]:
    """Live 80 ms frame-by-frame full-duplex rollout producing a stereo 48 kHz waveform:
      - Left  channel: User 16 kHz mic audio upsampled to 48 kHz
      - Right channel: Plato-v3-Duplex 48 kHz Talker audio (cuts off immediately on yield!)
    """
    from dots_tts.utils.audio import high_quality_resample

    dtype = thinker.audio_proj.fc1.weight.dtype
    emb_layer = thinker.get_input_embeddings()
    tool_end_id = int(tok.convert_tokens_to_ids("</tool_call>"))

    w_user = item["wave"]
    wav_enc = torch.zeros((1, USER_FRAME_LAG_SAMPLES + len(w_user)), dtype=torch.float32, device=device)
    wav_enc[0, USER_FRAME_LAG_SAMPLES:] = w_user.to(device)
    wlen = torch.tensor([wav_enc.shape[1]], dtype=torch.long, device=device)
    enc_all, _ = encoder.encode_batch(wav_enc, wlen)

    nf = min(item["num_frames"], max_frames)
    ef = enc_all[0, :nf].to(dtype)
    u_proj = thinker.audio_proj(ef)

    # Upsample user track to 48 kHz for Left channel
    user_48k = high_quality_resample(w_user[: nf * 1280][None], orig_sr=SR_IN, target_sr=SR_OUT)[0].cpu().numpy()
    total_samples = max(len(user_48k), (nf + 40) * FRAME_SAMPLES_OUT)
    left = np.zeros((total_samples,), dtype=np.float32)
    right = np.zeros((total_samples,), dtype=np.float32)
    left[: len(user_48k)] = np.clip(user_48k, -0.95, 0.95)

    # Extract prompt + any scheduled `kind == 'in'` inserts by frame
    prompt_ids = [t for k, t in zip(item["kinds"], item["token_ids"]) if k == "prompt"]
    in_by_frame: dict[int, list[int]] = {}
    for k, fr, t in zip(item["kinds"], item["frames"], item["token_ids"]):
        if k == "in" and fr < nf:
            in_by_frame.setdefault(fr, []).append(t)

    # Ground-truth events for comparison
    gt_yields = [fr for k, fr, yl in zip(item["kinds"], item["frames"], item["yield_lbl"]) if k == "frame" and yl == 1.0 and fr < nf]
    gt_starts = [fr for k, fr, t in zip(item["kinds"], item["frames"], item["token_ids"]) if k == "frame" and t == IM_START_ID and fr < nf]

    in_toks = list(prompt_ids)
    closeds = [False] * len(prompt_ids)
    yield_ins = [False] * len(prompt_ids)
    users = [torch.zeros((thinker.hidden_size,), dtype=dtype, device=device) for _ in range(len(prompt_ids))]
    frame_slot_indices: list[int] = []

    prev_tok = PAD_TOKEN_ID
    is_open = False
    yield_consumed = False

    # Active Talker playback tracking on 48 kHz Right channel
    active_play_end_sample = 0
    active_turn_start_frame = None
    active_turn_toks: list[int] = []
    events: list[dict] = []

    def commit_spoken_turn(start_f: int, toks: list[int], end_cut_frame: int | None = None) -> int:
        nonlocal active_play_end_sample
        raw = tok.decode(toks, skip_special_tokens=False)
        spoken = strip_think_and_special(raw)
        tool_part = ""
        if "<tool_call>" in raw:
            tool_part = raw[raw.find("<tool_call>") :]
        ev = {
            "type": "turn",
            "start_frame": start_f,
            "start_sec": round(start_f * 0.08, 2),
            "spoken_text": spoken,
            "tool_call": tool_part[:240],
        }
        if spoken:
            pcm = synth_48k(dots, prompt_audio_48k, spoken, seed=100 + start_f)
            s0 = (start_f + 2) * FRAME_SAMPLES_OUT  # 160 ms talker start-up delay
            s1 = min(total_samples, s0 + len(pcm))
            if end_cut_frame is not None:
                cut_s = min(s1, end_cut_frame * FRAME_SAMPLES_OUT)
                if cut_s > s0:
                    seg = pcm[: cut_s - s0].copy()
                    # Smooth 15 ms fade-out on barge-in cut
                    fade = min(len(seg), int(0.015 * SR_OUT))
                    if fade > 0:
                        seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                    right[s0:cut_s] = np.clip(right[s0:cut_s] + seg, -0.95, 0.95)
                    active_play_end_sample = cut_s
                    ev["cut_at_sec"] = round(end_cut_frame * 0.08, 2)
            else:
                right[s0:s1] = np.clip(right[s0:s1] + pcm[: s1 - s0], -0.95, 0.95)
                active_play_end_sample = max(active_play_end_sample, s1)
            ev["audio_sec"] = round(len(pcm) / SR_OUT, 2)
        events.append(ev)
        return active_play_end_sample

    for f in range(nf):
        # Inject zero-time `<tool_response>` if scheduled at this frame
        if f in in_by_frame:
            for tid in in_by_frame[f]:
                in_toks.append(tid)
                closeds.append(False)
                yield_ins.append(False)
                users.append(torch.zeros((thinker.hidden_size,), dtype=dtype, device=device))

        token_in = prev_tok
        consumed = yield_consumed
        if token_in == IM_START_ID:
            is_open = True
        is_closed = (not (is_open or consumed)) or (token_in == PAD_TOKEN_ID and not consumed)
        if token_in == IM_END_ID or consumed:
            is_open = False

        frame_slot_indices.append(len(in_toks))
        if consumed:
            in_toks.append(PAD_TOKEN_ID)
            yield_ins.append(True)
        else:
            in_toks.append(token_in)
            yield_ins.append(False)
        closeds.append(is_closed)
        users.append(u_proj[f])

        in_t = torch.tensor([in_toks], dtype=torch.long, device=device)
        cl_t = torch.tensor([closeds], dtype=torch.bool, device=device)
        yi_t = torch.tensor([yield_ins], dtype=torch.bool, device=device)
        us_t = torch.stack(users, dim=0).unsqueeze(0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            txt_emb = emb_layer(in_t).to(dtype)
            if yi_t.any():
                yv = thinker.heads.control_embedding.weight[YIELD_SLOT].to(dtype).view(1, 1, -1)
                txt_emb = torch.where(yi_t.unsqueeze(-1), yv, txt_emb)
            fused, _ = thinker.heads.fusion(txt_emb, us_t, cl_t)
            out, last_h = thinker.forward_with_embeds(fused, in_t, return_last_hidden=True)

        nxt = int(out.logits[0, -1].argmax().item())

        # Check CausalAudioYieldHead on current frame (h_null if Writing, real if Speaking PAD!)
        f_idx_t = torch.tensor(frame_slot_indices, dtype=torch.long, device=device)
        phys_h = last_h[:, f_idx_t, :].to(dtype)
        a_so_far = ef[: f + 1].unsqueeze(0)
        drop_m = torch.zeros((1, f + 1), dtype=torch.bool, device=device)
        if not is_closed:
            drop_m[0, -1] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_prob = float(torch.sigmoid(thinker.heads.yield_logits(phys_h, a_so_far, drop_hidden_mask=drop_m)[0, -1]).item())

        currently_speaking = (active_turn_start_frame is not None) or (f * FRAME_SAMPLES_OUT < active_play_end_sample)
        yield_consumed = False

        if currently_speaking and not consumed and y_prob >= yield_threshold:
            events.append({"type": "YIELD_BARGE_IN", "frame": f, "sec": round(f * 0.08, 2), "yield_prob": round(y_prob, 4)})
            if active_turn_start_frame is not None and active_turn_toks:
                commit_spoken_turn(active_turn_start_frame, active_turn_toks, end_cut_frame=f)
                active_turn_start_frame = None
                active_turn_toks = []
            elif f * FRAME_SAMPLES_OUT < active_play_end_sample:
                # Truncate already-synthesized right channel cleanly at frame f!
                cut_s = f * FRAME_SAMPLES_OUT
                fade = min(cut_s, int(0.015 * SR_OUT))
                if fade > 0:
                    right[cut_s - fade : cut_s] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                right[cut_s:active_play_end_sample] = 0.0
                active_play_end_sample = cut_s
            yield_consumed = True
            prev_tok = PAD_TOKEN_ID
            is_open = False
            continue

        if consumed:
            nxt = PAD_TOKEN_ID

        prev_tok = nxt
        if nxt == PAD_TOKEN_ID:
            continue

        if nxt == IM_START_ID:
            if active_turn_start_frame is not None and active_turn_toks:
                commit_spoken_turn(active_turn_start_frame, active_turn_toks)
            is_open = True
            active_turn_start_frame = f
            active_turn_toks = [nxt]
            # Zero-time header burst (<|im_start|>assistant\n<think></think>...)
            for _ in range(8):
                in_toks.append(prev_tok)
                closeds.append(False)
                yield_ins.append(False)
                users.append(torch.zeros((thinker.hidden_size,), dtype=dtype, device=device))
                in_t = torch.tensor([in_toks], dtype=torch.long, device=device)
                cl_t = torch.tensor([closeds], dtype=torch.bool, device=device)
                yi_t = torch.tensor([yield_ins], dtype=torch.bool, device=device)
                us_t = torch.stack(users, dim=0).unsqueeze(0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    txt_emb = emb_layer(in_t).to(dtype)
                    if yi_t.any():
                        yv = thinker.heads.control_embedding.weight[YIELD_SLOT].to(dtype).view(1, 1, -1)
                        txt_emb = torch.where(yi_t.unsqueeze(-1), yv, txt_emb)
                    fused, _ = thinker.heads.fusion(txt_emb, us_t, cl_t)
                    out = thinker.forward_with_embeds(fused, in_t)
                bnxt = int(out.logits[0, -1].argmax().item())
                prev_tok = bnxt
                active_turn_toks.append(bnxt)
                if bnxt in (IM_END_ID, PAD_TOKEN_ID) or (len(active_turn_toks) >= 6 and bnxt not in (248068, 248069, 198)):
                    break
        elif nxt == TOOL_CALL_ID:
            active_turn_toks.append(nxt)
            # Gear-2 silent unthrottled <tool_call>...</tool_call> burst
            for _ in range(96):
                in_toks.append(prev_tok)
                closeds.append(False)
                yield_ins.append(False)
                users.append(torch.zeros((thinker.hidden_size,), dtype=dtype, device=device))
                in_t = torch.tensor([in_toks], dtype=torch.long, device=device)
                cl_t = torch.tensor([closeds], dtype=torch.bool, device=device)
                yi_t = torch.tensor([yield_ins], dtype=torch.bool, device=device)
                us_t = torch.stack(users, dim=0).unsqueeze(0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    txt_emb = emb_layer(in_t).to(dtype)
                    if yi_t.any():
                        yv = thinker.heads.control_embedding.weight[YIELD_SLOT].to(dtype).view(1, 1, -1)
                        txt_emb = torch.where(yi_t.unsqueeze(-1), yv, txt_emb)
                    fused, _ = thinker.heads.fusion(txt_emb, us_t, cl_t)
                    out = thinker.forward_with_embeds(fused, in_t)
                bnxt = int(out.logits[0, -1].argmax().item())
                prev_tok = bnxt
                active_turn_toks.append(bnxt)
                if bnxt in (tool_end_id, IM_END_ID, PAD_TOKEN_ID):
                    break
            if prev_tok == IM_END_ID:
                commit_spoken_turn(active_turn_start_frame or f, active_turn_toks)
                active_turn_start_frame = None
                active_turn_toks = []
        else:
            if active_turn_start_frame is None:
                active_turn_start_frame = f
            active_turn_toks.append(nxt)
            if nxt == IM_END_ID:
                commit_spoken_turn(active_turn_start_frame, active_turn_toks)
                active_turn_start_frame = None
                active_turn_toks = []

    if active_turn_start_frame is not None and active_turn_toks:
        commit_spoken_turn(active_turn_start_frame, active_turn_toks)

    trim_len = min(total_samples, max(len(user_48k), active_play_end_sample) + SR_OUT // 2)
    stereo = np.stack([left[:trim_len], right[:trim_len]], axis=-1)
    meta = {
        "session_id": item["id"],
        "duration_sec": round(trim_len / SR_OUT, 2),
        "gt_turn_starts": gt_starts,
        "gt_yield_frames": gt_yields,
        "events": events,
    }
    return stereo, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dots-path", default="/tmp/amphionlive_talker")
    ap.add_argument("--amphion-dir", default="/tmp/AmphionLive/model_serving")
    ap.add_argument("--dots-src", default="/tmp/dots.tts/src")
    ap.add_argument("--data-dir", default="/workspace/data/emilia_compact")
    ap.add_argument("--libri-dir", default="/workspace/data/librispeech")
    ap.add_argument("--out-dir", default="/tmp/plato_demos")
    args = ap.parse_args()

    sys.path.insert(0, args.amphion_dir)
    sys.path.insert(0, args.dots_src)
    os.environ["FLEXISLM_DOTS_SRC"] = args.dots_src
    from amphionlive1.model import load_dots

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    print("=== Loading Nemotron + Plato-v3-Duplex Thinker (step_03500) + AmphionLive-1.0-Talker ===", flush=True)
    enc = NemotronStreamingEncoder(args.encoder).to(device)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    thinker = Qwen4DuplexThinker(
        args.model,
        encoder_dim=enc.dim,
        enable_lora=True,
        enable_duplex_heads=True,
        gradient_checkpointing=False,
    ).to(device)
    thinker.offload_frozen_ple_to_cpu()
    thinker.load_adapters(args.ckpt, is_trainable=False)
    thinker.eval()

    dots = load_dots(args.dots_path, device).eval()
    dots.set_optimize(False, max_sequence_length=512)
    dots.core.to(dtype=torch.bfloat16)

    voices_dir = Path(args.amphion_dir) / "voices"
    ryan_ref = load_ref_48k(voices_dir / "ryan_ref_16k.wav", device)
    serena_ref = load_ref_48k(voices_dir / "serena_en_ref_16k.wav", device)

    summary = {}

    # DEMO 1: validation/qa session WITH an actual barge-in interruption (yield_label == 1.0 before frame 300)
    qa_shards = download_en_val_shards(args.data_dir, "qa", max_en_shards=3)
    qa_item = None
    for it in EmiliaDuplexDataset(qa_shards, shuffle=False):
        y_frs = [fr for k, fr, yl in zip(it["kinds"], it["frames"], it["yield_lbl"]) if k == "frame" and yl == 1.0 and 50 <= fr <= 260]
        if y_frs:
            qa_item = it
            break
    assert qa_item is not None, "No barge-in qa session found"
    print(f"\n=== DEMO 1: QA + Barge-In (session={qa_item['id']}) ===", flush=True)
    st1, m1 = run_duplex_audio_session(qa_item, thinker, enc, dots, ryan_ref, tok, device, max_frames=340)
    sf.write(out / "demo1_qa_bargein_stereo.wav", st1, SR_OUT, subtype="PCM_16")
    summary["demo1_qa_bargein"] = m1
    print(json.dumps(m1, indent=2), flush=True)

    # DEMO 2: validation/delegation session WITH <tool_call>
    del_shards = download_en_val_shards(args.data_dir, "delegation", max_en_shards=3)
    del_item = None
    for it in EmiliaDuplexDataset(del_shards, shuffle=False):
        if TOOL_CALL_ID in it["token_ids"]:
            del_item = it
            break
    assert del_item is not None, "No tool_call delegation session found"
    print(f"\n=== DEMO 2: Delegation + Silent <tool_call> (session={del_item['id']}) ===", flush=True)
    st2, m2 = run_duplex_audio_session(del_item, thinker, enc, dots, serena_ref, tok, device, max_frames=320)
    sf.write(out / "demo2_delegation_toolcall_stereo.wav", st2, SR_OUT, subtype="PCM_16")
    summary["demo2_delegation_toolcall"] = m2
    print(json.dumps(m2, indent=2), flush=True)

    # DEMO 3: Zero-Shot CAM++ Voice Cloning from an unseen 6-second real-human LibriSpeech clip!
    print("\n=== DEMO 3: Zero-Shot CAM++ Voice Cloning (Unseen Real Human -> Plato Reply) ===", flush=True)
    libri_sh = download_librispeech_shards(args.libri_dir, splits=("test.clean",), max_shards_per_split=1)
    ref_wave = None
    for it in LibriSpeechASRDataset(libri_sh, tok, shuffle=False):
        dur = len(it["wave"]) / SR_IN
        if 5.0 <= dur <= 9.0:
            ref_wave = it["wave"].numpy()
            break
    assert ref_wave is not None
    ref_path = out / "demo3_voiceclone_ref_6s.wav"
    sf.write(ref_path, ref_wave, SR_IN, subtype="PCM_16")
    cloned_ref_48k = load_ref_48k(ref_path, device)
    sample_reply = (
        "Hey Cliff! Plato full duplex is officially alive. "
        "You are hearing my voice cloned zero-shot from a six second reference clip, "
        "and if you interrupt me mid-sentence, I'll stop immediately and listen."
    )
    cloned_pcm = synth_48k(dots, cloned_ref_48k, sample_reply, seed=777)
    sf.write(out / "demo3_voiceclone_plato_reply.wav", cloned_pcm, SR_OUT, subtype="PCM_16")
    summary["demo3_voiceclone"] = {
        "ref_clip_sec": round(len(ref_wave) / SR_IN, 2),
        "cloned_reply_sec": round(len(cloned_pcm) / SR_OUT, 2),
        "spoken_text": sample_reply,
    }
    print(json.dumps(summary["demo3_voiceclone"], indent=2), flush=True)

    (out / "demo_transcripts.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ALL 3 AUDIO DEMOS COMPLETE -> /tmp/plato_demos ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
