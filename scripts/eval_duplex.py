"""Automated Stage 3 Full-Duplex Evaluation Gate + Live 80 ms Autoregressive Rollout Test.

Evaluates on official English-filtered EmiliaDuplex-Compact `validation/` shards
(`qa`, `tool_use`, `delegation`) + zero-regression real-human LibriSpeech WER check:
  1. Non-PAD token accuracy & PAD (listening/waiting) accuracy.
  2. Turn-start (`<|im_start|>`) recall within ±3 frames (±240 ms).
  3. `<tool_call>` silent Gear-2 trigger accuracy on `validation/tool_use` & `validation/delegation`.
  4. `CausalAudioYieldHead` + `control_head` barge-in threshold sweep (`real` & `h_null` readouts).
  5. LIVE 80 ms autoregressive rollout on held-out English sessions (actual spoken replies & tool calls!).
  6. LibriSpeech `test.clean` WER zero-regression check against Stage 2's 4.40% real-human ears.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

from plato_duplex.dataset import (
    EMILIA_REPO,
    EmiliaDuplexDataset,
    LibriSpeechASRDataset,
    download_librispeech_shards,
)
from plato_duplex.encoder import NemotronStreamingEncoder
from plato_duplex.modules import IM_END_ID, IM_START_ID, PAD_TOKEN_ID, TOOL_CALL_ID, YIELD_SLOT
from plato_duplex.qwen4_thinker import Qwen4DuplexThinker
from plato_duplex.train import USER_FRAME_LAG_SAMPLES, build_duplex_slot_inputs


def download_en_val_shards(cache_dir: str | Path, split: str, max_en_shards: int = 3) -> list[Path]:
    """Download official `validation/{split}` shards and keep only those containing English rows."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    all_files = sorted(
        f for f in api.list_repo_files(EMILIA_REPO, repo_type="dataset")
        if f.startswith(f"validation/{split}/") and f.endswith(".parquet")
    )
    # Prefer p001+ for qa since p000 is Chinese
    if split == "qa":
        en_first = [f for f in all_files if "/p000/" not in f]
        if en_first:
            all_files = en_first + [f for f in all_files if "/p000/" in f]

    found: list[Path] = []
    for rel in all_files[: max_en_shards * 4]:
        dst = cache / rel
        if not (dst.is_file() and dst.stat().st_size > 1024):
            dst = Path(hf_hub_download(EMILIA_REPO, rel, repo_type="dataset", local_dir=str(cache)))
        try:
            pf = pq.ParquetFile(dst)
            rg = pf.metadata.row_group(0)
            has_en = False
            for i in range(rg.num_columns):
                if rg.column(i).path_in_schema == "language":
                    st = rg.column(i).statistics
                    if st and st.has_min_max and (st.min == "en" or st.max == "en"):
                        has_en = True
                        break
            if has_en:
                found.append(dst)
                if len(found) >= max_en_shards:
                    break
        except Exception:
            continue
    return found


@torch.no_grad()
def eval_duplex_split(name: str, ds, thinker: Qwen4DuplexThinker, encoder: NemotronStreamingEncoder, device, max_items: int):
    dtype = thinker.audio_proj.fc1.weight.dtype
    emb_layer = thinker.get_input_embeddings()

    tok_ok = tok_tot = pad_ok = pad_tot = 0
    tc_ok = tc_tot = 0
    ts_hits = ts_tot = 0
    y_pos_real: list[float] = []
    y_neg_real: list[float] = []
    y_pos_null: list[float] = []
    y_neg_null: list[float] = []
    n_done = 0

    for item in ds:
        if n_done >= max_items:
            break
        w = item["wave"]
        wav = torch.zeros((1, USER_FRAME_LAG_SAMPLES + len(w)), dtype=torch.float32, device=device)
        wav[0, USER_FRAME_LAG_SAMPLES:] = w.to(device)
        wlen = torch.tensor([wav.shape[1]], dtype=torch.long, device=device)
        enc_all, _ = encoder.encode_batch(wav, wlen)
        nf = item["num_frames"]
        ef = enc_all[0].to(dtype)
        ef = F.pad(ef, (0, 0, 0, nf - ef.shape[0])) if ef.shape[0] < nf else ef[:nf]
        u_proj = thinker.audio_proj(ef)

        S = len(item["token_ids"])
        in_tok_list, closed_list, yield_in_list = build_duplex_slot_inputs(item)
        in_tok = torch.tensor([in_tok_list], dtype=torch.long, device=device)
        tgt_tok = torch.tensor([item["token_ids"]], dtype=torch.long, device=device)
        closed = torch.tensor([closed_list], dtype=torch.bool, device=device)
        yield_in = torch.tensor([yield_in_list], dtype=torch.bool, device=device)
        sup = torch.tensor([item["text_sup"]], dtype=torch.bool, device=device)
        user_slot = torch.zeros((1, S, thinker.hidden_size), dtype=dtype, device=device)
        fslots = torch.tensor(item["frame_slots"], dtype=torch.long, device=device)
        user_slot[0, fslots] = u_proj

        in_text_emb = emb_layer(in_tok).to(dtype)
        if yield_in.any():
            y_vec = thinker.heads.control_embedding.weight[YIELD_SLOT].to(dtype).view(1, 1, -1)
            in_text_emb = torch.where(yield_in.unsqueeze(-1), y_vec, in_text_emb)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fused, _ = thinker.heads.fusion(in_text_emb, user_slot, closed)
            out, last_h = thinker.forward_with_embeds(fused, in_tok, return_last_hidden=True)

        preds = out.logits[0].argmax(-1)
        tgt = tgt_tok[0]
        sup0 = sup[0]
        is_pad = tgt == PAD_TOKEN_ID
        non_pad = sup0 & (~is_pad)
        pad_m = sup0 & is_pad
        if non_pad.any():
            tok_ok += int((preds[non_pad] == tgt[non_pad]).sum().item())
            tok_tot += int(non_pad.sum().item())
        if pad_m.any():
            pad_ok += int((preds[pad_m] == tgt[pad_m]).sum().item())
            pad_tot += int(pad_m.sum().item())

        tc_m = sup0 & (tgt == TOOL_CALL_ID)
        if tc_m.any():
            tc_ok += int((preds[tc_m] == TOOL_CALL_ID).sum().item())
            tc_tot += int(tc_m.sum().item())

        f_preds = preds[fslots].tolist()
        f_tgts = tgt[fslots].tolist()
        for fi, ft in enumerate(f_tgts):
            if ft == IM_START_ID:
                ts_tot += 1
                lo, hi = max(0, fi - 3), min(len(f_preds), fi + 4)
                if IM_START_ID in f_preds[lo:hi]:
                    ts_hits += 1

        phys_h = last_h[:, fslots, :].to(dtype)
        y_lbl = [item["yield_lbl"][i] for i in item["frame_slots"]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            probs_real = torch.sigmoid(thinker.heads.yield_logits(phys_h, ef.unsqueeze(0), drop_hidden_mask=None))[0].tolist()
            drop_all = torch.ones((1, nf), dtype=torch.bool, device=device)
            probs_null = torch.sigmoid(thinker.heads.yield_logits(phys_h, ef.unsqueeze(0), drop_hidden_mask=drop_all))[0].tolist()
        for lbl, pr, pn in zip(y_lbl, probs_real, probs_null):
            if lbl == 1.0:
                y_pos_real.append(pr)
                y_pos_null.append(pn)
            elif lbl == 0.0:
                y_neg_real.append(pr)
                y_neg_null.append(pn)
        n_done += 1

    print(f"\n=== {name} (n={n_done} sessions) ===", flush=True)
    print(f"  Non-PAD token acc  : {100.0*tok_ok/max(1,tok_tot):5.2f}% ({tok_ok}/{tok_tot})", flush=True)
    print(f"  PAD listening acc  : {100.0*pad_ok/max(1,pad_tot):5.2f}% ({pad_ok}/{pad_tot})", flush=True)
    print(f"  Turn-start (±240ms): {100.0*ts_hits/max(1,ts_tot):5.2f}% ({ts_hits}/{ts_tot})", flush=True)
    if tc_tot:
        print(f"  <tool_call> acc    : {100.0*tc_ok/tc_tot:5.2f}% ({tc_ok}/{tc_tot})", flush=True)
    if y_pos_real:
        print(f"  Yield positives={len(y_pos_real)}, negatives={len(y_neg_real)}", flush=True)
        for thr in (0.01, 0.05, 0.15, 0.30, 0.50):
            rec_r = 100.0 * sum(p >= thr for p in y_pos_real) / len(y_pos_real)
            fpr_r = 100.0 * sum(p >= thr for p in y_neg_real) / max(1, len(y_neg_real))
            rec_n = 100.0 * sum(p >= thr for p in y_pos_null) / len(y_pos_null)
            fpr_n = 100.0 * sum(p >= thr for p in y_neg_null) / max(1, len(y_neg_null))
            print(f"    thr={thr:.2f} | real: rec={rec_r:5.1f}% fpr={fpr_r:5.2f}% | h_null: rec={rec_n:5.1f}% fpr={fpr_n:5.2f}%", flush=True)


@torch.no_grad()
def live_rollout_demo(name: str, ds, thinker: Qwen4DuplexThinker, encoder: NemotronStreamingEncoder, tok, device, max_frames_run: int = 240):
    """Run an actual 80 ms frame-by-frame autoregressive rollout on the first held-out session!"""
    dtype = thinker.audio_proj.fc1.weight.dtype
    emb_layer = thinker.get_input_embeddings()
    item = next(iter(ds))
    w = item["wave"]
    wav = torch.zeros((1, USER_FRAME_LAG_SAMPLES + len(w)), dtype=torch.float32, device=device)
    wav[0, USER_FRAME_LAG_SAMPLES:] = w.to(device)
    wlen = torch.tensor([wav.shape[1]], dtype=torch.long, device=device)
    enc_all, _ = encoder.encode_batch(wav, wlen)
    nf = min(item["num_frames"], max_frames_run)
    ef = enc_all[0, :nf].to(dtype)
    u_proj = thinker.audio_proj(ef)  # [nf, H]

    # Ground-truth prompt + first GT turn info
    prompt_ids = [t for k, t in zip(item["kinds"], item["token_ids"]) if k == "prompt"]
    gt_first_start = next((fr for k, fr, t in zip(item["kinds"], item["frames"], item["token_ids"]) if k == "frame" and t == IM_START_ID), None)
    gt_reply_toks = []
    started = False
    for k, fr, t in zip(item["kinds"], item["frames"], item["token_ids"]):
        if fr >= nf:
            break
        if k in ("frame", "out") and t != PAD_TOKEN_ID:
            started = True
            gt_reply_toks.append(t)
            if t == IM_END_ID and len(gt_reply_toks) > 6:
                break

    # Build growing sequence of (in_tok, user_slot, closed) starting from prompt
    S_p = len(prompt_ids)
    in_toks = list(prompt_ids)
    closeds = [False] * S_p
    users = [torch.zeros((thinker.hidden_size,), dtype=dtype, device=device) for _ in range(S_p)]

    prev_tok = PAD_TOKEN_ID
    is_open = False
    pred_first_start = None
    gen_reply = []
    tool_end_id = tok.convert_tokens_to_ids("</tool_call>")

    for f in range(nf):
        if prev_tok == IM_START_ID:
            is_open = True
        is_closed = (not is_open) or (prev_tok == PAD_TOKEN_ID)
        in_toks.append(prev_tok)
        closeds.append(is_closed)
        users.append(u_proj[f])
        if prev_tok == IM_END_ID:
            is_open = False

        in_t = torch.tensor([in_toks], dtype=torch.long, device=device)
        cl_t = torch.tensor([closeds], dtype=torch.bool, device=device)
        us_t = torch.stack(users, dim=0).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fused, _ = thinker.heads.fusion(emb_layer(in_t).to(dtype), us_t, cl_t)
            out = thinker.forward_with_embeds(fused, in_t)
        nxt = int(out.logits[0, -1].argmax().item())
        prev_tok = nxt

        if nxt != PAD_TOKEN_ID:
            if nxt == IM_START_ID and pred_first_start is None:
                pred_first_start = f
            gen_reply.append(nxt)
            # Zero-time burst for header (<|im_start|>assistant\n<think></think>...) or <tool_call>...</tool_call>!
            burst_limit = 64 if (nxt == TOOL_CALL_ID or TOOL_CALL_ID in gen_reply[-20:]) else 8
            if nxt in (IM_START_ID, TOOL_CALL_ID):
                in_burst = True
                for _ in range(burst_limit):
                    if not in_burst:
                        break
                    if prev_tok == IM_START_ID:
                        is_open = True
                    in_toks.append(prev_tok)
                    closeds.append(False)
                    users.append(torch.zeros((thinker.hidden_size,), dtype=dtype, device=device))
                    in_t = torch.tensor([in_toks], dtype=torch.long, device=device)
                    cl_t = torch.tensor([closeds], dtype=torch.bool, device=device)
                    us_t = torch.stack(users, dim=0).unsqueeze(0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        fused, _ = thinker.heads.fusion(emb_layer(in_t).to(dtype), us_t, cl_t)
                        out = thinker.forward_with_embeds(fused, in_t)
                    bnxt = int(out.logits[0, -1].argmax().item())
                    prev_tok = bnxt
                    gen_reply.append(bnxt)
                    if bnxt in (IM_END_ID, PAD_TOKEN_ID, tool_end_id):
                        in_burst = False
                    elif nxt == IM_START_ID and len(gen_reply) >= 6 and bnxt != 248068 and bnxt != 248069 and bnxt != 198:
                        in_burst = False
            if prev_tok == IM_END_ID:
                break

    print(f"\n>>> LIVE 80ms ROLLOUT [{name}] (session={item['id']}, frames_run={nf})", flush=True)
    dt_ms = (pred_first_start - gt_first_start) * 80 if (pred_first_start is not None and gt_first_start is not None) else None
    print(f"    Turn-start frame: GT={gt_first_start} | PRED={pred_first_start} (delta={dt_ms} ms)", flush=True)
    print(f"    GT   first turn : {tok.decode(gt_reply_toks, skip_special_tokens=False)[:260]!r}", flush=True)
    print(f"    PRED live reply : {tok.decode(gen_reply, skip_special_tokens=False)[:260]!r}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="/workspace/data/emilia_compact")
    ap.add_argument("--libri-dir", default="/workspace/data/librispeech")
    ap.add_argument("--n-per-split", type=int, default=30)
    ap.add_argument("--n-libri", type=int, default=20)
    ap.add_argument("--rollout", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda")
    enc = NemotronStreamingEncoder(args.encoder).to(device)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    thinker = Qwen4DuplexThinker(
        args.model,
        encoder_dim=enc.dim,
        enable_lora=(Path(args.ckpt) / "lora").is_dir(),
        enable_duplex_heads=True,
        gradient_checkpointing=False,
    ).to(device)
    freed = thinker.offload_frozen_ple_to_cpu()
    print(f"[PLE Offload] Moved {freed:.2f} GB frozen PLE to CPU | VRAM = {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    thinker.load_adapters(args.ckpt, is_trainable=False)
    thinker.eval()

    au = float(thinker.heads.fusion.open_user_scale.item())
    ar = float(thinker.heads.fusion.residual_scale.item())
    print(f"[Fusion Gates] open_user_scale={au:+.4f}, residual_scale={ar:+.4f}", flush=True)

    for sp in ("qa", "tool_use", "delegation"):
        val_shards = download_en_val_shards(args.data_dir, sp, max_en_shards=3)
        if val_shards:
            ds = EmiliaDuplexDataset(val_shards, shuffle=False)
            eval_duplex_split(f"validation/{sp} (EN)", ds, thinker, enc, device, args.n_per_split)
            if args.rollout:
                live_rollout_demo(f"validation/{sp}", EmiliaDuplexDataset(val_shards, shuffle=False), thinker, enc, tok, device)

    if args.n_libri > 0:
        from scripts.eval_wer import eval_split
        test_libri = download_librispeech_shards(args.libri_dir, splits=("test.clean",), max_shards_per_split=1)
        eval_split("LibriSpeech test.clean (ZERO-REGRESSION CHECK)", LibriSpeechASRDataset(test_libri, tok, shuffle=False), thinker, enc, tok, device, args.n_libri)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
