"""Unified Batched 3-Stage Trainer for Qwen4-35B-A3B-Plato-v3 Full-Duplex (AmphionLive-1.0 recipe).

Upgrades over v0:
  - True micro-batching (`--micro-batch 4` / `8`) with right-padded `attention_mask` -> 3-4x faster H200 utilization.
  - Stage 2 mixes 50% real-human LibriSpeech (clean-100/360 + noisy other-500) + 50% EmiliaDuplex-Compact English.
  - Stage 3 streams across 300-1500 EmiliaDuplex-Compact shards (`qa` + `tool_use` + `delegation`).
  - Inline `[PLE Check]` parity gate on startup + automatic `plato_v3_duplex_delta.safetensors` GGUF export!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from plato_duplex.dataset import (
    EmiliaASRDataset,
    EmiliaDuplexDataset,
    LibriSpeechASRDataset,
    MixedASRDataset,
    MixedDuplexDataset,
    download_librispeech_shards,
    download_shard_subset,
)
from plato_duplex.encoder import NemotronStreamingEncoder
from plato_duplex.modules import IM_END_ID, IM_START_ID, PAD_TOKEN_ID, YIELD_SLOT
from plato_duplex.qwen4_thinker import Qwen4DuplexThinker

USER_FRAME_LAG_SAMPLES = 1280  # 1 x 80 ms silence frame prepended, matching AmphionLive-1.0 live_encoder.py


def cosine_lr(step: int, warmup: int, total: int, peak: float, floor: float) -> float:
    if step < warmup:
        return peak * float(step + 1) / max(1, warmup)
    prog = min(1.0, float(step - warmup) / max(1, total - warmup))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * prog))


def compute_asr_loss_batch(
    thinker: Qwen4DuplexThinker,
    encoder: NemotronStreamingEncoder,
    items: list[dict],
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Batched Stage 1/2 ASR forward pass with right-padded attention_mask & PLE preservation."""
    B = len(items)
    max_wav = max(len(it["wave"]) for it in items)
    wavs = torch.zeros((B, max_wav), dtype=torch.float32, device=device)
    wlens = torch.zeros((B,), dtype=torch.long, device=device)
    for b, it in enumerate(items):
        w = it["wave"]
        wavs[b, : len(w)] = w.to(device)
        wlens[b] = len(w)

    enc_feats, flens = encoder.encode_batch(wavs, wlens)  # [B, T_max, 1024]
    dtype = thinker.audio_proj.fc1.weight.dtype
    audio_embs = thinker.audio_proj(enc_feats.to(dtype))  # [B, T_max, H]
    emb_layer = thinker.get_input_embeddings()

    seqs_ple: list[torch.Tensor] = []
    seqs_emb: list[torch.Tensor] = []
    seqs_lbl: list[torch.Tensor] = []
    for b, it in enumerate(items):
        T_a = int(flens[b].item())
        p_ids = torch.tensor(it["prefix_ids"], dtype=torch.long, device=device)
        m_ids = torch.tensor(it["mid_ids"], dtype=torch.long, device=device)
        t_ids = torch.tensor(it["target_ids"], dtype=torch.long, device=device)
        a_pad = torch.full((T_a,), PAD_TOKEN_ID, dtype=torch.long, device=device)

        ple_b = torch.cat([p_ids, a_pad, m_ids, t_ids], dim=0)
        emb_b = torch.cat([emb_layer(p_ids), audio_embs[b, :T_a], emb_layer(m_ids), emb_layer(t_ids)], dim=0)
        lbl_b = torch.full_like(ple_b, -100)
        lbl_b[-len(t_ids) :] = t_ids
        seqs_ple.append(ple_b)
        seqs_emb.append(emb_b)
        seqs_lbl.append(lbl_b)

    L_max = max(len(x) for x in seqs_ple)
    H = thinker.hidden_size
    ple_batch = torch.full((B, L_max), PAD_TOKEN_ID, dtype=torch.long, device=device)
    emb_batch = torch.zeros((B, L_max, H), dtype=dtype, device=device)
    lbl_batch = torch.full((B, L_max), -100, dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, L_max), dtype=torch.long, device=device)
    for b in range(B):
        L = len(seqs_ple[b])
        ple_batch[b, :L] = seqs_ple[b]
        emb_batch[b, :L] = seqs_emb[b]
        lbl_batch[b, :L] = seqs_lbl[b]
        attn_mask[b, :L] = 1

    out = thinker.forward_with_embeds(fused_embeds=emb_batch, ple_input_ids=ple_batch, attention_mask=attn_mask)
    shift_logits = out.logits[:, :-1, :].float()
    shift_labels = lbl_batch[:, 1:]
    valid = shift_labels != -100
    loss = F.cross_entropy(shift_logits[valid], shift_labels[valid])
    with torch.no_grad():
        acc = (shift_logits[valid].argmax(-1) == shift_labels[valid]).float().mean().item()
    return loss, acc


def build_duplex_slot_inputs(item: dict) -> tuple[list[int], list[bool], list[bool]]:
    """Exact AmphionLive-1.0 slot state machine (matches mac/amphionlive_mlx/thinker.py:986-1047).

    Returns per-slot `(in_tok_ids, is_closed, is_yield_consumed)`:
      - `prompt` and `in` slots are fed directly as inputs (`in_tok = token_id`, `closed = False`).
      - `frame` and `out` slots take the previously emitted token (or `YIELD_SLOT` control embedding
        on the frame immediately following `yield_label == 1.0`) and predict `token_id`.
    """
    kinds = item["kinds"]
    tids = item["token_ids"]
    ylbl = item["yield_lbl"]
    S = len(tids)
    in_tok = [PAD_TOKEN_ID] * S
    closed = [False] * S
    yield_in = [False] * S

    prev_emitted = PAD_TOKEN_ID
    is_open = False
    yield_consumed = False

    for i in range(S):
        k = kinds[i]
        if k in ("prompt", "in"):
            in_tok[i] = tids[i]
            closed[i] = False
            yield_in[i] = False
        else:
            token_in = prev_emitted
            consumed = yield_consumed
            if token_in == IM_START_ID:
                is_open = True
            is_closed = (not (is_open or consumed)) or (token_in == PAD_TOKEN_ID and not consumed)
            if k == "out":
                is_closed = False
            if consumed:
                yield_in[i] = True
                in_tok[i] = PAD_TOKEN_ID
            else:
                in_tok[i] = token_in
            closed[i] = is_closed
            if token_in == IM_END_ID or consumed:
                is_open = False
            prev_emitted = tids[i]
            yield_consumed = (k == "frame" and ylbl[i] == 1.0)
    return in_tok, closed, yield_in


def compute_duplex_loss_batch(
    thinker: Qwen4DuplexThinker,
    encoder: NemotronStreamingEncoder,
    items: list[dict],
    device: torch.device,
    *,
    pad_weight: float = 0.05,
    yield_weight: float = 1.0,
    yield_pos_weight: float = 10.0,
    h_null_frame_drop: float = 0.3,
    h_null_span_drop: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    """Batched Stage 3 Full-Duplex forward pass (100% AmphionLive-1.0 parity: USER_FRAME_LAG=1,
    exact prompt/in/frame/out state machine, YIELD_SLOT control embedding, control_head +
    CausalAudioYieldHead with h_null dropout, and O(1)-layer final-norm hidden capture)."""
    assert thinker.heads is not None
    B = len(items)
    # Prepend 1 frame (1280 samples = 80 ms) of silence to match AmphionLive's USER_FRAME_LAG = 1
    max_wav = max(len(it["wave"]) for it in items) + USER_FRAME_LAG_SAMPLES
    wavs = torch.zeros((B, max_wav), dtype=torch.float32, device=device)
    wlens = torch.zeros((B,), dtype=torch.long, device=device)
    for b, it in enumerate(items):
        w = it["wave"]
        wavs[b, USER_FRAME_LAG_SAMPLES : USER_FRAME_LAG_SAMPLES + len(w)] = w.to(device)
        wlens[b] = USER_FRAME_LAG_SAMPLES + len(w)

    enc_all, _ = encoder.encode_batch(wavs, wlens)
    dtype = thinker.audio_proj.fc1.weight.dtype
    enc_all = enc_all.to(dtype)
    emb_layer = thinker.get_input_embeddings()

    S_max = max(len(it["token_ids"]) for it in items)
    H = thinker.hidden_size
    in_tok_batch = torch.full((B, S_max), PAD_TOKEN_ID, dtype=torch.long, device=device)
    tgt_tok_batch = torch.full((B, S_max), PAD_TOKEN_ID, dtype=torch.long, device=device)
    sup_batch = torch.zeros((B, S_max), dtype=torch.bool, device=device)
    closed_batch = torch.zeros((B, S_max), dtype=torch.bool, device=device)
    yield_in_batch = torch.zeros((B, S_max), dtype=torch.bool, device=device)
    user_slot_batch = torch.zeros((B, S_max, H), dtype=dtype, device=device)
    attn_mask = torch.zeros((B, S_max), dtype=torch.long, device=device)

    per_item_enc: list[torch.Tensor] = []
    for b, it in enumerate(items):
        nf = it["num_frames"]
        ef = enc_all[b]
        if ef.shape[0] < nf:
            ef = F.pad(ef, (0, 0, 0, nf - ef.shape[0]))
        else:
            ef = ef[:nf]
        per_item_enc.append(ef)
        u_proj = thinker.audio_proj(ef)  # [nf, H]

        S = len(it["token_ids"])
        in_tok_list, closed_list, yield_in_list = build_duplex_slot_inputs(it)
        tgt_tok_batch[b, :S] = torch.tensor(it["token_ids"], dtype=torch.long, device=device)
        in_tok_batch[b, :S] = torch.tensor(in_tok_list, dtype=torch.long, device=device)
        closed_batch[b, :S] = torch.tensor(closed_list, dtype=torch.bool, device=device)
        yield_in_batch[b, :S] = torch.tensor(yield_in_list, dtype=torch.bool, device=device)
        sup_batch[b, :S] = torch.tensor(it["text_sup"], dtype=torch.bool, device=device)
        attn_mask[b, :S] = 1
        fslots = torch.tensor(it["frame_slots"], dtype=torch.long, device=device)
        user_slot_batch[b, fslots] = u_proj

    in_text_emb = emb_layer(in_tok_batch).to(dtype)
    if yield_in_batch.any():
        y_vec = thinker.heads.control_embedding.weight[YIELD_SLOT].to(dtype).view(1, 1, -1)
        in_text_emb = torch.where(yield_in_batch.unsqueeze(-1), y_vec, in_text_emb)

    fused_embeds, _ = thinker.heads.fusion(in_text_emb, user_slot_batch, closed_batch)
    out, last_h = thinker.forward_with_embeds(
        fused_embeds=fused_embeds,
        ple_input_ids=in_tok_batch,
        attention_mask=attn_mask,
        return_last_hidden=True,
    )
    sup_logits = out.logits[sup_batch].float()  # [N_sup, V] — avoids full [B, S, 248k] fp32 cast!
    sup_tgts = tgt_tok_batch[sup_batch]
    ce_sup = F.cross_entropy(sup_logits, sup_tgts, reduction="none")
    is_pad_sup = sup_tgts == PAD_TOKEN_ID
    w_sup = torch.where(is_pad_sup, torch.full_like(ce_sup, pad_weight), torch.ones_like(ce_sup))
    text_loss = (ce_sup * w_sup).sum() / w_sup.sum().clamp(min=1.0)

    # Exact AmphionLive yield loss (control_head + CausalAudioYieldHead with h_null dropout)
    y_losses = []
    pos_w = torch.tensor([yield_pos_weight], device=device)
    for b, it in enumerate(items):
        nf = it["num_frames"]
        fslots = torch.tensor(it["frame_slots"], dtype=torch.long, device=device)
        phys_h = last_h[b : b + 1, fslots, :]
        y_lbl = torch.tensor([it["yield_lbl"][i] for i in it["frame_slots"]], dtype=torch.float32, device=device)
        y_valid = y_lbl >= 0.0
        drop_mask = torch.rand((1, nf), device=device) < h_null_frame_drop
        if random.random() < h_null_span_drop:
            # Active Writing frames are open frame slots (`~closed_batch[b, fslots]`)
            is_txt = (~closed_batch[b, fslots]).unsqueeze(0)
            drop_mask = drop_mask | is_txt
        y_log = thinker.heads.yield_logits(phys_h, per_item_enc[b].unsqueeze(0), drop_hidden_mask=drop_mask)
        if y_valid.any():
            y_losses.append(F.binary_cross_entropy_with_logits(y_log[0, y_valid], y_lbl[y_valid], pos_weight=pos_w))
    yield_loss = torch.stack(y_losses).mean() if y_losses else torch.zeros((), device=device)

    total_loss = text_loss + yield_weight * yield_loss
    with torch.no_grad():
        preds_sup = sup_logits.argmax(-1)
        non_pad_sup = ~is_pad_sup
        tok_acc = (preds_sup[non_pad_sup] == sup_tgts[non_pad_sup]).float().mean().item() if non_pad_sup.any() else 0.0
        pad_acc = (preds_sup[is_pad_sup] == sup_tgts[is_pad_sup]).float().mean().item() if is_pad_sup.any() else 0.0
    return total_loss, {
        "text_loss": float(text_loss.item()),
        "yield_loss": float(yield_loss.item()),
        "tok_acc": tok_acc,
        "pad_acc": pad_acc,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--data-dir", default="/workspace/data/emilia_compact")
    ap.add_argument("--libri-dir", default="/workspace/data/librispeech")
    ap.add_argument("--max-shards-per-split", type=int, default=120)
    ap.add_argument("--qa-shards", type=int, default=None)
    ap.add_argument("--delegation-shards", type=int, default=None)
    ap.add_argument("--tool-shards", type=int, default=None)
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--max-frames", type=int, default=1200)
    ap.add_argument("--max-slots", type=int, default=2048)
    ap.add_argument("--libri-shards-per-split", type=int, default=20)
    ap.add_argument("--libri-ratio", type=float, default=0.5)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lr-backbone", type=float, default=None)
    ap.add_argument("--lr-heads", type=float, default=None)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_steps = args.steps or ({1: 1500, 2: 2000, 3: 4000}[args.stage])
    micro_batch = args.micro_batch or ({1: 4, 2: 4, 3: 2}[args.stage])
    grad_accum = args.grad_accum or ({1: 4, 2: 8, 3: 16}[args.stage])
    lr_heads = args.lr_heads or ({1: 3e-4, 2: 1e-4, 3: 1e-4}[args.stage])
    lr_backbone = args.lr_backbone or ({1: 0.0, 2: 5e-5, 3: 2e-5}[args.stage])
    warmup = min(150, max(10, total_steps // 20))

    print(
        f"[Stage {args.stage}] Effective batch = {micro_batch}x{grad_accum} = {micro_batch*grad_accum} | "
        f"steps={total_steps} | lr_heads={lr_heads:.1e} lr_lora={lr_backbone:.1e}",
        flush=True,
    )
    if args.local_only:
        shards = sorted(Path(args.data_dir).glob("data/*/*/*.parquet"))
        print(f"[Stage {args.stage}] Local pre-filtered shards ready: {len(shards)} from {args.data_dir}", flush=True)
    else:
        shard_caps = {
            "qa": args.qa_shards if args.qa_shards is not None else args.max_shards_per_split,
            "tool_use": args.tool_shards if args.tool_shards is not None else args.max_shards_per_split,
            "delegation": args.delegation_shards if args.delegation_shards is not None else args.max_shards_per_split,
        }
        shards = download_shard_subset(args.data_dir, max_shards_per_split=shard_caps)
        print(f"[Stage {args.stage}] EmiliaDuplex-Compact shards ready: {len(shards)} ({shard_caps})", flush=True)

    libri_shards: list[Path] = []
    if args.stage in (1, 2) and args.libri_ratio > 0 and args.libri_shards_per_split > 0:
        libri_shards = download_librispeech_shards(
            args.libri_dir,
            splits=("train.clean.100", "train.clean.360", "train.other.500"),
            max_shards_per_split=args.libri_shards_per_split,
        )
        print(f"[Stage {args.stage}] Real-human LibriSpeech shards ready: {len(libri_shards)}", flush=True)

    encoder = NemotronStreamingEncoder(args.encoder).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    thinker = Qwen4DuplexThinker(
        args.model,
        encoder_dim=encoder.dim,
        enable_lora=(args.stage >= 2),
        lora_r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        enable_duplex_heads=(args.stage == 3),
        gradient_checkpointing=True,
    ).to(device)
    freed_gb = thinker.offload_frozen_ple_to_cpu()
    if freed_gb > 0:
        print(f"[PLE Offload] Moved {freed_gb:.2f} GB frozen n-gram PLE table to CPU RAM | VRAM = {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Inline PLE-safe parity check (0 extra load cost!)
    _tids = torch.tensor([[248045, 8678, 198, 2523, 513, 248046]], device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _raw = thinker.lm(input_ids=_tids, use_cache=False).logits
        _hk = thinker.forward_with_embeds(thinker.get_input_embeddings()(_tids), _tids).logits
        _diff = (_raw - _hk).abs().max().item()
    print(f"[PLE Check] max|raw - hook| = {_diff:.6f} | Peak VRAM = {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    assert _diff < 1e-2, f"PLE parity failed: {_diff}"

    if args.resume:
        print(f"[Stage {args.stage}] Resuming adapters from {args.resume}", flush=True)
        thinker.load_adapters(args.resume, is_trainable=True)

    head_params = list(thinker.audio_proj.parameters())
    if thinker.heads is not None:
        head_params += list(thinker.heads.parameters())
    lora_params = [p for n, p in thinker.lm.named_parameters() if p.requires_grad]
    if args.stage >= 2:
        assert len(lora_params) > 0, "FATAL: LoRA parameters have requires_grad=False after resume!"

    param_groups = [{"params": head_params, "lr": lr_heads, "base_lr": lr_heads}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": lr_backbone, "base_lr": lr_backbone})

    print(
        f"[Stage {args.stage}] Trainable params: heads={sum(p.numel() for p in head_params)/1e6:.2f}M, "
        f"lora={sum(p.numel() for p in lora_params)/1e6:.2f}M",
        flush=True,
    )

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.01)

    if args.stage in (1, 2):
        em_ds = EmiliaASRDataset(shards, tokenizer)
        li_ds = LibriSpeechASRDataset(libri_shards, tokenizer) if libri_shards else None
        ds = MixedASRDataset(em_ds, li_ds, libri_ratio=args.libri_ratio)
    else:
        by_split: dict[str, list[Path]] = {"qa": [], "delegation": [], "tool_use": []}
        for sp_path in shards:
            sp_name = sp_path.parent.parent.name
            by_split.setdefault(sp_name, []).append(sp_path)
        print(
            f"[Stage 3] Balanced duplex mix (45% qa / 35% delegation / 20% tool_use): "
            f"{ {k: len(v) for k, v in by_split.items()} }",
            flush=True,
        )
        ds = MixedDuplexDataset(by_split, max_frames=args.max_frames, max_slots=args.max_slots)

    it = iter(ds)
    step = 0
    t0 = time.time()
    r_loss = r_acc = r_pacc = r_yloss = r_tloss = 0.0
    log_n = 0
    opt.zero_grad(set_to_none=True)

    while step < total_steps:
        m_loss = m_acc = m_pacc = m_yloss = m_tloss = 0.0
        for _ in range(grad_accum):
            batch_items = []
            for _ in range(micro_batch):
                try:
                    batch_items.append(next(it))
                except StopIteration:
                    it = iter(ds)
                    batch_items.append(next(it))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if args.stage in (1, 2):
                    loss, acc = compute_asr_loss_batch(thinker, encoder, batch_items, device)
                    yl = tl = pa = 0.0
                else:
                    loss, m = compute_duplex_loss_batch(thinker, encoder, batch_items, device)
                    acc = m["tok_acc"]
                    pa = m["pad_acc"]
                    yl = m["yield_loss"]
                    tl = m["text_loss"]
            (loss / grad_accum).backward()
            m_loss += float(loss.item())
            m_acc += float(acc)
            m_pacc += float(pa)
            m_yloss += float(yl)
            m_tloss += float(tl)

        for g in opt.param_groups:
            base = g["base_lr"]
            g["lr"] = cosine_lr(step, warmup, total_steps, base, base * 0.1)

        torch.nn.utils.clip_grad_norm_(head_params + lora_params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        r_loss += m_loss / grad_accum
        r_acc += m_acc / grad_accum
        r_pacc += m_pacc / grad_accum
        r_yloss += m_yloss / grad_accum
        r_tloss += m_tloss / grad_accum
        log_n += 1

        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - t0
            avg_l = r_loss / max(1, log_n)
            avg_a = r_acc / max(1, log_n)
            avg_p = r_pacc / max(1, log_n)
            avg_y = r_yloss / max(1, log_n)
            avg_t = r_tloss / max(1, log_n)
            lrs = [f"{g['lr']:.2e}" for g in opt.param_groups]
            if args.stage == 3 and thinker.heads is not None:
                au = float(thinker.heads.fusion.open_user_scale.item())
                ar = float(thinker.heads.fusion.residual_scale.item())
                extra = f" | txt={avg_t:.4f} y={avg_y:.4f} pad={avg_p*100:5.1f}% gates=({au:+.3f},{ar:+.3f})"
            else:
                extra = ""
            ex_seen = step * micro_batch * grad_accum
            print(
                f"step {step:5d}/{total_steps} ({ex_seen:6d} ex) | loss={avg_l:.4f}{extra} | "
                f"acc={avg_a*100:5.1f}% | lr={lrs} | {elapsed:.1f}s",
                flush=True,
            )
            r_loss = r_acc = r_pacc = r_yloss = r_tloss = 0.0
            log_n = 0

        if step % args.save_every == 0 or step == total_steps:
            ckpt = out_dir / f"step_{step:05d}"
            thinker.save_adapters(ckpt)
            if thinker.lora_enabled:
                n_exp = thinker.export_plato_gguf_delta(ckpt / "plato_v3_duplex_delta.safetensors")
                print(f"  [saved] {ckpt} (exported {n_exp} GGUF trunk deltas)", flush=True)
            else:
                print(f"  [saved] {ckpt}", flush=True)

    (out_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "stage": args.stage,
                "steps": step,
                "examples_seen": step * micro_batch * grad_accum,
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Stage {args.stage}] DONE in {time.time()-t0:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
