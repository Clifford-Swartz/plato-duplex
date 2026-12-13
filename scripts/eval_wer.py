"""Automated Real-Human WER Gate on LibriSpeech test.clean + EmiliaDuplex held-out samples."""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer

from plato_duplex.dataset import EmiliaASRDataset, LibriSpeechASRDataset, download_librispeech_shards
from plato_duplex.encoder import NemotronStreamingEncoder
from plato_duplex.modules import IM_END_ID, PAD_TOKEN_ID
from plato_duplex.qwen4_thinker import Qwen4DuplexThinker


def _norm_words(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9'\s]", " ", s.lower()).split()


def _edit_dist(a: list[str], b: list[str]) -> int:
    dp = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, wb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if wa == wb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


@torch.no_grad()
def greedy_transcribe(thinker, encoder, tokenizer, item, device, max_new_tokens=96) -> str:
    wav = item["wave"].unsqueeze(0).to(device)
    wlen = torch.tensor([wav.shape[1]], dtype=torch.long, device=device)
    enc_feats, _ = encoder.encode_batch(wav, wlen)
    audio_emb = thinker.audio_proj(enc_feats.to(thinker.audio_proj.fc1.weight.dtype))
    emb = thinker.get_input_embeddings()
    p_ids = torch.tensor([item["prefix_ids"]], dtype=torch.long, device=device)
    m_ids = torch.tensor([item["mid_ids"]], dtype=torch.long, device=device)
    T_a = audio_emb.shape[1]
    pad_a = torch.full((1, T_a), PAD_TOKEN_ID, dtype=torch.long, device=device)
    ple_ids = torch.cat([p_ids, pad_a, m_ids], dim=1)
    fused = torch.cat([emb(p_ids), audio_emb, emb(m_ids)], dim=1)
    gen = []
    for _ in range(max_new_tokens):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = thinker.forward_with_embeds(fused, ple_ids)
        nxt = int(out.logits[0, -1].argmax().item())
        if nxt == IM_END_ID or nxt == PAD_TOKEN_ID:
            break
        gen.append(nxt)
        nt = torch.tensor([[nxt]], dtype=torch.long, device=device)
        ple_ids = torch.cat([ple_ids, nt], dim=1)
        fused = torch.cat([fused, emb(nt)], dim=1)
    return tokenizer.decode(gen, skip_special_tokens=True)


def eval_split(name: str, ds, thinker, enc, tok, device, n: int) -> float:
    tot_err = tot_ref = 0
    print(f"\n=== {name} (n={n}) ===", flush=True)
    for i, item in enumerate(ds):
        if i >= n:
            break
        gt = tok.decode(item["target_ids"][:-1], skip_special_tokens=True)
        pred = greedy_transcribe(thinker, enc, tok, item, device)
        rw, pw = _norm_words(gt), _norm_words(pred)
        err = _edit_dist(rw, pw)
        tot_err += err
        tot_ref += max(1, len(rw))
        if i < 5:
            print(f"  [{i+1}] GT  : {gt}\n      PRED: {pred}", flush=True)
    wer = 100.0 * tot_err / max(1, tot_ref)
    print(f">>> {name} WER = {wer:.2f}% ({tot_err}/{tot_ref} word errors)", flush=True)
    return wer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--libri-dir", default="/workspace/data/librispeech")
    ap.add_argument("--data-dir", default="/workspace/data/emilia_compact")
    ap.add_argument("--n-libri", type=int, default=40)
    ap.add_argument("--n-emilia", type=int, default=15)
    args = ap.parse_args()

    device = torch.device("cuda")
    enc = NemotronStreamingEncoder(args.encoder).to(device)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    thinker = Qwen4DuplexThinker(
        args.model,
        encoder_dim=enc.dim,
        enable_lora=(Path(args.ckpt) / "lora").is_dir(),
        gradient_checkpointing=False,
    ).to(device)
    thinker.load_adapters(args.ckpt)
    thinker.eval()

    test_libri = download_librispeech_shards(args.libri_dir, splits=("test.clean",), max_shards_per_split=1)
    eval_split("LibriSpeech test.clean (REAL HUMAN)", LibriSpeechASRDataset(test_libri, tok, shuffle=False), thinker, enc, tok, device, args.n_libri)

    em_shards = sorted(Path(p) for p in glob.glob(f"{args.data_dir}/data/*/*/*.parquet"))
    if em_shards:
        eval_split("EmiliaDuplex-Compact held-out", EmiliaASRDataset(em_shards[-5:], tok, shuffle=False), thinker, enc, tok, device, args.n_emilia)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
