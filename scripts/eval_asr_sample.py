"""Live sanity check: decode what Qwen4-35B-A3B-Plato-v3-Heretic HEARS from 80 ms Nemotron frames."""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import torch
from transformers import AutoTokenizer

from plato_duplex.dataset import EmiliaASRDataset
from plato_duplex.encoder import NemotronStreamingEncoder
from plato_duplex.modules import IM_END_ID, PAD_TOKEN_ID
from plato_duplex.qwen4_thinker import Qwen4DuplexThinker


@torch.no_grad()
def greedy_transcribe(
    thinker: Qwen4DuplexThinker,
    encoder: NemotronStreamingEncoder,
    tokenizer,
    item: dict,
    device: torch.device,
    max_new_tokens: int = 64,
) -> str:
    wav = item["wave"].unsqueeze(0).to(device)
    wlen = torch.tensor([wav.shape[1]], dtype=torch.long, device=device)
    enc_feats, _ = encoder.encode_batch(wav, wlen)
    audio_emb = thinker.audio_proj(enc_feats.to(thinker.audio_proj.fc1.weight.dtype))

    emb = thinker.get_input_embeddings()
    prefix_ids = torch.tensor([item["prefix_ids"]], dtype=torch.long, device=device)
    mid_ids = torch.tensor([item["mid_ids"]], dtype=torch.long, device=device)
    T_a = audio_emb.shape[1]
    pad_a = torch.full((1, T_a), PAD_TOKEN_ID, dtype=torch.long, device=device)

    ple_ids = torch.cat([prefix_ids, pad_a, mid_ids], dim=1)
    fused = torch.cat([emb(prefix_ids), audio_emb, emb(mid_ids)], dim=1)

    gen: list[int] = []
    for _ in range(max_new_tokens):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = thinker.forward_with_embeds(fused, ple_ids)
        nxt = int(out.logits[0, -1].argmax().item())
        if nxt == IM_END_ID or nxt == PAD_TOKEN_ID:
            break
        gen.append(nxt)
        nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
        ple_ids = torch.cat([ple_ids, nxt_t], dim=1)
        fused = torch.cat([fused, emb(nxt_t)], dim=1)
    return tokenizer.decode(gen, skip_special_tokens=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="/workspace/data/emilia_compact")
    ap.add_argument("--num-samples", type=int, default=5)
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

    shards = sorted(Path(p) for p in glob.glob(f"{args.data_dir}/data/*/*/*.parquet"))
    ds = EmiliaASRDataset(shards[-5:], tok, shuffle=False)
    for i, item in enumerate(ds):
        if i >= args.num_samples:
            break
        gt = tok.decode(item["target_ids"][:-1], skip_special_tokens=True)
        pred = greedy_transcribe(thinker, enc, tok, item, device)
        print(f"--- Sample {i+1} ({len(item['wave'])/16000:.1f}s) ---")
        print(f"  GT  : {gt}")
        print(f"  PRED: {pred}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
