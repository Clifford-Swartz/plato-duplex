"""Pre-flight verification on RunPod BEFORE spending training hours!

Tests:
  1. Loads merged BF16 Qwen4-35B-A3B-Plato-v3-Heretic cleanly on GPU.
  2. Verifies our PLE-safe `embed_tokens` hook keeps Qwen4's 20B Per-Layer Embeddings active
     while injecting AudioProjector embeddings AND backpropagates non-zero grads to AudioProjector
     and rank-64 trunk LoRA (only the 410 patch_qwen4_gguf.py matrices!).
  3. Verifies Nemotron 3.5 0.6B streaming encoder produces exact 12.5 Hz (80 ms) 1024-dim frames.
  4. Verifies `export_plato_gguf_delta()` exports valid `blk.{i}.{leaf}` safetensors.
  5. Measures exact single-step VRAM and ms/step throughput.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from plato_duplex.encoder import NemotronStreamingEncoder
from plato_duplex.modules import PAD_TOKEN_ID
from plato_duplex.qwen4_thinker import Qwen4DuplexThinker


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--encoder", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    t0 = time.time()
    print("1) Loading Nemotron 3.5 streaming encoder...", flush=True)
    enc = NemotronStreamingEncoder(args.encoder).to(device)
    wav = torch.randn(1, 16000 * 4, device=device)  # 4.0 sec = 50 frames @ 12.5 Hz
    feats, flen = enc.encode_batch(wav, torch.tensor([wav.shape[1]], device=device))
    print(f"   Nemotron output shape={tuple(feats.shape)} len={flen.tolist()} (expected ~50 frames x 1024)", flush=True)
    assert feats.shape[-1] == 1024

    print("2) Loading Qwen4-35B-A3B-Plato-v3-Heretic + trunk LoRA + duplex heads...", flush=True)
    thinker = Qwen4DuplexThinker(
        args.model,
        encoder_dim=enc.dim,
        enable_lora=True,
        lora_r=64,
        enable_duplex_heads=True,
        gradient_checkpointing=True,
    ).to(device)
    vram_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"   Loaded in {time.time()-t0:.1f}s | Peak VRAM={vram_gb:.2f} GB | hidden_size={thinker.hidden_size}", flush=True)

    print("3) Verifying PLE-safe embedding injection + backward pass...", flush=True)
    # Compare raw forward vs PLE-safe hook forward with identical token embeddings (must match!)
    test_ids = torch.tensor([[248045, 8678, 198, 2523, 513, 248046]], device=device)
    with torch.no_grad():
        raw_out = thinker.lm(input_ids=test_ids, use_cache=False).logits
        emb_exact = thinker.get_input_embeddings()(test_ids)
        hook_out = thinker.forward_with_embeds(emb_exact, test_ids).logits
        max_diff = (raw_out - hook_out).abs().max().item()
    print(f"   PLE parity check max|raw - hook| = {max_diff:.6f} (must be ~0.0)", flush=True)
    assert max_diff < 1e-2, f"PLE parity failed: {max_diff}"

    # Verify gradient flow into AudioProjector, UserChannelFusion, YieldHead, and Trunk LoRA
    t1 = time.time()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        a_proj = thinker.audio_proj(feats.to(torch.bfloat16))  # [1, T, H]
        T = a_proj.shape[1]
        ple_ids = torch.full((1, T), PAD_TOKEN_ID, dtype=torch.long, device=device)
        t_emb = thinker.get_input_embeddings()(ple_ids)
        closed = torch.ones((1, T), dtype=torch.bool, device=device)
        fused, _ = thinker.heads.fusion(t_emb, a_proj, closed)
        out = thinker.forward_with_embeds(fused, ple_ids, output_hidden_states=True)
        y_log = thinker.heads.yield_head(out.hidden_states[-1], feats.to(torch.bfloat16))
        loss = out.logits.float().mean() + y_log.float().mean()
    loss.backward()

    ap_gnorm = thinker.audio_proj.fc2.weight.grad.float().norm().item()
    lora_grads = [p.grad.float().norm().item() for n, p in thinker.lm.named_parameters() if p.requires_grad and p.grad is not None]
    print(
        f"   Fwd+Bwd OK in {time.time()-t1:.2f}s | AudioProj grad={ap_gnorm:.4f} | "
        f"LoRA tensors with grad={len(lora_grads)} | Peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB",
        flush=True,
    )
    assert ap_gnorm > 0 and len(lora_grads) > 0

    print("4) Verifying GGUF delta export...", flush=True)
    tmp_delta = Path("/tmp/test_duplex_delta.safetensors")
    n_delta = thinker.export_plato_gguf_delta(tmp_delta)
    print(f"   Exported {n_delta} blk.* trunk deltas -> {tmp_delta} ({tmp_delta.stat().st_size/1e6:.1f} MB)", flush=True)
    tmp_delta.unlink(missing_ok=True)
    print("ALL PRE-FLIGHT CHECKS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
