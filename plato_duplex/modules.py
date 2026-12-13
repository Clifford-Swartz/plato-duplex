"""AmphionLive-1.0 duplex bridge modules (Apache 2.0, arXiv:2612.13684).

Modules:
  - AudioProjector: LayerNorm + 2-layer GELU MLP (1024 -> hidden_size).
  - UserChannelFusion: Causal 38-frame windowed Transformer mixing text/yield carrier
    and user audio with zero-initialized gates (open_user_scale, residual_scale).
  - CausalAudioYieldHead: 2-layer causal audio-window Transformer + Thinker hidden state
    with h_null dropout during active Writing spans (Table 9: 0/32 -> 25/32 early barge-ins).
  - ControlEmbedding: Learned embeddings for control slots (YIELD_SLOT = 0).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

CONTROL_SLOTS = 5
YIELD_SLOT = 0
PAD_TOKEN_ID = 248044       # <|endoftext|> in Qwen4 & AmphionLive-1.0-9B
IM_START_ID = 248045        # <|im_start|>
IM_END_ID = 248046          # <|im_end|>
TOOL_CALL_ID = 248058       # <tool_call>


class AudioProjector(nn.Module):
    """LayerNorm + 2-layer GELU MLP from 1024-dim Nemotron frames to Thinker hidden_size."""

    def __init__(self, in_dim: int = 1024, hidden_size: int = 2048):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(self.norm(x))))


class _WindowLayer(nn.Module):
    """Pre-norm GELU causal block with learned relative bias over `lookback` earlier frames."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, lookback: int):
        super().__init__()
        self.num_heads = num_heads
        self.lookback = lookback
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, dim)
        self.relative_bias = nn.Parameter(torch.zeros(num_heads, lookback + 1))

    def forward(self, x: torch.Tensor, *, query_chunk_size: int | None = None) -> torch.Tensor:
        b, t, d = x.shape
        w = self.lookback
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, t, 3, self.num_heads, d // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        if query_chunk_size is None and (self.training or torch.is_grad_enabled()):
            query_chunk_size = 256
        if query_chunk_size is None:
            index = torch.arange(t, device=x.device)
            distance = index[:, None] - index[None, :]
            bias = self.relative_bias[:, distance.clamp(0, w)]
            bias = bias.masked_fill((distance < 0) | (distance > w), float("-inf"))
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype).unsqueeze(0))
        else:
            windows = []
            for start in range(0, t, query_chunk_size):
                end = min(t, start + query_chunk_size)
                lo = max(0, start - w)
                distance = (
                    torch.arange(start, end, device=x.device)[:, None]
                    - torch.arange(lo, end, device=x.device)[None, :]
                )
                bias = F.embedding(distance.clamp(0, w), self.relative_bias.t()).permute(2, 0, 1)
                bias = bias.masked_fill((distance < 0) | (distance > w), float("-inf"))
                windows.append(
                    F.scaled_dot_product_attention(
                        q[:, :, start:end],
                        k[:, :, lo:end],
                        v[:, :, lo:end],
                        attn_mask=bias.to(q.dtype).unsqueeze(0),
                    )
                )
            attn = torch.cat(windows, dim=2)
        x = x + self.out_proj(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class UserChannelFusion(nn.Module):
    """Mixes carrier (text/yield on open slots, user audio on closed slots) with causal audio window.

    Zero-initialized `open_user_scale` and `residual_scale` guarantee non-disruptive
    Stage 3 startup from the Stage 2 ASR checkpoint.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        *,
        dim: int = 1024,
        window_frames: int = 38,
        num_layers: int = 2,
        num_heads: int = 8,
        ffn_mult: int = 4,
        open_user_norm: bool = True,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.dim = int(dim)
        self.window_frames = int(window_frames)
        self.carrier_proj = nn.Linear(hidden_size, dim, bias=False)
        self.user_proj = nn.Linear(hidden_size, dim, bias=False)
        self.window_pad = nn.Parameter(torch.zeros(dim))
        lookback = self.window_frames - 1
        self.window_transformer = nn.ModuleList(
            _WindowLayer(dim, num_heads, ffn_mult * dim, lookback // num_layers + int(i < lookback % num_layers))
            for i in range(num_layers)
        )
        self.norm = nn.LayerNorm(dim)
        self.up_proj = nn.Linear(dim, hidden_size, bias=False)
        self.residual_scale = nn.Parameter(torch.zeros(()))
        self.open_user_scale = nn.Parameter(torch.zeros(()))
        self.open_user_norm = bool(open_user_norm)
        if self.open_user_norm:
            self.register_buffer("text_rms", torch.tensor(0.02))

    def _window(self, z: torch.Tensor) -> torch.Tensor:
        pad = self.window_pad.to(z.dtype).expand(z.shape[0], self.window_frames - 1, -1)
        x = torch.cat([pad, z], dim=1)
        for layer in self.window_transformer:
            x = layer(x)
        return x[:, self.window_frames - 1 :]

    def forward(
        self,
        text: torch.Tensor,
        user: torch.Tensor,
        closed: torch.Tensor,
        history: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            text: [B, T, H] text (or yield) carrier embeddings.
            user: [B, T, H] projected user audio embeddings (0 on non-frame slots).
            closed: [B, T] bool (True = listening/closed frame, False = text/writing open slot).
            history: optional [B, W, dim] previous z for incremental decoding.
        """
        closed_f = closed.unsqueeze(-1)
        carrier = torch.where(closed_f, user, text)
        z = self.carrier_proj(carrier) + self.user_proj(user)
        if history is None:
            win = self._window(z)
        else:
            win = self._window(torch.cat([history, z], dim=1))[:, history.shape[1] :]
        open_user = torch.where(closed_f, torch.zeros_like(user), user)
        if self.open_user_norm:
            rms = open_user.float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
            open_user = (open_user.float() * (self.text_rms / rms)).to(user.dtype)
        out = carrier + self.open_user_scale * open_user + self.residual_scale * self.up_proj(self.norm(win))
        return out, z


class CausalAudioYieldHead(nn.Module):
    """Audio-window Transformer + Thinker hidden state -> yield (barge-in) logit.

    Trains with random hidden-state dropout (`h_null` substitution p=0.3 per frame,
    p=0.5 per text-writing span). At inference, substitutes `h_null` on active
    Writing frames so text generation does not suppress early barge-in detection.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        audio_dim: int = 1024,
        *,
        dim: int = 256,
        window_frames: int = 38,
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_mult: int = 4,
    ):
        super().__init__()
        self.dim = dim
        self.window_frames = window_frames
        self.audio_in = nn.Sequential(nn.LayerNorm(audio_dim), nn.Linear(audio_dim, dim))
        self.hidden_in = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, dim))
        self.window_pad = nn.Parameter(torch.zeros(dim))
        self.null_hidden = nn.Parameter(torch.zeros(hidden_size))
        total = window_frames - 1
        lookbacks = [total // num_layers + int(i < total % num_layers) for i in range(num_layers)]
        self.layers = nn.ModuleList(
            _WindowLayer(dim, num_heads, ffn_mult * dim, lb) for lb in lookbacks
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(2 * dim),
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(
        self,
        hidden: torch.Tensor,
        audio: torch.Tensor,
        drop_hidden_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden: [B, T_phys, H] Thinker last hidden states on physical audio frames.
            audio: [B, T_phys, audio_dim] raw frozen Nemotron 1024-dim encoder frames.
            drop_hidden_mask: optional [B, T_phys] bool — where True, replace hidden with h_null.
        Returns:
            logits: [B, T_phys] yield logits.
        """
        if drop_hidden_mask is not None:
            null_h = self.null_hidden.to(hidden.dtype).view(1, 1, -1).expand_as(hidden)
            hidden = torch.where(drop_hidden_mask.unsqueeze(-1), null_h, hidden)
        a = self.audio_in(audio)
        pad = self.window_pad.to(a.dtype).expand(a.shape[0], self.window_frames - 1, -1)
        x = torch.cat([pad, a], dim=1)
        for layer in self.layers:
            x = layer(x)
        a_ctx = x[:, self.window_frames - 1 :]
        h_proj = self.hidden_in(hidden)
        return self.readout(torch.cat([a_ctx, h_proj], dim=-1)).squeeze(-1)


class DuplexHeads(nn.Module):
    """Bundles UserChannelFusion, CausalAudioYieldHead, ControlHead, and ControlEmbedding
    (100% architecture-matched to AmphionLive-1.0)."""

    def __init__(self, hidden_size: int = 2048, audio_dim: int = 1024):
        super().__init__()
        self.fusion = UserChannelFusion(hidden_size=hidden_size, dim=1024, open_user_norm=True)
        self.yield_head = CausalAudioYieldHead(hidden_size=hidden_size, audio_dim=audio_dim)
        self.control_embedding = nn.Embedding(CONTROL_SLOTS, hidden_size)
        nn.init.normal_(self.control_embedding.weight, std=0.02)
        self.control_head = nn.Linear(hidden_size, CONTROL_SLOTS)

    def yield_logits(
        self,
        hidden: torch.Tensor,
        audio: torch.Tensor,
        drop_hidden_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact AmphionLive-1.0 readout: control_head(h)[..., YIELD_SLOT] + yield_head(h, audio),
        applying `null_hidden` substitution to BOTH branches wherever `drop_hidden_mask` is True."""
        h = hidden
        if drop_hidden_mask is not None:
            null_h = self.yield_head.null_hidden.to(h.dtype).view(1, 1, -1).expand_as(h)
            h = torch.where(drop_hidden_mask.unsqueeze(-1), null_h, h)
        base = self.control_head(h.to(self.control_head.weight.dtype))[..., YIELD_SLOT].float()
        delta = self.yield_head(h, audio, drop_hidden_mask=None).float()
        return base + delta
