"""Qwen4-35B-A3B-Plato-v3 Thinker wrapper with:
  1. PLE-preserving additive embedding injection (keeps Qwen4's 20B Per-Layer Embeddings active
     on text tokens while fusing 80 ms audio frames onto the residual stream).
  2. Exact 410-matrix dense trunk rank-64 LoRA matching `patch_qwen4_gguf.py` so trained
     adapters export directly to `plato_v3_duplex_delta.safetensors` with zero requantization!
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import save_file
from torch import nn

from plato_duplex.modules import AudioProjector, DuplexHeads

# Exact 1-to-1 inverse of GGUF_TO_HF_LEAF in smoothovalrock/Qwen4-35B-A3B-Plato-v3/merge_qwen4_hf.py
HF_LEAF_TO_GGUF = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "linear_attn.in_proj_a": "ssm_alpha.weight",
    "linear_attn.in_proj_b": "ssm_beta.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
}

# PEFT target module regex matching ONLY the 410 dense trunk projections (never touching
# the 256 routed MoE experts, the 20B PLE table, vision tower, or MTP head).
PLATO_TRUNK_REGEX = (
    r".*\.layers\.\d+\.("
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(out_proj|in_proj_a|in_proj_b)|"
    r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj)"
    r")$"
)


def _get_language_model(model: nn.Module) -> nn.Module:
    """Unwrap PEFT / ConditionalGeneration to reach the underlying text language model."""
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    if hasattr(m, "model") and hasattr(m.model, "language_model"):
        return m.model.language_model
    if hasattr(m, "language_model"):
        return m.language_model
    if hasattr(m, "model"):
        return m.model
    return m


def _get_hidden_size(model: nn.Module) -> int:
    cfg = model.config
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    return int(cfg.hidden_size)


class Qwen4DuplexThinker(nn.Module):
    """Wraps Qwen4-35B-A3B-Plato-v3-Heretic (or Qwen3/3.5 for fast smoke tests) with:
      - `audio_proj`: 1024 -> hidden_size 2-layer MLP
      - `heads`: optional Stage-3 UserChannelFusion + CausalAudioYieldHead + ControlEmbedding
      - PLE-safe embedding override hook so passing `input_ids` keeps Qwen4's 20B PLE active
        while replacing the layer-0 token embedding with fused audio+text embeddings!
    """

    def __init__(
        self,
        model_path: str,
        *,
        encoder_dim: int = 1024,
        enable_lora: bool = False,
        lora_r: int = 64,
        lora_alpha: int = 128,
        lora_dropout: float = 0.05,
        enable_duplex_heads: bool = False,
        gradient_checkpointing: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        # Prefer text-only causal LM if Qwen4 exposes ForCausalLM, else AutoModelForCausalLM
        self.lm = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            device_map={"": 0} if torch.cuda.is_available() else None,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            use_kernels=False,
        )
        # Drop vision tower if loaded inside ConditionalGeneration to save VRAM
        if hasattr(self.lm, "model") and hasattr(self.lm.model, "visual"):
            self.lm.model.visual = None
        elif hasattr(self.lm, "visual"):
            self.lm.visual = None
        if hasattr(self.lm, "mtp"):
            self.lm.mtp = None

        self.lm.requires_grad_(False)
        if gradient_checkpointing and hasattr(self.lm, "gradient_checkpointing_enable"):
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(self.lm, "enable_input_require_grads"):
                self.lm.enable_input_require_grads()

        self.lora_enabled = False
        if enable_lora:
            self.attach_trunk_lora(r=lora_r, alpha=lora_alpha, dropout=lora_dropout)

        self.hidden_size = _get_hidden_size(self.lm)
        self.audio_proj = AudioProjector(in_dim=encoder_dim, hidden_size=self.hidden_size).to(dtype)
        self.heads: Optional[DuplexHeads] = None
        if enable_duplex_heads:
            self.heads = DuplexHeads(hidden_size=self.hidden_size, audio_dim=encoder_dim).to(dtype)
            # Initialize text_rms buffer from the LLM's actual token embedding RMS
            with torch.no_grad():
                emb_w = self.get_input_embeddings().weight.float()
                rms = emb_w.pow(2).mean(-1).sqrt().mean()
                self.heads.fusion.text_rms.fill_(float(rms))

        self._override_embeds: Optional[torch.Tensor] = None
        self._capture_hidden: bool = False
        self._last_hidden: Optional[torch.Tensor] = None
        self._install_ple_safe_embed_hook()
        self._install_last_hidden_hook()

    def offload_frozen_ple_to_cpu(self) -> float:
        """Move Qwen4's 100% frozen 20B n-gram PLE tables (~40 GB BF16) to host CPU RAM.
        Qwen4MoeTextNGramEmbedding.forward natively supports CPU placement of `ngram_embedding`
        with bit-exact parity (`[PLE Check] = 0.000000`), freeing ~40 GB H200 VRAM!"""
        freed_bytes = 0
        for name, mod in self.lm.named_modules():
            if name.endswith("ngram_embedding") and isinstance(mod, nn.Embedding):
                if mod.weight.device.type != "cpu":
                    freed_bytes += mod.weight.numel() * mod.weight.element_size()
                    mod.to("cpu")
        if freed_bytes and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return freed_bytes / 1e9

    def attach_trunk_lora(self, r: int = 64, alpha: int = 128, dropout: float = 0.05) -> None:
        from peft import LoraConfig, get_peft_model

        # Detect whether model uses Qwen4 trunk names or standard Qwen3/3.5 names
        names = [n for n, _ in self.lm.named_modules()]
        has_qwen4_trunk = any("linear_attn.out_proj" in n or "shared_expert.gate_proj" in n for n in names)
        if has_qwen4_trunk:
            lora_cfg = LoraConfig(
                r=r,
                lora_alpha=alpha,
                lora_dropout=dropout,
                bias="none",
                target_modules=PLATO_TRUNK_REGEX,
                task_type="CAUSAL_LM",
            )
        else:
            lora_cfg = LoraConfig(
                r=r,
                lora_alpha=alpha,
                lora_dropout=dropout,
                bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                task_type="CAUSAL_LM",
            )
        self.lm = get_peft_model(self.lm, lora_cfg)
        self.lora_enabled = True

    def get_input_embeddings(self) -> nn.Embedding:
        return self.lm.get_input_embeddings()

    def _install_ple_safe_embed_hook(self) -> None:
        """Hooks `embed_tokens` output so when `self._override_embeds` is set, the LLM still
        receives `input_ids` (keeping Qwen4's 20B Per-Layer Embeddings active on every text
        token!) while substituting the fused audio+text vectors at layer 0!"""
        emb = self.get_input_embeddings()

        def _hook(_mod, _inp, out):
            if self._override_embeds is not None:
                return self._override_embeds.to(out.dtype)
            return out

        emb.register_forward_hook(_hook)

    def _install_last_hidden_hook(self) -> None:
        """Captures ONLY the final post-norm hidden state right as it enters `lm_head` via a
        forward pre-hook on `get_output_embeddings()` — works identically for Qwen4, Qwen3,
        and PEFT-wrapped models with O(1)-layer memory (no `output_hidden_states=True`)."""
        lm_head = self.lm.get_output_embeddings()
        if lm_head is None:
            raise RuntimeError("Model has no output embeddings (lm_head) to hook for last_hidden.")

        def _pre_hook(_mod, inp):
            if self._capture_hidden and inp:
                self._last_hidden = inp[0]

        lm_head.register_forward_pre_hook(_pre_hook)

    def forward_with_embeds(
        self,
        fused_embeds: torch.Tensor,
        ple_input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        return_last_hidden: bool = False,
    ):
        """Run the Thinker with `fused_embeds` at layer 0 AND `ple_input_ids` for Qwen4's PLE.
        Set `return_last_hidden=True` to get `(out, last_h)` with O(1) layer memory."""
        self._override_embeds = fused_embeds
        self._capture_hidden = return_last_hidden
        self._last_hidden = None
        try:
            out = self.lm(
                input_ids=ple_input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=output_hidden_states,
                return_dict=True,
            )
            if return_last_hidden:
                lh = self._last_hidden
                if lh is None:
                    raise RuntimeError("Final norm hook did not capture last_hidden; check model.norm.")
                return out, lh
            return out
        finally:
            self._override_embeds = None
            self._capture_hidden = False
            self._last_hidden = None

    def save_adapters(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.audio_proj.state_dict(), out / "audio_proj.pt")
        if self.heads is not None:
            torch.save(self.heads.state_dict(), out / "heads.pt")
        if self.lora_enabled:
            self.lm.save_pretrained(out / "lora")

    def load_adapters(self, ckpt_dir: str | Path, *, is_trainable: bool = True) -> None:
        p = Path(ckpt_dir)
        if (p / "audio_proj.pt").is_file():
            self.audio_proj.load_state_dict(torch.load(p / "audio_proj.pt", map_location="cpu"))
        if self.heads is not None and (p / "heads.pt").is_file():
            self.heads.load_state_dict(torch.load(p / "heads.pt", map_location="cpu"), strict=False)
        if (p / "lora").is_dir():
            from peft import PeftModel

            if self.lora_enabled:
                self.lm.load_adapter(str(p / "lora"), adapter_name="default", is_trainable=is_trainable)
            else:
                self.lm = PeftModel.from_pretrained(self.lm, str(p / "lora"), is_trainable=is_trainable)
                self.lora_enabled = True
            if is_trainable:
                for n, param in self.lm.named_parameters():
                    if "lora_" in n:
                        param.requires_grad_(True)

    @torch.no_grad()
    def export_plato_gguf_delta(self, out_safetensors: str | Path) -> int:
        """Compute exact BF16 weight delta (B @ A * scaling) for every trunk LoRA module and save
        in `blk.{layer}.{gguf_leaf}` format compatible with `patch_qwen4_gguf.py`!"""
        if not self.lora_enabled:
            raise RuntimeError("No LoRA attached to export.")
        deltas: dict[str, torch.Tensor] = {}
        for name, mod in self.lm.named_modules():
            if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A):
                continue
            # Match `.layers.{idx}.{leaf}`
            parts = name.split(".layers.")
            if len(parts) != 2:
                continue
            rest = parts[1].split(".", 1)
            layer_idx, leaf = int(rest[0]), rest[1]
            gguf_leaf = HF_LEAF_TO_GGUF.get(leaf)
            if gguf_leaf is None:
                continue
            A = mod.lora_A["default"].weight.float()
            B = mod.lora_B["default"].weight.float()
            scale = float(mod.scaling["default"])
            dw = (B @ A) * scale
            deltas[f"blk.{layer_idx}.{gguf_leaf}"] = dw.to(torch.bfloat16).cpu().contiguous()
        save_file(deltas, str(out_safetensors))
        return len(deltas)
