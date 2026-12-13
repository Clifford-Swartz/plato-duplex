"""Frozen cache-aware Nemotron FastConformer encoder: 16 kHz waveform -> 80 ms (12.5 Hz) 1024-dim frames.

Adapted from AmphionLive (Apache 2.0, arXiv:2612.13684).
Supports both full-utterance/session batch encoding (for Stage 1/2/3 training) and
streaming chunked encoding (for live desktop inference).
"""
from __future__ import annotations

import importlib
import tarfile
from pathlib import Path

import torch
import yaml
from torch import nn

SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80 ms at 16 kHz (12.5 Hz)
ENCODER_DIM = 1024


def _keep_length_sync_local(module: nn.Module) -> None:
    """Prevent NeMo's update_max_sequence_length from calling dist.all_reduce."""
    method = module.update_max_sequence_length

    def update(seq_length, device, _method=method):
        initialized = torch.distributed.is_initialized
        torch.distributed.is_initialized = lambda: False
        try:
            return _method(seq_length, device)
        finally:
            torch.distributed.is_initialized = initialized

    module.update_max_sequence_length = update


def _class_exists(target: str) -> bool:
    module, _, name = target.rpartition(".")
    try:
        return hasattr(importlib.import_module(module), name)
    except ImportError:
        return False


def load_preprocessor_and_encoder(path: str):
    """Load (preprocessor, encoder, preprocessor_cfg) from a .nemo archive or extracted dir."""
    folder = Path(path)
    if folder.is_dir():
        cfg = yaml.safe_load((folder / "model_config.yaml").read_text(encoding="utf-8"))
        state = torch.load(folder / "model_weights.ckpt", map_location="cpu", weights_only=False)
    else:
        with tarfile.open(path) as tar:
            names = {Path(n).name: n for n in tar.getnames()}
            cfg = yaml.safe_load(tar.extractfile(names["model_config.yaml"]))
            if _class_exists(cfg["target"]):
                from nemo.collections.asr.models import ASRModel

                asr = ASRModel.restore_from(path, map_location="cpu")
                return asr.preprocessor, asr.encoder, dict(asr.preprocessor._cfg)
            state = torch.load(tar.extractfile(names["model_weights.ckpt"]), map_location="cpu")

    from nemo.collections.asr.modules import AudioToMelSpectrogramPreprocessor, ConformerEncoder
    from omegaconf import OmegaConf

    pre_cfg = {k: v for k, v in cfg["preprocessor"].items() if k != "_target_"}
    enc_cfg = OmegaConf.to_container(OmegaConf.create({k: v for k, v in cfg["encoder"].items() if k != "_target_"}))
    preprocessor = AudioToMelSpectrogramPreprocessor(**pre_cfg)
    encoder = ConformerEncoder(**enc_cfg)
    for prefix, module in (("preprocessor.", preprocessor), ("encoder.", encoder)):
        sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        module.load_state_dict(sub, strict=False)
    return preprocessor, encoder, pre_cfg


class NemotronStreamingEncoder(nn.Module):
    """Frozen Nemotron 3.5 ASR Streaming 0.6B FastConformer encoder.

    Produces [B, T_80ms, 1024] features at 12.5 Hz using attention context [56, 1]
    (at most 1 frame = 80 ms right lookahead, matching AmphionLive-1.0).
    """

    def __init__(self, nemo_path: str, att_context_size: tuple[int, int] = (56, 0)):
        super().__init__()
        self.preprocessor, self.encoder, _ = load_preprocessor_and_encoder(nemo_path)
        if hasattr(self.encoder, "set_default_att_context_size"):
            self.encoder.set_default_att_context_size(list(att_context_size))
        elif hasattr(self.encoder, "att_context_size"):
            self.encoder.att_context_size = list(att_context_size)
        if hasattr(self.encoder, "update_max_sequence_length"):
            _keep_length_sync_local(self.encoder)
        self.dim = int(getattr(self.encoder, "_feat_out", ENCODER_DIM))
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def encode_batch(self, wavs: torch.Tensor, wav_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a padded batch of 16 kHz mono waveforms.

        Args:
            wavs: [B, N_samples] float32 waveform in [-1, 1].
            wav_lens: [B] int64 sample counts.
        Returns:
            feats: [B, T_frames, 1024] float32/bf16 encoder features at 12.5 Hz (80 ms).
            feat_lens: [B] int64 valid frame counts.
        """
        self.eval()
        feats_mel, mel_lens = self.preprocessor(input_signal=wavs.float(), length=wav_lens)
        enc_out, enc_lens = self.encoder(audio_signal=feats_mel, length=mel_lens)
        # NeMo ConformerEncoder returns [B, D, T]; transpose to [B, T, D]
        return enc_out.transpose(1, 2).contiguous(), enc_lens
