#!/usr/bin/env python3
"""Download all pre-packed Plato-v3-Duplex runtime weights from Hugging Face into ~/.jac/voice/models."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

DUPLEX_REPO = "smoothovalrock/Qwen4-35B-A3B-Plato-v3-Duplex"
BASE_REPO = "smoothovalrock/Qwen4-35B-A3B-Plato-v3"
PLE_REL = "UD-IQ4_XS-Heretic/Qwen4-35B-A3B-Plato-v3-Heretic-UD-IQ4_XS-00002-of-00002.gguf"


def main() -> None:
    default_dir = Path(os.environ.get("JAC_VOICE_MODELS", Path.home() / ".jac" / "voice" / "models"))
    ap = argparse.ArgumentParser(description="Download Plato-v3-Duplex full-duplex voice bundle for JAC.")
    ap.add_argument("--dest", type=Path, default=default_dir, help="Target models directory (default: ~/.jac/voice/models)")
    args = ap.parse_args()

    dest: Path = args.dest.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] Downloading Plato-v3-Duplex runtime bundle -> {dest}")
    snapshot_download(
        repo_id=DUPLEX_REPO,
        local_dir=str(dest),
        allow_patterns=[
            "audio_proj.pt",
            "heads.pt",
            "runtime/**",
        ],
    )

    ple_alias = dest / "ple_iq4_nl.gguf"
    ple_target = dest / PLE_REL
    if not ple_alias.is_file() and not ple_target.is_file():
        print(f"[2/2] Downloading 20B PLE table ({BASE_REPO}/{PLE_REL}) -> {dest}")
        hf_hub_download(
            repo_id=BASE_REPO,
            filename=PLE_REL,
            local_dir=str(dest),
        )
    else:
        print(f"[2/2] PLE table already present in {dest}")

    print("\nAll Plato-v3-Duplex weights ready!")
    print(f"  Models dir : {dest}")
    print(f"  Trunk Q4IQ : {dest / 'runtime' / 'plato_v3_duplex_iq3xxs.q4iq'}")
    print(f"  DFlash2    : {dest / 'runtime' / 'dflash2_plato_v4_q8.q4iq'}")
    print(f"  PLE GGUF   : {ple_alias if ple_alias.is_file() else ple_target}")


if __name__ == "__main__":
    main()
