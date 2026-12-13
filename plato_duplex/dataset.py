"""Datasets for Stage 1/2 ASR (50/50 Real-Human LibriSpeech + EmiliaDuplex-Compact)
and Stage 3 Full-Duplex (streaming/sharded EmiliaDuplex-Compact).
"""
from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download
from torch.utils.data import IterableDataset

from plato_duplex.modules import IM_END_ID, IM_START_ID, PAD_TOKEN_ID

EMILIA_REPO = "AmphionLive/EmiliaDuplex-Compact"
LIBRI_REPO = "openslr/librispeech_asr"

ASR_PROMPT_CASED = "Transcribe the user's speech accurately."
ASR_PROMPT_LOWER = "Transcribe the user's speech accurately in lowercase without punctuation."


def list_compact_shards(
    splits: tuple[str, ...] = ("qa", "tool_use", "delegation"),
    max_shards_per_split: int | dict[str, int] = 150,
    root_prefix: str = "data",
) -> list[str]:
    api = HfApi()
    all_files = api.list_repo_files(EMILIA_REPO, repo_type="dataset")
    selected: list[str] = []
    for sp in splits:
        prefix = f"{root_prefix}/{sp}/"
        sp_files = sorted(f for f in all_files if f.startswith(prefix) and f.endswith(".parquet"))
        cap = max_shards_per_split[sp] if isinstance(max_shards_per_split, dict) else int(max_shards_per_split)
        selected.extend(sp_files[:cap])
    return selected


def download_shard_subset(
    cache_dir: str | Path,
    splits: tuple[str, ...] = ("qa", "tool_use", "delegation"),
    max_shards_per_split: int | dict[str, int] = 150,
    workers: int = 16,
    root_prefix: str = "data",
) -> list[Path]:
    from concurrent.futures import ThreadPoolExecutor

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    shards = list_compact_shards(
        splits=splits, max_shards_per_split=max_shards_per_split, root_prefix=root_prefix
    )

    def _fetch(rel: str) -> Path:
        dst = cache / rel
        if dst.is_file() and dst.stat().st_size > 1024:
            return dst
        return Path(hf_hub_download(repo_id=EMILIA_REPO, filename=rel, repo_type="dataset", local_dir=str(cache)))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_fetch, shards))


def download_librispeech_shards(
    cache_dir: str | Path,
    splits: tuple[str, ...] = ("train.clean.100", "train.clean.360", "train.other.500"),
    max_shards_per_split: int = 20,
    workers: int = 12,
) -> list[Path]:
    """Download native parquet shards from openslr/librispeech_asr (16 kHz real human speech)."""
    from concurrent.futures import ThreadPoolExecutor

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    all_files = api.list_repo_files(LIBRI_REPO, repo_type="dataset")
    to_fetch: list[str] = []
    for sp in splits:
        matches = [f for f in all_files if f.endswith(".parquet") and f.startswith(f"all/{sp}")]
        if not matches:
            matches = [f for f in all_files if f.endswith(".parquet") and sp in f]
        to_fetch.extend(sorted(matches)[:max_shards_per_split])

    def _fetch(rel: str) -> Path:
        dst = cache / rel
        if dst.is_file() and dst.stat().st_size > 1024:
            return dst
        return Path(hf_hub_download(repo_id=LIBRI_REPO, filename=rel, repo_type="dataset", local_dir=str(cache)))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_fetch, to_fetch))


def decode_audio_bytes(audio_col) -> tuple[torch.Tensor, int]:
    raw = audio_col["bytes"] if isinstance(audio_col, dict) else audio_col
    samples, rate = sf.read(io.BytesIO(raw), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=-1)
    return torch.from_numpy(samples.copy()), int(rate)


def _make_asr_wrappers(tokenizer, sys_prompt: str) -> tuple[list[int], list[int]]:
    prefix_ids = (
        [IM_START_ID]
        + tokenizer.encode("system\n" + sys_prompt, add_special_tokens=False)
        + [IM_END_ID]
        + tokenizer.encode("\n", add_special_tokens=False)
        + [IM_START_ID]
        + tokenizer.encode("user\n", add_special_tokens=False)
    )
    mid_ids = (
        [IM_END_ID]
        + tokenizer.encode("\n", add_special_tokens=False)
        + [IM_START_ID]
        + tokenizer.encode("assistant\n", add_special_tokens=False)
    )
    return prefix_ids, mid_ids


class LibriSpeechASRDataset(IterableDataset):
    """Real-human 16 kHz LibriSpeech ASR utterances (clean + noisy other-500 acoustics)."""

    def __init__(
        self,
        shard_paths: list[Path],
        tokenizer,
        *,
        max_audio_sec: float = 24.0,
        shuffle: bool = True,
        seed: int = 123,
    ):
        super().__init__()
        self.shard_paths = list(shard_paths)
        self.tokenizer = tokenizer
        self.max_samples = int(max_audio_sec * 16000)
        self.shuffle = shuffle
        self.seed = seed
        self.prefix_ids, self.mid_ids = _make_asr_wrappers(tokenizer, ASR_PROMPT_LOWER)

    def __iter__(self) -> Iterator[dict]:
        rng = random.Random(self.seed)
        shards = list(self.shard_paths)
        if self.shuffle:
            rng.shuffle(shards)
        for sp in shards:
            try:
                tbl = pq.read_table(sp, columns=["audio", "text"])
            except Exception:
                continue
            rows = tbl.to_pylist()
            if self.shuffle:
                rng.shuffle(rows)
            for row in rows:
                txt = (row.get("text") or "").strip().lower()
                if not txt:
                    continue
                wav, rate = decode_audio_bytes(row["audio"])
                if rate != 16000 or len(wav) < 3200 or len(wav) > self.max_samples:
                    continue
                tgt_ids = self.tokenizer.encode(txt, add_special_tokens=False) + [IM_END_ID]
                if len(tgt_ids) < 2:
                    continue
                yield {
                    "wave": wav,
                    "prefix_ids": self.prefix_ids,
                    "mid_ids": self.mid_ids,
                    "target_ids": tgt_ids,
                    "source": "librispeech",
                }


class EmiliaASRDataset(IterableDataset):
    """EmiliaDuplex-Compact English conversational ASR turns (cased & punctuated)."""

    def __init__(
        self,
        shard_paths: list[Path],
        tokenizer,
        *,
        languages: tuple[str, ...] = ("en",),
        max_audio_sec: float = 24.0,
        shuffle: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        self.shard_paths = list(shard_paths)
        self.tokenizer = tokenizer
        self.languages = set(languages)
        self.max_samples = int(max_audio_sec * 16000)
        self.shuffle = shuffle
        self.seed = seed
        self.prefix_ids, self.mid_ids = _make_asr_wrappers(tokenizer, ASR_PROMPT_CASED)

    def __iter__(self) -> Iterator[dict]:
        rng = random.Random(self.seed)
        shards = list(self.shard_paths)
        if self.shuffle:
            rng.shuffle(shards)
        for sp in shards:
            try:
                tbl = pq.read_table(sp, columns=["user_audio", "language", "turns", "user_text", "sample_rate_hz"])
            except Exception:
                continue
            rows = tbl.to_pylist()
            if self.shuffle:
                rng.shuffle(rows)
            for row in rows:
                if row.get("language") not in self.languages:
                    continue
                wav, rate = decode_audio_bytes(row["user_audio"])
                if rate != 16000 or len(wav) < 3200:
                    continue
                turns = row.get("turns") or []
                yielded = False
                for t in turns:
                    utxt = (t.get("user_text") or "").strip()
                    s0, s1 = t.get("user_start_sample"), t.get("user_end_sample")
                    if not utxt or s0 is None or s1 is None or s1 <= s0 + 3200:
                        continue
                    seg = wav[max(0, int(s0)) : min(len(wav), int(s1))]
                    if len(seg) < 3200 or len(seg) > self.max_samples:
                        continue
                    tgt_ids = self.tokenizer.encode(utxt, add_special_tokens=False) + [IM_END_ID]
                    if len(tgt_ids) < 2:
                        continue
                    yield {
                        "wave": seg,
                        "prefix_ids": self.prefix_ids,
                        "mid_ids": self.mid_ids,
                        "target_ids": tgt_ids,
                        "source": "emilia",
                    }
                    yielded = True
                if not yielded and len(wav) <= self.max_samples:
                    utxt = (row.get("user_text") or "").strip()
                    if utxt:
                        tgt_ids = self.tokenizer.encode(utxt, add_special_tokens=False) + [IM_END_ID]
                        if len(tgt_ids) >= 2:
                            yield {
                                "wave": wav,
                                "prefix_ids": self.prefix_ids,
                                "mid_ids": self.mid_ids,
                                "target_ids": tgt_ids,
                                "source": "emilia",
                            }


class MixedASRDataset(IterableDataset):
    """Interleaves real-human LibriSpeech and conversational EmiliaDuplex-Compact at `libri_ratio`."""

    def __init__(
        self,
        emilia_ds: IterableDataset,
        libri_ds: IterableDataset | None,
        *,
        libri_ratio: float = 0.5,
        seed: int = 7,
    ):
        super().__init__()
        self.emilia_ds = emilia_ds
        self.libri_ds = libri_ds
        self.libri_ratio = libri_ratio
        self.seed = seed

    def __iter__(self) -> Iterator[dict]:
        if self.libri_ds is None:
            yield from self.emilia_ds
            return
        rng = random.Random(self.seed)
        it_e = iter(self.emilia_ds)
        it_l = iter(self.libri_ds)
        while True:
            use_l = rng.random() < self.libri_ratio
            if use_l:
                try:
                    yield next(it_l)
                except StopIteration:
                    it_l = iter(self.libri_ds)
                    yield next(it_l)
            else:
                try:
                    yield next(it_e)
                except StopIteration:
                    it_e = iter(self.emilia_ds)
                    yield next(it_e)


class EmiliaDuplexDataset(IterableDataset):
    """Stage 3 dataset: yields full-duplex pre-aligned EmiliaDuplex-Compact sessions."""

    def __init__(
        self,
        shard_paths: list[Path],
        *,
        languages: tuple[str, ...] = ("en",),
        max_frames: int = 1200,
        max_slots: int = 2048,
        shuffle: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        self.shard_paths = list(shard_paths)
        self.languages = set(languages)
        self.max_frames = max_frames
        self.max_slots = max_slots
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0

    def __iter__(self) -> Iterator[dict]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        shards = list(self.shard_paths)
        if self.shuffle:
            rng.shuffle(shards)
        cols = [
            "session_id", "language", "timing_status", "user_audio",
            "user_num_samples", "sample_rate_hz", "training_clock_frames",
            "timeline_slots", "training_timeline",
        ]
        for sp in shards:
            try:
                tbl = pq.read_table(sp, columns=cols)
            except Exception:
                continue
            rows = tbl.to_pylist()
            if self.shuffle:
                rng.shuffle(rows)
            for row in rows:
                if row.get("language") not in self.languages:
                    continue
                if row.get("timing_status") != "training_aligned" or row.get("training_timeline") is None:
                    continue
                n_frames = int(row.get("training_clock_frames") or 0)
                if n_frames < 16 or n_frames > self.max_frames:
                    continue
                slots = row["timeline_slots"]
                if not slots or len(slots) > self.max_slots:
                    continue
                wav, rate = decode_audio_bytes(row["user_audio"])
                if rate != 16000 or len(wav) != int(row["user_num_samples"]):
                    continue
                kinds = [s["kind"] for s in slots]
                frames = [int(s["frame"]) for s in slots]
                token_ids = [int(s["token_id"]) for s in slots]
                text_sup = [bool(s["text_supervised"]) for s in slots]
                yield_lbl = [float(s["yield_label"]) for s in slots]
                frame_slots = [i for i, k in enumerate(kinds) if k == "frame"]
                if len(frame_slots) != n_frames:
                    continue
                yield {
                    "id": row["session_id"],
                    "wave": wav,
                    "num_frames": n_frames,
                    "kinds": kinds,
                    "frames": frames,
                    "token_ids": token_ids,
                    "text_sup": text_sup,
                    "yield_lbl": yield_lbl,
                    "frame_slots": frame_slots,
                    "split": sp.parent.parent.name,
                }


class MixedDuplexDataset(IterableDataset):
    """Interleaves qa / delegation / tool_use shards every micro-batch so gradients stay
    balanced and tool_use isn't drowned out by larger qa shard counts."""

    def __init__(
        self,
        shards_by_split: dict[str, list[Path]],
        *,
        weights: dict[str, float] | None = None,
        languages: tuple[str, ...] = ("en",),
        max_frames: int = 1200,
        max_slots: int = 2048,
        seed: int = 42,
    ):
        super().__init__()
        default_w = {"qa": 0.45, "delegation": 0.35, "tool_use": 0.20}
        w_map = weights or default_w
        self.datasets: list[EmiliaDuplexDataset] = []
        self.weights: list[float] = []
        for idx, (sp, sp_shards) in enumerate(shards_by_split.items()):
            if not sp_shards:
                continue
            self.datasets.append(
                EmiliaDuplexDataset(
                    sp_shards,
                    languages=languages,
                    max_frames=max_frames,
                    max_slots=max_slots,
                    shuffle=True,
                    seed=seed + idx * 1009,
                )
            )
            self.weights.append(float(w_map.get(sp, 0.25)))
        self.seed = seed

    def __iter__(self) -> Iterator[dict]:
        assert self.datasets, "No duplex shards available"
        rng = random.Random(self.seed)
        iters = [iter(ds) for ds in self.datasets]
        indices = list(range(len(self.datasets)))
        while True:
            k = rng.choices(indices, weights=self.weights, k=1)[0]
            try:
                yield next(iters[k])
            except StopIteration:
                iters[k] = iter(self.datasets[k])
                yield next(iters[k])
