#!/usr/bin/env python3
"""
Colab向け Whisper LoRA 学習スクリプト。

主な特徴:
  - デフォルトベースモデル: openai/whisper-large-v3
  - --audio-root による相対パス音声の解決（バンドル展開先を指定可能）
  - Encoder 完全凍結 + Decoder 限定 LoRA（正規表現ターゲットで Encoder 側に LoRA を作らない）
  - train 時のみのオンザフライ音声データ拡張（audiomentations: ノイズ・音量・話速・ピッチ・帯域制限）
    および Whisper SpecAugment（model.config.apply_spec_augment = True）
  - 一般日本語実音声（Hugging Face ReazonSpeech 等）を指定比率でミックス可能
  - Colab（A100 / L4 / T4）向けの --model-dtype {auto,bf16,fp16,fp32}, --num-workers,
    --resume-from-checkpoint (auto / パス指定) に対応

Usage (Colab 例):
    python scripts/train_colab_lora.py \
      --train-jsonl /content/dataset/manifests/train.jsonl \
      --valid-jsonl /content/dataset/manifests/valid.jsonl \
      --audio-root /content/dataset \
      --output-dir /content/drive/MyDrive/ba_asr/runs/run_01 \
      --real-speech-ratio 0.25 \
      --real-speech-cache-dir /content/real_speech_cache \
      --model-dtype auto \
      --num-workers 2 \
      --resume-from-checkpoint auto
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from train_utils import (
    DataCollatorSpeechSeq2SeqWithPadding,
    TailFadeAugment,
    resolve_decoder_start_token_id,
)


# ============================================================
# Audio I/O & Augmentation
# ============================================================

def resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return audio.astype(np.float32, copy=False)
    if sr == 48000:
        from scipy.signal import resample_poly
        return resample_poly(audio, up=1, down=3).astype(np.float32)
    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, 16000)
        return resample_poly(audio, up=16000 // g, down=sr // g).astype(np.float32)
    except Exception:
        import librosa
        return librosa.resample(audio, orig_sr=sr, target_sr=16000).astype(np.float32)


def load_audio_16k(path: str | Path) -> np.ndarray:
    audio, sr = sf.read(str(path), always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    audio = resample_to_16k(audio, sr)
    return np.clip(audio, -1.0, 1.0)


def build_train_augmenter(
    noise_dir: str | None = None,
    prob_scale: float = 1.0,
    profile: str = "fast_quiet",
    time_stretch_min: float | None = None,
    time_stretch_max: float | None = None,
    time_stretch_p: float | None = None,
) -> Any:
    """
    train 時のみ適用するオンザフライ音声データ拡張（audiomentations）。

    profile:
      - "fast_quiet": 実録音63件の実測（fast,quiet 66.7%、語尾最大12.9dB減衰、ノイズフロア-54.7dBFS）に
                      合わせた構成。TailFadeAugment で前半〜中盤の音量を保ったまま語尾だけを減衰させた「後」に
                      背景雑音を加えることで小声区間の SNR 低下を再現し、TimeStretch を早口側（0.95〜1.28x）へ広げる。
      - "v1_default": 従来のデフォルト構成（再現比較用）。
    """
    try:
        from audiomentations import (
            AddBackgroundNoise,
            AddGaussianNoise,
            Compose,
            Gain,
            HighPassFilter,
            LowPassFilter,
            PitchShift,
            TimeStretch,
        )
    except ImportError as e:
        raise ImportError(
            "audiomentations is required for audio augmentation. "
            "Install it via `pip install audiomentations` or pass --no-augment."
        ) from e

    def _p(base_p: float) -> float:
        return max(0.0, min(1.0, base_p * prob_scale))

    if profile == "v1_default":
        ts_min = 0.88 if time_stretch_min is None else time_stretch_min
        ts_max = 1.12 if time_stretch_max is None else time_stretch_max
        ts_p = 0.35 if time_stretch_p is None else time_stretch_p
        transforms: list[Any] = [
            AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=_p(0.45)),
            Gain(min_gain_db=-12.0, max_gain_db=6.0, p=_p(0.50)),
            TimeStretch(min_rate=ts_min, max_rate=ts_max, leave_length_unchanged=False, p=_p(ts_p)),
            PitchShift(min_semitones=-2.0, max_semitones=2.0, p=_p(0.30)),
            LowPassFilter(min_cutoff_freq=2800.0, max_cutoff_freq=6800.0, p=_p(0.30)),
            HighPassFilter(min_cutoff_freq=80.0, max_cutoff_freq=350.0, p=_p(0.25)),
        ]
        if noise_dir and Path(noise_dir).is_dir():
            transforms.insert(
                0,
                AddBackgroundNoise(
                    sounds_path=noise_dir,
                    min_snr_db=5.0,
                    max_snr_db=25.0,
                    p=_p(0.40),
                ),
            )
        return Compose(transforms)

    if profile != "fast_quiet":
        raise ValueError(f"Unknown augmentation profile: {profile}")

    # fast_quiet profile: 話速(早口寄り) -> 語尾減衰 -> 背景雑音(小声SNR低下) -> 帯域制限
    ts_min = 0.95 if time_stretch_min is None else time_stretch_min
    ts_max = 1.28 if time_stretch_max is None else time_stretch_max
    ts_p = 0.55 if time_stretch_p is None else time_stretch_p

    transforms = [
        # 1) 早口寄り話速摂動
        TimeStretch(
            min_rate=ts_min,
            max_rate=ts_max,
            leave_length_unchanged=False,
            p=_p(ts_p),
        ),
        # 2) 軽微なピッチ摂動
        PitchShift(
            min_semitones=-1.5,
            max_semitones=1.5,
            p=_p(0.25),
        ),
        # 3) 語尾の小声化: 40〜70% 地点までは -2〜0 dB を維持し、語尾へ -18〜-10 dB まで滑らかに減衰
        TailFadeAugment(
            min_keep_fraction=0.4,
            max_keep_fraction=0.7,
            min_head_gain_db=-2.0,
            max_head_gain_db=0.0,
            min_tail_gain_db=-18.0,
            max_tail_gain_db=-10.0,
            p=_p(0.55),
        ),
        # 4) 軽めの全体ゲイン変動（対数メル特徴量にも振幅の影響が残る）
        Gain(
            min_gain_db=-8.0,
            max_gain_db=3.0,
            p=_p(0.25),
        ),
    ]

    # 5) 減衰「後」に雑音を重ね、小声部分の SNR 低下を再現
    if noise_dir and Path(noise_dir).is_dir():
        transforms.append(
            AddBackgroundNoise(
                sounds_path=noise_dir,
                min_snr_db=6.0,
                max_snr_db=22.0,
                p=_p(0.45),
            )
        )
    transforms.append(
        AddGaussianNoise(
            min_amplitude=0.002,
            max_amplitude=0.015,
            p=_p(0.55),
        )
    )

    # 6) マイク・通話帯域制限
    transforms.extend([
        LowPassFilter(min_cutoff_freq=2800.0, max_cutoff_freq=6800.0, p=_p(0.30)),
        HighPassFilter(min_cutoff_freq=80.0, max_cutoff_freq=350.0, p=_p(0.25)),
    ])
    return Compose(transforms)


# ============================================================
# Manifest & General Japanese Real Speech Mixing
# ============================================================

def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_audio_path(audio_field: str, audio_root: Path | None) -> str:
    p = Path(audio_field)
    if p.is_absolute() or audio_root is None:
        return str(p)
    return str(audio_root / p)


def _extract_audio_array_and_sr(audio_obj: Any) -> tuple[np.ndarray, int]:
    """Hugging Face datasets の多様な audio 表現（dict / AudioDecoder / bytes）から波形を取り出す。"""
    if isinstance(audio_obj, dict):
        if audio_obj.get("array") is not None and audio_obj.get("sampling_rate") is not None:
            arr = np.asarray(audio_obj["array"], dtype=np.float32)
            return arr, int(audio_obj["sampling_rate"])
        if audio_obj.get("path") and Path(audio_obj["path"]).exists():
            arr, sr = sf.read(audio_obj["path"], always_2d=False)
            return np.asarray(arr, dtype=np.float32), int(sr)
        if audio_obj.get("bytes") is not None:
            import io
            arr, sr = sf.read(io.BytesIO(audio_obj["bytes"]), always_2d=False)
            return np.asarray(arr, dtype=np.float32), int(sr)

    # torchcodec AudioDecoder など get_all_samples() を持つオブジェクトへのフォールバック
    if hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        data = samples.data.cpu().numpy()
        if data.ndim == 2:
            data = data.mean(axis=0)
        return np.asarray(data, dtype=np.float32), int(samples.sample_rate)

    raise ValueError(f"Unsupported audio object type from HF dataset: {type(audio_obj)}")


def prepare_hf_real_speech_cache(
    dataset_name: str,
    dataset_config: str | None,
    split: str,
    target_count: int,
    cache_dir: Path,
    audio_col: str | None = None,
    text_col: str | None = None,
    min_sec: float = 0.4,
    max_sec: float = 29.5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Hugging Face の一般日本語実音声データセット（例: reazon-research/reazonspeech）を
    ストリーミング取得してローカル 16kHz FLAC + manifest.jsonl へキャッシュする。
    DataLoader のマルチワーカー読み込みを高速・安定化させる目的。
    """
    if target_count <= 0:
        return []
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "cache_meta.json"
    manifest_path = cache_dir / "manifest.jsonl"
    audio_dir = cache_dir / "audio"

    buffer_size = min(2000, max(200, target_count))
    expected_meta = {
        "dataset_name": dataset_name,
        "dataset_config": dataset_config,
        "split": split,
        "seed": seed,
        "buffer_size": buffer_size,
        "audio_col": audio_col,
        "text_col": text_col,
        "min_sec": min_sec,
        "max_sec": max_sec,
    }

    existing_rows: list[dict[str, Any]] = []
    if meta_path.exists() and manifest_path.exists():
        try:
            saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if saved_meta == expected_meta:
                existing_rows = load_jsonl(manifest_path)
                if any(not Path(r["audio"]).is_file() for r in existing_rows):
                    existing_rows = []
                if len(existing_rows) >= target_count:
                    print(
                        f"[real speech] reusing cached {target_count}/{len(existing_rows)} "
                        f"samples from {cache_dir}"
                    )
                    return existing_rows[:target_count]
                print(
                    f"[real speech] cache has {len(existing_rows)}/{target_count}; "
                    f"fetching additional samples..."
                )
        except Exception:
            existing_rows = []

    try:
        from datasets import Audio, load_dataset
    except ImportError as e:
        raise ImportError(
            "datasets is required to load Hugging Face real speech datasets. "
            "Install via `pip install datasets` or set --real-speech-ratio 0."
        ) from e

    load_kwargs: dict[str, Any] = {
        "split": split,
        "streaming": True,
    }
    sig = inspect.signature(load_dataset).parameters
    if "trust_remote_code" in sig:
        load_kwargs["trust_remote_code"] = True

    print(
        f"[real speech] loading HF dataset={dataset_name} "
        f"config={dataset_config} split={split} (target={target_count}) ..."
    )
    if dataset_config:
        ds = load_dataset(dataset_name, dataset_config, **load_kwargs)
    else:
        ds = load_dataset(dataset_name, **load_kwargs)

    # streaming shuffle で先頭偏りを抑える
    if hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=seed, buffer_size=buffer_size)

    detected_audio_col = audio_col
    detected_text_col = text_col

    if detected_audio_col:
        try:
            ds = ds.cast_column(detected_audio_col, Audio(sampling_rate=16000))
        except Exception:
            pass

    rows = list(existing_rows)
    seen_texts = {r["text"] for r in rows}
    idx = len(rows)

    # 条件が変わった場合は別の場所に取得し、終わるまで以前の一覧と音声を残す。
    out_manifest = manifest_path
    if not existing_rows and manifest_path.exists():
        key = hashlib.sha256(json.dumps(expected_meta, sort_keys=True).encode()).hexdigest()[:12]
        audio_dir = cache_dir / f"audio_{key}"
        out_manifest = audio_dir / "manifest.jsonl"
    audio_dir.mkdir(exist_ok=True)
    with out_manifest.open("a" if existing_rows else "w", encoding="utf-8") as fout:
        for sample in ds:
            if detected_text_col is None:
                for cand in ("transcription", "sentence", "text", "raw_transcription"):
                    if cand in sample:
                        detected_text_col = cand
                        break
                if detected_text_col is None:
                    raise KeyError(
                        f"Could not detect text column in {list(sample.keys())}. "
                        "Specify --real-speech-text-col."
                    )

            if detected_audio_col is None:
                for cand in ("audio", "speech", "wav"):
                    if cand in sample:
                        detected_audio_col = cand
                        break
                if detected_audio_col is None:
                    raise KeyError(
                        f"Could not detect audio column in {list(sample.keys())}. "
                        "Specify --real-speech-audio-col."
                    )

            raw_text = sample.get(detected_text_col)
            if not isinstance(raw_text, str):
                continue
            text = raw_text.strip()
            if not text or text in seen_texts:
                continue

            try:
                arr, sr = _extract_audio_array_and_sr(sample[detected_audio_col])
                if arr.ndim == 2:
                    arr = arr.mean(axis=1)
                arr_16k = resample_to_16k(arr, sr)
            except Exception as e:
                print(f"[real speech WARN] skip sample due to decode error: {e}")
                continue

            dur = len(arr_16k) / 16000.0
            if dur < min_sec or dur > max_sec:
                continue

            arr_16k = np.clip(arr_16k, -1.0, 1.0)
            wav_name = f"real_{idx:06d}.flac"
            out_wav = audio_dir / wav_name
            sf.write(str(out_wav), arr_16k, 16000, format="FLAC", subtype="PCM_16")

            row = {
                "id": f"real_{idx:06d}",
                "audio": str(out_wav.resolve()),
                "text": text,
                "duration": round(dur, 4),
                "source": f"real:{dataset_name}",
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            seen_texts.add(text)
            idx += 1

            if idx % 250 == 0 or len(rows) == target_count:
                print(f"  [real speech] cached {len(rows)}/{target_count}")
            if len(rows) >= target_count:
                break

    if out_manifest != manifest_path:
        # 途中で止まっても、新しい一覧を以前の条件で再利用させない。
        meta_path.unlink(missing_ok=True)
        out_manifest.replace(manifest_path)
    meta_path.write_text(json.dumps(expected_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if len(rows) < target_count:
        print(
            f"[real speech WARN] requested {target_count} samples, "
            f"but only {len(rows)} were available."
        )

    return rows[:target_count]


def build_mixed_train_rows(
    domain_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ratio = float(args.real_speech_ratio)
    if not 0.0 <= ratio < 1.0:
        raise ValueError("--real-speech-ratio must be in [0, 1)")
    if not domain_rows:
        raise ValueError("Empty domain training set")
    if ratio == 0.0:
        return domain_rows, {"domain": len(domain_rows), "real": 0, "real_source": None}

    target_real = max(1, int(round(len(domain_rows) * (ratio / (1.0 - ratio)))))

    if args.real_speech_jsonl:
        # 専用ルートを指定した場合、Dataset 側で --audio-root を重ねない。
        real_root = Path(args.real_speech_audio_root).resolve() if args.real_speech_audio_root else None
        raw_real = load_jsonl(args.real_speech_jsonl)
        if not raw_real:
            raise ValueError(f"Empty real speech manifest: {args.real_speech_jsonl}")
        real_source = {"jsonl": str(args.real_speech_jsonl)}
        rng = random.Random(args.seed)
        rng.shuffle(raw_real)
        real_rows = []
        for r in raw_real[:target_real]:
            copied = dict(r)
            if not isinstance(r.get("audio"), str) or not r["audio"].strip():
                raise ValueError(f"Missing audio path in {args.real_speech_jsonl}")
            copied["audio"] = resolve_audio_path(r["audio"], real_root)
            copied.setdefault("source", "real:local_jsonl")
            real_rows.append(copied)
        print(f"[real speech] loaded {len(real_rows)} samples from {args.real_speech_jsonl}")
    else:
        real_source = {
            "dataset_name": args.real_speech_dataset,
            "dataset_config": args.real_speech_config or None,
            "split": args.real_speech_split,
        }
        try:
            real_rows = prepare_hf_real_speech_cache(
                **real_source,
                target_count=target_real,
                cache_dir=Path(args.real_speech_cache_dir),
                audio_col=args.real_speech_audio_col,
                text_col=args.real_speech_text_col,
                seed=args.seed,
            )
            if not real_rows:
                raise RuntimeError("Primary real speech dataset returned 0 valid samples.")
        except Exception as primary_err:
            if not args.real_speech_fallback_dataset:
                raise
            print(
                f"[real speech WARN] primary dataset ({args.real_speech_dataset}) failed: {primary_err}\n"
                f"[real speech] falling back to {args.real_speech_fallback_dataset} "
                f"(config={args.real_speech_fallback_config}, split={args.real_speech_fallback_split})"
            )
            fb_cache = Path(args.real_speech_cache_dir) / "fallback"
            real_source = {
                "dataset_name": args.real_speech_fallback_dataset,
                "dataset_config": args.real_speech_fallback_config or None,
                "split": args.real_speech_fallback_split,
            }
            real_rows = prepare_hf_real_speech_cache(
                **real_source,
                target_count=target_real,
                cache_dir=fb_cache,
                audio_col=None,
                text_col=None,
                seed=args.seed,
            )
            if not real_rows:
                raise RuntimeError("Fallback real speech dataset returned 0 valid samples.")

    mixed = list(domain_rows) + list(real_rows)
    random.Random(args.seed).shuffle(mixed)
    actual_ratio = len(real_rows) / max(1, len(mixed))
    print(
        f"[mix] domain={len(domain_rows)}, real={len(real_rows)}, "
        f"total={len(mixed)} (real ratio={actual_ratio:.1%})"
    )
    return mixed, {"domain": len(domain_rows), "real": len(real_rows), "real_source": real_source}


# ============================================================
# Dataset & Collator
# ============================================================

class WhisperColabDataset(TorchDataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        processor: WhisperProcessor,
        audio_root: Path | None = None,
        is_train: bool = False,
        augmenter: Any | None = None,
        max_label_length: int = 448,
    ) -> None:
        self.rows = rows
        self.processor = processor
        self.audio_root = audio_root
        self.is_train = is_train
        self.augmenter = augmenter if is_train else None
        self.max_label_length = max_label_length

        if not rows:
            raise ValueError("Empty training or validation set")
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or any(
                not isinstance(row.get(key), str) or not row[key].strip() for key in ("audio", "text")
            ):
                raise ValueError(f"Row {i} must contain non-empty 'audio' and 'text' strings")

    def __len__(self) -> int:
        return len(self.rows)

    def _tokenize(self, row: dict[str, Any], audio_path: str) -> list[int]:
        labels = self.processor.tokenizer(row["text"].strip(), truncation=False).input_ids
        # 先頭の開始トークンは collator が外すため、上限に数えない。
        if len(labels) - 1 > self.max_label_length:
            raise ValueError(
                f"Too many label tokens ({len(labels) - 1} > {self.max_label_length}): {audio_path}"
            )
        return labels

    def check_lengths(self) -> None:
        """学習の途中で止まらないよう、音声のヘッダと教師文の長さを先に全件調べる。"""
        extractor = self.processor.feature_extractor
        for row in self.rows:
            audio_path = resolve_audio_path(row["audio"], self.audio_root)
            try:
                info = sf.info(audio_path)
            except Exception as e:
                raise ValueError(f"Could not read audio: {audio_path}") from e
            if not 0 < info.frames * extractor.sampling_rate <= extractor.n_samples * info.samplerate:
                raise ValueError(f"Invalid audio length {info.duration:.3f}s: {audio_path}")
            self._tokenize(row, audio_path)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        audio_path = resolve_audio_path(row["audio"], self.audio_root)
        audio = load_audio_16k(audio_path)

        # Whisper の窓からはみ出すと、語尾の音声が欠けたまま全文を学習してしまう。
        max_samples = self.processor.feature_extractor.n_samples
        if not 0 < len(audio) <= max_samples:
            raise ValueError(f"Invalid audio length {len(audio)} (limit {max_samples}): {audio_path}")
        if self.augmenter is not None:
            augmented = self.augmenter(samples=audio.copy(), sample_rate=16000)
            if 0 < len(augmented) <= max_samples:
                audio = np.clip(np.asarray(augmented, dtype=np.float32), -1.0, 1.0)

        # Whisper feature_extractor は 30 秒窓にパディングする
        input_features = self.processor.feature_extractor(
            audio,
            sampling_rate=16000,
        ).input_features[0]

        return {
            "input_features": input_features,
            "labels": self._tokenize(row, audio_path),
        }


# ============================================================
# Model / Encoder Freeze / Decoder-Only LoRA
# ============================================================

def _supports_native_bf16() -> bool:
    supports = torch.cuda.is_bf16_supported
    if "including_emulation" in inspect.signature(supports).parameters:
        return supports(including_emulation=False)
    return supports()


def resolve_dtype_mode(requested: str) -> tuple[str, torch.dtype, bool, bool]:
    """
    --model-dtype {auto,bf16,fp16,fp32} を解決し、
    (mode_name, load_torch_dtype, use_fp16_trainer, use_bf16_trainer) を返す。
    """
    if requested == "auto":
        if torch.cuda.is_available():
            if _supports_native_bf16():
                requested = "bf16"
            else:
                requested = "fp16"
        else:
            requested = "fp32"

    if requested == "bf16":
        return "bf16", torch.bfloat16, False, True
    if requested == "fp16":
        return "fp16", torch.float16, True, False
    return "fp32", torch.float32, False, False


def build_decoder_only_target_regex(target_modules: list[str]) -> str:
    """
    Whisper の Decoder 層のみにマッチする正規表現を構築する。
    例: model.decoder.layers.0.self_attn.q_proj / encoder_attn.v_proj にはマッチし、
        model.encoder.* には一切マッチしない。
    """
    escaped = "|".join(re.escape(m.strip()) for m in target_modules if m.strip())
    if not escaped:
        raise ValueError("target_modules must not be empty")
    return rf"^.*\.decoder\..*\.({escaped})$"


def load_and_prepare_model(
    args: argparse.Namespace,
    load_dtype: torch.dtype,
    use_fp16_trainer: bool,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    print(f"loading base model: {args.model_name} (dtype={load_dtype})")
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=load_dtype,
    )
    model.config.use_cache = False

    # SpecAugment（train 時のみ WhisperEncoder 内で自動適用され、eval 時は自動でオフ）
    if not args.no_spec_augment:
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = args.mask_time_prob
        model.config.mask_time_length = args.mask_time_length
        model.config.mask_feature_prob = args.mask_feature_prob
        model.config.mask_feature_length = args.mask_feature_length
        print(
            f"SpecAugment enabled: time=({args.mask_time_prob}, len={args.mask_time_length}), "
            f"feature=({args.mask_feature_prob}, len={args.mask_feature_length})"
        )
    else:
        model.config.apply_spec_augment = False

    model.generation_config.language = args.language
    model.generation_config.task = args.task
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []

    # 1) 全パラメータ凍結 + Encoder 完全凍結（LoRA 挿入前に行う）
    model.requires_grad_(False)
    model.model.encoder.requires_grad_(False)

    # 2) gradient checkpointing と凍結入力の互換性確保
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    # 3) Decoder 限定 LoRA 適用
    target_regex = build_decoder_only_target_regex(args.target_modules)
    print(f"LoRA target_modules (Decoder-only regex): {target_regex}")

    lora_kwargs: dict[str, Any] = {
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": target_regex,
        "bias": "none",
    }
    lora_sig = inspect.signature(LoraConfig.__init__).parameters
    if "exclude_modules" in lora_sig:
        lora_kwargs["exclude_modules"] = r"^.*\.encoder\..*$"

    lora_config = LoraConfig(**lora_kwargs)
    peft_model = get_peft_model(model, lora_config)

    # 念のため Encoder 側を再確認して凍結
    peft_model.base_model.model.model.encoder.requires_grad_(False)

    # FP16 AMP 学習（T4 等）では LoRA 学習対象パラメータを FP32 に保ち、
    # GradScaler の "Attempting to unscale FP16 gradients" エラーを防ぐ
    if use_fp16_trainer:
        for param in peft_model.parameters():
            if param.requires_grad:
                param.data = param.data.float()

    # 厳密検証: Encoder に学習対象パラメータがゼロであり、Decoder のみに LoRA があること
    trainable_names: list[str] = []
    encoder_trainable: list[str] = []
    trainable_params = 0
    total_params = 0
    for name, param in peft_model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_names.append(name)
            trainable_params += param.numel()
            if ".model.encoder." in name:
                encoder_trainable.append(name)

    if not trainable_names:
        raise RuntimeError(
            f"No trainable LoRA parameters found! Check target regex: {target_regex}"
        )
    if encoder_trainable:
        raise AssertionError(
            f"Encoder must be completely frozen, but found trainable encoder params: "
            f"{encoder_trainable[:5]}"
        )

    peft_model.print_trainable_parameters()
    print(
        f"Verified: Encoder 100% frozen | Decoder-only LoRA tensors={len(trainable_names)} "
        f"| trainable={trainable_params:,} / {total_params:,} "
        f"({trainable_params / total_params * 100:.4f}%)"
    )

    lora_info = {
        "target_regex": target_regex,
        "trainable_tensors": len(trainable_names),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "encoder_trainable_params": 0,
    }
    return peft_model, lora_info


# ============================================================
# TrainingArguments
# ============================================================

def build_training_args(
    args: argparse.Namespace,
    use_fp16: bool,
    use_bf16: bool,
) -> Seq2SeqTrainingArguments:
    params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters

    kwargs: dict[str, Any] = {
        "output_dir": args.output_dir,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": args.lr_scheduler_type,
        "max_grad_norm": args.max_grad_norm,
        "num_train_epochs": args.num_train_epochs,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "gradient_checkpointing": args.gradient_checkpointing,
        "eval_steps": args.eval_steps,
        "save_steps": args.save_steps,
        "logging_steps": args.logging_steps,
        "save_total_limit": args.save_total_limit,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "predict_with_generate": False,
        "generation_max_length": args.generation_max_length,
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "report_to": args.report_to,
        "seed": args.seed,
        "dataloader_num_workers": args.num_workers,
        "dataloader_pin_memory": torch.cuda.is_available(),
    }

    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "steps"
    else:
        kwargs["evaluation_strategy"] = "steps"

    if "save_strategy" in params:
        kwargs["save_strategy"] = "steps"

    if args.gradient_checkpointing and "gradient_checkpointing_kwargs" in params:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    if args.max_steps is not None and args.max_steps > 0:
        kwargs["max_steps"] = args.max_steps

    return Seq2SeqTrainingArguments(**kwargs)


def resolve_resume_checkpoint(resume_arg: str | None, output_dir: str) -> str | None:
    if not resume_arg:
        return None
    if resume_arg.lower() == "auto":
        out_path = Path(output_dir)
        if out_path.is_dir():
            last = get_last_checkpoint(str(out_path))
            if last:
                print(f"[resume] auto-detected checkpoint: {last}")
                return last
        print("[resume] auto specified, but no existing checkpoint found; starting fresh.")
        return None
    ckpt = Path(resume_arg)
    if not ckpt.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {ckpt}")
    print(f"[resume] resuming from: {ckpt}")
    return str(ckpt)


def print_cuda_info() -> None:
    print("=== Hardware / Environment ===")
    print("torch          :", torch.__version__)
    print("cuda available :", torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print("device         :", props.name)
        print("vram (GB)      :", round(props.total_memory / (1024**3), 2))
        print("native bf16    :", _supports_native_bf16())


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Colab Whisper Decoder-only LoRA training with augmentation and real-speech mixing."
    )

    # Data
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--valid-jsonl", required=True)
    parser.add_argument(
        "--audio-root",
        default=None,
        help="Root directory to resolve relative 'audio' paths in manifests (e.g. /content/dataset).",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-valid-samples", type=int, default=None)

    # Model
    parser.add_argument("--model-name", default="openai/whisper-large-v3")
    parser.add_argument("--language", default="Japanese")
    parser.add_argument("--task", default="transcribe")
    parser.add_argument(
        "--model-dtype",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Model/training precision. 'auto' picks bf16 on L4/A100, fp16 on T4, fp32 on CPU.",
    )

    # LoRA (Decoder-only)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument(
        "--target-modules",
        nargs="+",
        default=["q_proj", "v_proj"],
        help="Linear module suffixes inside Whisper Decoder to attach LoRA (default: q_proj v_proj).",
    )

    # Audio Augmentation & SpecAugment (train only)
    parser.add_argument("--no-augment", action="store_true", help="Disable audiomentations.")
    parser.add_argument(
        "--aug-profile",
        choices=["fast_quiet", "v1_default"],
        default="fast_quiet",
        help="Augmentation preset: 'fast_quiet' (TailFadeAugment+noise+fast TimeStretch) or 'v1_default'.",
    )
    parser.add_argument("--time-stretch-min", type=float, default=None, help="Override TimeStretch min_rate.")
    parser.add_argument("--time-stretch-max", type=float, default=None, help="Override TimeStretch max_rate.")
    parser.add_argument("--time-stretch-p", type=float, default=None, help="Override TimeStretch probability.")
    parser.add_argument(
        "--aug-prob-scale",
        type=float,
        default=1.0,
        help="Multiplier for audiomentations probabilities.",
    )
    parser.add_argument(
        "--noise-dir",
        default=None,
        help="Optional directory of background noise WAV/FLAC files for AddBackgroundNoise.",
    )
    parser.add_argument("--no-spec-augment", action="store_true", help="Disable Whisper SpecAugment.")
    parser.add_argument("--mask-time-prob", type=float, default=0.05)
    parser.add_argument("--mask-time-length", type=int, default=10)
    parser.add_argument("--mask-feature-prob", type=float, default=0.04)
    parser.add_argument("--mask-feature-length", type=int, default=10)

    # General Japanese real speech mixing
    parser.add_argument(
        "--real-speech-ratio",
        type=float,
        default=0.12,
        help="Target ratio of general Japanese real speech in train set (default: 0.12; 0 to disable).",
    )
    parser.add_argument(
        "--real-speech-dataset",
        default="reazon-research/reazonspeech",
        help="Primary Hugging Face dataset ID for real Japanese speech (conversational preferred).",
    )
    parser.add_argument(
        "--real-speech-config",
        default="tiny",
        help="Primary Hugging Face dataset config name (e.g. tiny / small; pass '' if none).",
    )
    parser.add_argument("--real-speech-split", default="train")
    parser.add_argument("--real-speech-audio-col", default=None)
    parser.add_argument("--real-speech-text-col", default=None)
    parser.add_argument(
        "--real-speech-fallback-dataset",
        default="google/fleurs",
        help="Fallback HF dataset if primary fails on Colab (default: google/fleurs; pass '' to disable).",
    )
    parser.add_argument("--real-speech-fallback-config", default="ja_jp")
    parser.add_argument("--real-speech-fallback-split", default="train")
    parser.add_argument(
        "--real-speech-cache-dir",
        default="work/real_speech_cache",
        help="Local cache directory for downloaded 16kHz real speech FLACs.",
    )
    parser.add_argument(
        "--real-speech-jsonl",
        default=None,
        help="Optional local JSONL of real Japanese speech instead of downloading from HF.",
    )
    parser.add_argument("--real-speech-audio-root", default=None,
                        help="Root for --real-speech-jsonl audio. Relative to the current directory, not --audio-root.")
    parser.add_argument(
        "--dry-run-lora",
        action="store_true",
        help="Load model, attach Decoder-only LoRA, print verified param stats, and exit without training.",
    )

    # Training hyperparameters (Colab GPU defaults)
    parser.add_argument("--num-train-epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)

    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--save-total-limit", type=int, default=4)
    parser.add_argument("--generation-max-length", type=int, default=225)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")

    # Runtime / Resume
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Checkpoint path to resume from, or 'auto' to pick latest checkpoint in --output-dir.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-to", default="none")

    args = parser.parse_args()
    # Trainer の初期化より先に LoRA の乱数重みが作られる。
    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    print_cuda_info()

    dtype_mode, load_dtype, use_fp16, use_bf16 = resolve_dtype_mode(args.model_dtype)
    print(f"resolved dtype : {dtype_mode} (load={load_dtype}, fp16={use_fp16}, bf16={use_bf16})")

    if args.dry_run_lora:
        print("\n=== Dry-run LoRA Verification ===")
        _, lora_info = load_and_prepare_model(args, load_dtype, use_fp16)
        print("dry-run summary:", json.dumps(lora_info, ensure_ascii=False, indent=2))
        return

    # LoRA の検証だけなら Trainer とそのデータセット依存は不要。
    from transformers import Seq2SeqTrainer

    print("\n=== Processor ===")
    processor = WhisperProcessor.from_pretrained(
        args.model_name,
        language=args.language,
        task=args.task,
    )

    print("\n=== Dataset ===")
    audio_root = Path(args.audio_root) if args.audio_root else None
    domain_train_rows = load_jsonl(args.train_jsonl)
    valid_rows = load_jsonl(args.valid_jsonl)

    if args.max_train_samples is not None:
        domain_train_rows = domain_train_rows[: args.max_train_samples]
    if args.max_valid_samples is not None:
        valid_rows = valid_rows[: args.max_valid_samples]

    train_rows, mix_counts = build_mixed_train_rows(domain_train_rows, args)

    resume_ckpt = resolve_resume_checkpoint(args.resume_from_checkpoint, args.output_dir)
    run_config_path = Path(args.output_dir) / "run_config.json"
    if resume_ckpt and run_config_path.is_file():
        previous = json.loads(run_config_path.read_text(encoding="utf-8"))
        if "real_speech_source" not in previous:
            print("[resume WARN] the previous real speech source was not recorded and cannot be compared.")
        elif previous["real_speech_source"] != mix_counts["real_source"]:
            raise ValueError(
                f"The real speech source changed from {previous['real_speech_source']} "
                f"to {mix_counts['real_source']}. Use a new --output-dir, or restore the previous source."
            )

    augmenter = None
    if not args.no_augment:
        augmenter = build_train_augmenter(
            noise_dir=args.noise_dir,
            prob_scale=args.aug_prob_scale,
            profile=args.aug_profile,
            time_stretch_min=args.time_stretch_min,
            time_stretch_max=args.time_stretch_max,
            time_stretch_p=args.time_stretch_p,
        )
        print(f"audio augmentation: ENABLED (train only, profile={args.aug_profile})")
    else:
        print("audio augmentation: DISABLED")

    train_ds = WhisperColabDataset(
        rows=train_rows,
        processor=processor,
        audio_root=audio_root,
        is_train=True,
        augmenter=augmenter,
    )
    valid_ds = WhisperColabDataset(
        rows=valid_rows,
        processor=processor,
        audio_root=audio_root,
        is_train=False,
        augmenter=None,
    )
    print(f"train samples : {len(train_ds)} (domain={mix_counts['domain']}, real={mix_counts['real']})")
    print(f"valid samples : {len(valid_ds)} (clean domain validation)")
    train_ds.check_lengths()
    valid_ds.check_lengths()

    print("\n=== Model & Decoder-Only LoRA ===")
    model, lora_info = load_and_prepare_model(args, load_dtype, use_fp16)

    # 実行設定を保存
    run_config = {
        "args": vars(args),
        "resolved_dtype": dtype_mode,
        "real_speech_source": mix_counts["real_source"],
        "dataset_counts": {
            "train_total": len(train_ds),
            "train_domain": mix_counts["domain"],
            "train_real": mix_counts["real"],
            "valid_total": len(valid_ds),
        },
        "lora_info": lora_info,
    }
    run_config_path.write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    decoder_start_token_id = resolve_decoder_start_token_id(model, processor.tokenizer)
    print(f"decoder_start_token_id: {decoder_start_token_id}")
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=decoder_start_token_id,
    )
    training_args = build_training_args(args, use_fp16=use_fp16, use_bf16=use_bf16)

    trainer_kwargs: dict[str, Any] = {
        "args": training_args,
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": valid_ds,
        "data_collator": data_collator,
    }
    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__).parameters
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = processor.feature_extractor
    else:
        trainer_kwargs["tokenizer"] = processor.feature_extractor

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    print("\n=== Train ===")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    print("\n=== Save Final Adapter ===")
    trainer.model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"saved adapter + processor to: {args.output_dir}")


if __name__ == "__main__":
    main()
