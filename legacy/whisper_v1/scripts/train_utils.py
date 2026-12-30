#!/usr/bin/env python3
"""
学習用の軽量ユーティリティ（torch / transformers / peft に非依存）。

- DataCollatorSpeechSeq2SeqWithPadding:
    labels 先頭の開始トークン除去を decoder_start_token_id（<|startoftranscript|>）で判定する。
    Whisper の tokenizer.bos_token_id は <|endoftext|> のため、これと比較すると SOT が除去されず
    decoder 入力が [SOT, SOT, ja, transcribe, ...] になってしまう。
- TailFadeAugment:
    前半〜中盤は元の音量を保ち、指定地点から語尾にかけて滑らかに減衰させる波形変換。

依存は Python 標準ライブラリと numpy のみ（audiomentations があればその基底クラスを継承する）。
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np

SOT_TOKEN = "<|startoftranscript|>"


# ============================================================
# Data Collator
# ============================================================

def resolve_decoder_start_token_id(model: Any, tokenizer: Any) -> int:
    """model.config.decoder_start_token_id を優先し、無ければ tokenizer から SOT の ID を引く。"""
    config = getattr(model, "config", None)
    token_id = getattr(config, "decoder_start_token_id", None)
    if token_id is None:
        token_id = tokenizer.convert_tokens_to_ids(SOT_TOKEN)
    if token_id is None:
        raise ValueError("Could not resolve decoder_start_token_id (<|startoftranscript|>).")
    return int(token_id)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Whisper 用 Seq2Seq コレータ。

    labels は tokenizer により [SOT, ja, transcribe, notimestamps, ..., EOT] で作られる。
    モデルは labels を右シフトして先頭に decoder_start_token_id（SOT）を付けるため、
    labels 側の先頭 SOT を 1 つだけ除去して二重付与を防ぐ。
    """

    processor: Any
    decoder_start_token_id: int
    return_tensors: str = "pt"

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors=self.return_tensors)

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors=self.return_tensors)

        input_ids = labels_batch["input_ids"]
        attention_mask = labels_batch["attention_mask"]

        # torch.Tensor / np.ndarray の両方で動く書き方（torch を import しない）
        labels = input_ids.clone() if hasattr(input_ids, "clone") else np.array(input_ids, copy=True)
        labels[attention_mask != 1] = -100

        if labels.shape[1] > 0 and bool((labels[:, 0] == self.decoder_start_token_id).all()):
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


# ============================================================
# Tail Fade Augmentation
# ============================================================

try:  # audiomentations があれば Compose / 確率 p にそのまま乗せる
    from audiomentations.core.transforms_interface import BaseWaveformTransform as _WaveformBase

    _HAS_AUDIOMENTATIONS = True
except Exception:  # pragma: no cover - audiomentations 未導入環境
    _HAS_AUDIOMENTATIONS = False

    class _WaveformBase:  # type: ignore[no-redef]
        """audiomentations 未導入時の最小互換基底クラス。"""

        supports_multichannel = True

        def __init__(self, p: float = 0.5) -> None:
            if not 0.0 <= p <= 1.0:
                raise ValueError("p must be in [0, 1]")
            self.p = p
            self.parameters: dict[str, Any] = {"should_apply": None}
            self.are_parameters_frozen = False

        def randomize_parameters(self, samples: np.ndarray, sample_rate: int) -> None:
            self.parameters["should_apply"] = random.random() < self.p

        def __call__(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
            if not self.are_parameters_frozen:
                self.randomize_parameters(samples, sample_rate)
            if self.parameters["should_apply"] and samples.shape[-1] > 0:
                return self.apply(samples, sample_rate)
            return samples


def tail_fade_gain_curve(
    num_samples: int,
    keep_fraction: float,
    head_gain_db: float,
    tail_gain_db: float,
) -> np.ndarray:
    """keep_fraction 地点までは head_gain_db 一定、そこから末尾へ dB 線形で tail_gain_db まで下げる振幅倍率。"""
    if num_samples <= 0:
        return np.ones(0, dtype=np.float32)
    keep_fraction = float(np.clip(keep_fraction, 0.0, 1.0))
    start = min(num_samples - 1, int(round(num_samples * keep_fraction)))
    gain_db = np.full(num_samples, head_gain_db, dtype=np.float64)
    fade_len = num_samples - start
    gain_db[start:] = np.linspace(head_gain_db, tail_gain_db, num=fade_len, dtype=np.float64)
    return (10.0 ** (gain_db / 20.0)).astype(np.float32)


class TailFadeAugment(_WaveformBase):
    """
    語尾減衰の再現用波形変換。

    - 前半〜中盤（全体の min_keep_fraction〜max_keep_fraction 地点まで）は head_gain（-2〜0 dB）を維持
    - それ以降から語尾にかけて tail_gain（-18〜-10 dB）へ dB 線形で滑らかに減衰
    """

    supports_multichannel = True

    def __init__(
        self,
        min_keep_fraction: float = 0.4,
        max_keep_fraction: float = 0.7,
        min_head_gain_db: float = -2.0,
        max_head_gain_db: float = 0.0,
        min_tail_gain_db: float = -18.0,
        max_tail_gain_db: float = -10.0,
        p: float = 0.5,
    ) -> None:
        super().__init__(p=p)
        if not 0.0 <= min_keep_fraction <= max_keep_fraction <= 1.0:
            raise ValueError("Require 0 <= min_keep_fraction <= max_keep_fraction <= 1")
        if min_head_gain_db > max_head_gain_db or min_tail_gain_db > max_tail_gain_db:
            raise ValueError("min gain must not exceed max gain")
        self.min_keep_fraction = min_keep_fraction
        self.max_keep_fraction = max_keep_fraction
        self.min_head_gain_db = min_head_gain_db
        self.max_head_gain_db = max_head_gain_db
        self.min_tail_gain_db = min_tail_gain_db
        self.max_tail_gain_db = max_tail_gain_db

    def randomize_parameters(self, samples: np.ndarray, sample_rate: int) -> None:
        super().randomize_parameters(samples, sample_rate)
        if self.parameters["should_apply"]:
            self.parameters["keep_fraction"] = random.uniform(self.min_keep_fraction, self.max_keep_fraction)
            self.parameters["head_gain_db"] = random.uniform(self.min_head_gain_db, self.max_head_gain_db)
            self.parameters["tail_gain_db"] = random.uniform(self.min_tail_gain_db, self.max_tail_gain_db)

    def apply(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        return self.apply_fade(
            samples,
            keep_fraction=self.parameters["keep_fraction"],
            head_gain_db=self.parameters["head_gain_db"],
            tail_gain_db=self.parameters["tail_gain_db"],
        )

    @staticmethod
    def apply_fade(
        samples: np.ndarray,
        keep_fraction: float,
        head_gain_db: float,
        tail_gain_db: float,
    ) -> np.ndarray:
        """パラメータを直接指定して適用する（audiomentations 不要・決定的）。"""
        samples = np.asarray(samples, dtype=np.float32)
        curve = tail_fade_gain_curve(samples.shape[-1], keep_fraction, head_gain_db, tail_gain_db)
        return (samples * curve).astype(np.float32)
