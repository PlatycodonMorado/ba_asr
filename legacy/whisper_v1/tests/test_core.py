"""GPU / torch 不要のユニットテスト。"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import eval_labeled_compare as elc  # noqa: E402
from train_utils import (  # noqa: E402
    DataCollatorSpeechSeq2SeqWithPadding,
    TailFadeAugment,
    resolve_decoder_start_token_id,
    tail_fade_gain_curve,
)

# Whisper large-v3 と同じ ID 体系（値そのものはテスト用）
EOT, SOT, JA, TRANSCRIBE, NOTS = 50257, 50258, 50266, 50360, 50364


# ============================================================
# normalize_text
# ============================================================

def test_normalize_nfkc_and_strip():
    # 全角英数 -> 半角小文字、句読点・空白・記号は除去
    assert elc.normalize_text("ＡＢＣ　１２３、テスト！", []) == "abc123テスト"
    # 半角カナは NFKC で全角に合成され、濁点も保持される
    assert elc.normalize_text("ﾀﾞﾝｼﾞｮﾝ", []) == "ダンジョン"


def test_normalize_keeps_dakuten():
    assert elc.normalize_text("ダ", []) == "ダ"
    assert elc.normalize_text("ダ", []) != elc.normalize_text("タ", [])
    # 結合文字の濁点（タ + U+3099）も NFKC で「ダ」になり、消えない
    assert elc.normalize_text("ダ", []) == "ダ"
    # 長音記号は保持
    assert elc.normalize_text("ボーナス", []) == "ボーナス"


def test_replacement_table(tmp_path):
    table = tmp_path / "repl.json"
    table.write_text(
        json.dumps({"replacements": [{"from": "１０００", "to": "千"}, {"from": "ｋ", "to": "キロ"}]}),
        encoding="utf-8",
    )
    pairs = elc.load_replacements(table)
    assert pairs == [("1000", "千"), ("k", "キロ")]
    assert elc.normalize_text("1000ｋ走った。", pairs) == "千キロ走った"


def test_replacement_table_dict_format_skips_underscore_keys(tmp_path):
    table = tmp_path / "repl.json"
    table.write_text(json.dumps({"_comment": "x", "ＥＸ": "エクストラ"}), encoding="utf-8")
    assert elc.load_replacements(table) == [("ex", "エクストラ")]


# ============================================================
# edit distance / CER
# ============================================================

@pytest.mark.parametrize(
    ("ref", "hyp", "expected"),
    [
        ("abc", "abc", (0, 0, 0, 0)),
        ("abc", "abd", (1, 1, 0, 0)),
        ("abc", "abcd", (1, 0, 1, 0)),
        ("abcd", "abc", (1, 0, 0, 1)),
        ("", "ab", (2, 0, 2, 0)),
        ("ab", "", (2, 0, 0, 2)),
        ("kitten", "sitting", (3, 2, 1, 0)),
    ],
)
def test_edit_ops(ref, hyp, expected):
    assert elc.edit_ops(ref, hyp) == expected


def test_cer_value():
    dist, *_ = elc.edit_ops("白銀巨人を倒す", "白銀キョジンを倒す")
    # 「巨」->「キ」「人」->「ョ」置換 + 「ジ」「ン」挿入 = 4
    assert dist == 4
    assert dist / len("白銀巨人を倒す") == pytest.approx(4 / 7)


# ============================================================
# longest-match domain terms
# ============================================================

def _term_pattern(tmp_path, terms):
    path = tmp_path / "terms.json"
    path.write_text(json.dumps({"misc": terms}, ensure_ascii=False), encoding="utf-8")
    return elc.load_domain_term_pattern(path, replacements=[], exclude_categories=set())


def test_longest_match_no_double_count(tmp_path):
    norm_terms, pattern = _term_pattern(tmp_path, ["白銀", "白銀巨人", "巨人"])
    assert norm_terms[0] == "白銀巨人"  # 長い順

    res = elc.count_longest_match_terms("白銀巨人を倒す", "白銀巨人を倒す", pattern)
    assert res["ref_counter"] == {"白銀巨人": 1}
    assert (res["hit"], res["miss"], res["extra"]) == (1, 0, 0)


def test_longest_match_partial_hyp_is_miss_and_extra(tmp_path):
    _, pattern = _term_pattern(tmp_path, ["白銀", "白銀巨人"])
    res = elc.count_longest_match_terms("白銀巨人", "白銀の巨人", pattern)
    assert (res["hit"], res["miss"], res["extra"]) == (0, 1, 1)


def test_term_counts_respect_multiplicity(tmp_path):
    _, pattern = _term_pattern(tmp_path, ["ガンマ"])
    res = elc.count_longest_match_terms("ガンマとガンマ", "ガンマ", pattern)
    assert (res["hit"], res["miss"], res["extra"]) == (1, 1, 0)


def test_excluded_category(tmp_path):
    path = tmp_path / "terms.json"
    path.write_text(json.dumps({"keep": ["アルファ"], "drop": ["ベータ"]}, ensure_ascii=False), encoding="utf-8")
    terms, _ = elc.load_domain_term_pattern(path, replacements=[], exclude_categories={"drop"})
    assert terms == ["アルファ"]


# ============================================================
# sign test
# ============================================================

def test_sign_test_known_values():
    assert elc.sign_test_two_sided(0, 0) == 1.0
    assert elc.sign_test_two_sided(5, 5) == 1.0
    # 10 勝 0 敗: 2 * 0.5^10
    assert elc.sign_test_two_sided(10, 0) == pytest.approx(2 / 1024)
    # 8 勝 2 敗: 2 * P(X>=8), X~Bin(10, 0.5)
    expected = 2 * sum(comb(10, i) for i in range(8, 11)) / 1024
    assert elc.sign_test_two_sided(8, 2) == pytest.approx(expected)
    assert elc.sign_test_two_sided(2, 8) == pytest.approx(expected)


# ============================================================
# Data collator (SOT 二重付与バグの回帰テスト)
# ============================================================

class _FakeTokenizer:
    bos_token_id = EOT  # Whisper と同じく <|endoftext|>
    pad_token_id = EOT

    def pad(self, features, return_tensors="np"):
        max_len = max(len(f["input_ids"]) for f in features)
        ids = np.full((len(features), max_len), self.pad_token_id, dtype=np.int64)
        mask = np.zeros((len(features), max_len), dtype=np.int64)
        for i, f in enumerate(features):
            ids[i, : len(f["input_ids"])] = f["input_ids"]
            mask[i, : len(f["input_ids"])] = 1
        return {"input_ids": ids, "attention_mask": mask}

    def convert_tokens_to_ids(self, token):
        return {"<|startoftranscript|>": SOT}.get(token)


class _FakeFeatureExtractor:
    def pad(self, features, return_tensors="np"):
        return {"input_features": np.stack([np.asarray(f["input_features"]) for f in features])}


class _FakeProcessor:
    tokenizer = _FakeTokenizer()
    feature_extractor = _FakeFeatureExtractor()


def _collate(label_seqs):
    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=_FakeProcessor(), decoder_start_token_id=SOT, return_tensors="np"
    )
    features = [{"input_features": np.zeros((4, 3), dtype=np.float32), "labels": s} for s in label_seqs]
    return collator(features)


def _shift_right(labels, start_id, pad_id):
    """transformers の shift_tokens_right と同じ処理。"""
    shifted = np.zeros_like(labels)
    shifted[:, 1:] = labels[:, :-1]
    shifted[:, 0] = start_id
    shifted[shifted == -100] = pad_id
    return shifted


def test_collator_strips_single_sot():
    seqs = [
        [SOT, JA, TRANSCRIBE, NOTS, 100, 101, EOT],
        [SOT, JA, TRANSCRIBE, NOTS, 200, EOT],
    ]
    batch = _collate(seqs)
    labels = batch["labels"]

    assert labels[0].tolist() == [JA, TRANSCRIBE, NOTS, 100, 101, EOT]
    assert labels[1].tolist() == [JA, TRANSCRIBE, NOTS, 200, EOT, -100]

    decoder_inputs = _shift_right(labels, SOT, EOT)
    assert decoder_inputs[0, :2].tolist() == [SOT, JA]  # [SOT, SOT, ...] にならない
    assert batch["input_features"].shape == (2, 4, 3)


def test_collator_keeps_labels_without_sot():
    batch = _collate([[JA, TRANSCRIBE, 100, EOT]])
    assert batch["labels"][0].tolist() == [JA, TRANSCRIBE, 100, EOT]


def test_resolve_decoder_start_token_id():
    class _Cfg:
        decoder_start_token_id = 123

    class _Model:
        config = _Cfg()

    assert resolve_decoder_start_token_id(_Model(), _FakeTokenizer()) == 123
    assert resolve_decoder_start_token_id(object(), _FakeTokenizer()) == SOT


# ============================================================
# TailFadeAugment
# ============================================================

def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _db(ratio):
    return 20.0 * np.log10(ratio)


def _tone(n=16000):
    t = np.arange(n) / 16000.0
    return (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


def test_gain_curve_shape():
    curve = tail_fade_gain_curve(1000, keep_fraction=0.5, head_gain_db=0.0, tail_gain_db=-20.0)
    assert np.allclose(curve[:500], 1.0)
    assert curve[-1] == pytest.approx(0.1, rel=1e-4)
    assert np.all(np.diff(curve[500:]) <= 0)  # 単調減衰


def test_tail_fade_keeps_head_and_attenuates_tail():
    x = _tone()
    y = TailFadeAugment.apply_fade(x, keep_fraction=0.5, head_gain_db=-1.0, tail_gain_db=-16.0)
    head = slice(0, 7000)
    tail = slice(14000, 16000)
    assert _db(_rms(y[head]) / _rms(x[head])) == pytest.approx(-1.0, abs=0.05)
    assert _db(_rms(y[tail]) / _rms(x[tail])) < -12.0
    assert y.dtype == np.float32


@pytest.mark.parametrize("seed", range(5))
def test_tail_fade_random_params_within_spec(seed):
    import random

    random.seed(seed)
    aug = TailFadeAugment(p=1.0)
    x = _tone()
    y = aug(x, sample_rate=16000)
    params = aug.parameters
    assert 0.4 <= params["keep_fraction"] <= 0.7
    assert -2.0 <= params["head_gain_db"] <= 0.0
    assert -18.0 <= params["tail_gain_db"] <= -10.0

    head = slice(0, int(0.38 * len(x)))
    assert _db(_rms(y[head]) / _rms(x[head])) >= -2.05
    tail = slice(int(0.95 * len(x)), len(x))
    assert _db(_rms(y[tail]) / _rms(x[tail])) < -8.0


def test_tail_fade_p_zero_is_identity():
    x = _tone()
    y = TailFadeAugment(p=0.0)(x, sample_rate=16000)
    assert np.array_equal(x, y)


def test_tail_fade_inside_audiomentations_compose():
    audiomentations = pytest.importorskip("audiomentations")
    compose = audiomentations.Compose([TailFadeAugment(p=1.0)], p=1.0)
    x = _tone()
    y = compose(samples=x, sample_rate=16000)
    head = slice(0, int(0.38 * len(x)))
    tail = slice(int(0.95 * len(x)), len(x))
    assert _db(_rms(y[head]) / _rms(x[head])) >= -2.05
    assert _db(_rms(y[tail]) / _rms(x[tail])) < -8.0
