"""Tiny CPU-only regression tests. No pretrained weights, real audio or network."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("soundfile")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_colab_lora as train  # noqa: E402


def test_seed_reproduces_decoder_only_lora(tmp_path, monkeypatch):
    config = transformers.WhisperConfig(
        vocab_size=32, d_model=8, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=1, decoder_attention_heads=1,
        encoder_ffn_dim=16, decoder_ffn_dim=16, max_source_positions=8,
        max_target_positions=8, num_mel_bins=4,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=3,
    )
    model_cls = train.WhisperForConditionalGeneration
    monkeypatch.setattr(model_cls, "from_pretrained", lambda *a, **kw: model_cls(config))
    original = train.get_peft_model
    initial_weights = []

    def attach(model, lora):
        result = original(model, lora)
        names = [n for n, p in result.named_parameters() if p.requires_grad]
        assert names and all(".decoder." in n and ".lora_" in n for n in names)
        initial_weights.append(torch.cat([
            p.detach().flatten() for n, p in result.named_parameters() if ".lora_A." in n
        ]))
        return result

    monkeypatch.setattr(train, "get_peft_model", attach)
    for seed in (9, 9, 8):
        monkeypatch.setattr(sys, "argv", [
            "train", "--train-jsonl", "unused", "--valid-jsonl", "unused",
            "--output-dir", str(tmp_path), "--dry-run-lora", "--model-dtype", "fp32",
            "--lora-r", "2", "--target-modules", "q_proj", "k_proj", "v_proj",
            "out_proj", "fc1", "fc2", "--seed", str(seed),
        ])
        train.main()
    assert torch.equal(initial_weights[0], initial_weights[1])
    assert not torch.equal(initial_weights[0], initial_weights[2])


def test_auto_dtype_avoids_emulated_bf16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    assert train.resolve_dtype_mode("auto") == ("fp16", torch.float16, True, False)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)  # old torch
    assert train.resolve_dtype_mode("auto") == ("bf16", torch.bfloat16, False, True)


DOMAIN = {"audio": "domain.flac", "text": "星雲の砦"}


def _mix_args(tmp_path):
    return SimpleNamespace(
        seed=17, real_speech_ratio=0.5, real_speech_jsonl=None, real_speech_audio_root=None,
        real_speech_dataset="primary", real_speech_config="", real_speech_split="train",
        real_speech_cache_dir=tmp_path, real_speech_audio_col=None, real_speech_text_col=None,
        real_speech_fallback_dataset="backup", real_speech_fallback_config="ja",
        real_speech_fallback_split="train",
    )


def test_real_audio_root_not_prefixed_twice(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = _mix_args(tmp_path)
    args.real_speech_audio_root = "general"
    args.real_speech_jsonl = tmp_path / "general.jsonl"
    args.real_speech_jsonl.write_text(json.dumps({"audio": "x.flac", "text": "氷の砦"}), encoding="utf-8")
    rows, _ = train.build_mixed_train_rows([DOMAIN], args)
    paths = {Path(train.resolve_audio_path(r["audio"], Path("bundle"))).resolve() for r in rows}
    assert paths == {tmp_path / "general/x.flac", tmp_path / "bundle/domain.flac"}


@pytest.mark.parametrize("ratio", [-0.1, 0.5])
def test_invalid_ratio_or_empty_local_mix(tmp_path, ratio):
    args = _mix_args(tmp_path)
    args.real_speech_ratio = ratio
    args.real_speech_jsonl = tmp_path / "empty.jsonl"
    args.real_speech_jsonl.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        train.build_mixed_train_rows([DOMAIN], args)


def test_empty_fallback_does_not_silently_train_domain_only(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "prepare_hf_real_speech_cache", lambda **kw: [])
    with pytest.raises(RuntimeError):
        train.build_mixed_train_rows([DOMAIN], _mix_args(tmp_path))


def test_fallback_saved_in_run_config(tmp_path, monkeypatch):
    def fetch(**kwargs):
        if kwargs["dataset_name"] == "primary":
            raise OSError("offline")
        return [{"audio": "b.flac", "text": "風の砦", "source": "real:backup"}]

    monkeypatch.setattr(train, "prepare_hf_real_speech_cache", fetch)
    monkeypatch.setattr(train, "load_jsonl", lambda path: [DOMAIN])
    monkeypatch.setattr(train.WhisperProcessor, "from_pretrained", lambda *a, **kw: SimpleNamespace(tokenizer=None))
    monkeypatch.setattr(train.WhisperColabDataset, "check_lengths", lambda self: None)
    monkeypatch.setattr(train, "load_and_prepare_model", lambda *a: (None, {}))

    class StopBeforeTrainer(Exception):
        pass

    def stop(*args):
        raise StopBeforeTrainer

    monkeypatch.setattr(train, "resolve_decoder_start_token_id", stop)
    monkeypatch.setattr(sys, "argv", [
        "train", "--train-jsonl", "train", "--valid-jsonl", "valid", "--output-dir", str(tmp_path),
        "--real-speech-dataset", "primary", "--real-speech-fallback-dataset", "backup",
        "--real-speech-fallback-config", "ja", "--no-augment",
    ])
    monkeypatch.setitem(vars(sys.modules["transformers"]), "Seq2SeqTrainer", object)
    with pytest.raises(StopBeforeTrainer):
        train.main()
    saved = json.loads((tmp_path / "run_config.json").read_text(encoding="utf-8"))
    assert saved["real_speech_source"] == {"dataset_name": "backup", "dataset_config": "ja", "split": "train"}


def _fake_stream(monkeypatch, samples):
    calls = []

    def load_dataset(name, **kwargs):
        calls.append(name)
        return samples

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Audio=object, load_dataset=load_dataset))
    return calls


AUDIO = {"array": np.zeros(8000, dtype=np.float32), "sampling_rate": 16000}


@pytest.mark.parametrize("change", ["seed", "text_col", "missing_audio"])
def test_cache_requires_matching_settings_and_files(tmp_path, monkeypatch, change):
    calls = _fake_stream(monkeypatch, [{"audio": AUDIO, "text": "雲", "other": "雪"}])
    options = dict(dataset_name="fake", dataset_config=None, split="train", target_count=1, cache_dir=tmp_path)
    rows = train.prepare_hf_real_speech_cache(**options)
    assert train.prepare_hf_real_speech_cache(**options) == rows and len(calls) == 1
    if change == "missing_audio":
        Path(rows[0]["audio"]).unlink()
    else:
        options[change] = 19 if change == "seed" else "other"
    actual = train.prepare_hf_real_speech_cache(**options)
    assert len(calls) == 2
    assert Path(actual[0]["audio"]).is_file()
    assert actual[0]["text"] == ("雪" if change == "text_col" else "雲")


def test_null_hf_text_is_not_a_label(tmp_path, monkeypatch):
    _fake_stream(monkeypatch, [{"audio": AUDIO, "text": None}, {"audio": AUDIO, "text": "霧"}])
    rows = train.prepare_hf_real_speech_cache("fake", None, "train", 1, tmp_path)
    assert rows[0]["text"] == "霧"


def test_cache_stops_after_requested_sample(tmp_path, monkeypatch):
    def stream():
        yield {"audio": AUDIO, "text": "雲"}
        raise OSError("next sample must not be requested")

    _fake_stream(monkeypatch, stream())
    rows = train.prepare_hf_real_speech_cache("fake", None, "train", 1, tmp_path)
    assert rows[0]["text"] == "雲"


@pytest.mark.parametrize("rows", [[], [DOMAIN] * 5 + [{"audio": "x.flac", "text": None}]])
def test_dataset_rejects_empty_or_invalid_late_row(rows):
    with pytest.raises(ValueError):
        train.WhisperColabDataset(rows, processor=None)


def test_slow_augmentation_preserves_full_utterance(monkeypatch):
    raw = np.linspace(0, 0.5, 800, dtype=np.float32)
    monkeypatch.setattr(train, "load_audio_16k", lambda path: raw)

    class Extractor:
        n_samples = 800

        def __call__(self, audio, sampling_rate):
            return SimpleNamespace(input_features=[audio[:self.n_samples]])

    processor = SimpleNamespace(
        feature_extractor=Extractor(), tokenizer=lambda *a, **kw: SimpleNamespace(input_ids=[1, 2])
    )
    dataset = train.WhisperColabDataset(
        [DOMAIN], processor, is_train=True, augmenter=lambda samples, sample_rate: np.repeat(samples, 2),
    )
    np.testing.assert_array_equal(dataset[0]["input_features"], raw)


def test_reject_source_longer_than_window(monkeypatch):
    monkeypatch.setattr(train, "load_audio_16k", lambda path: np.zeros(801, dtype=np.float32))
    class Extractor:
        n_samples = 800

        def __call__(self, audio, sampling_rate):
            return SimpleNamespace(input_features=[audio[:self.n_samples]])

    processor = SimpleNamespace(
        feature_extractor=Extractor(), tokenizer=lambda *a, **kw: SimpleNamespace(input_ids=[1, 2])
    )
    dataset = train.WhisperColabDataset([DOMAIN], processor)
    with pytest.raises(ValueError):
        dataset[0]


@pytest.mark.parametrize("extra", [0, 1])
def test_label_limit_excludes_start_token(monkeypatch, extra):
    monkeypatch.setattr(train, "load_audio_16k", lambda path: np.zeros(800, dtype=np.float32))

    class Extractor:
        n_samples = 800

        def __call__(self, audio, sampling_rate):
            return SimpleNamespace(input_features=[audio])

    def tokenize(text, truncation=False, max_length=None):
        ids = [3, 4, 5, 6, 2] + [2] * extra
        return SimpleNamespace(input_ids=ids[:max_length] if truncation else ids)

    processor = SimpleNamespace(feature_extractor=Extractor(), tokenizer=tokenize)
    data = train.WhisperColabDataset([DOMAIN], processor, max_label_length=4)
    # The collator removes the leading start token before the model sees the labels.
    if not extra:
        assert len(data[0]["labels"]) == 5
    else:
        with pytest.raises(ValueError, match="label"):
            data[0]


@pytest.mark.parametrize("problem", [None, "long_audio", "long_text", "missing"])
def test_lengths_are_checked_before_training(tmp_path, problem):
    rows = [{"audio": f"{i}.flac", "text": "雲"} for i in range(7)]
    for row in rows:
        train.sf.write(tmp_path / row["audio"], np.zeros(800, dtype=np.float32), 16000)
    if problem == "long_audio":
        train.sf.write(tmp_path / "6.flac", np.zeros(801, dtype=np.float32), 16000)
    elif problem == "long_text":
        rows[6]["text"] = "雲" * 6
    elif problem == "missing":
        (tmp_path / "6.flac").unlink()
    processor = SimpleNamespace(
        feature_extractor=SimpleNamespace(n_samples=800, sampling_rate=16000),
        tokenizer=lambda text, **kw: SimpleNamespace(input_ids=list(text)),
    )
    data = train.WhisperColabDataset(rows, processor, tmp_path, max_label_length=4)
    if problem is None:
        data.check_lengths()
    else:
        with pytest.raises(ValueError, match="6.flac"):
            data.check_lengths()


def test_failed_refetch_keeps_previous_cache(tmp_path, monkeypatch):
    options = dict(dataset_name="fake", dataset_config=None, split="train", target_count=2, cache_dir=tmp_path)
    _fake_stream(monkeypatch, [{"audio": AUDIO, "text": "雲"}, {"audio": AUDIO, "text": "雪"}])
    rows = train.prepare_hf_real_speech_cache(**options)
    saved = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    def broken():
        yield {"audio": {"array": np.ones(8000, dtype=np.float32) * 0.1, "sampling_rate": 16000}, "text": "霧"}
        raise OSError("offline")

    _fake_stream(monkeypatch, broken())
    with pytest.raises(OSError):
        train.prepare_hf_real_speech_cache(**options, seed=7)
    assert {p: p.read_bytes() for p in saved} == saved
    calls = _fake_stream(monkeypatch, [])
    assert train.prepare_hf_real_speech_cache(**options) == rows and not calls


def run_main(tmp_path, monkeypatch, source, trainer, check=None):
    out = tmp_path / "run"
    (out / "checkpoint-200").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(train, "load_jsonl", lambda path: [DOMAIN])
    monkeypatch.setattr(train, "build_mixed_train_rows",
                        lambda rows, args: (rows, {"domain": 1, "real": 0, "real_source": source}))
    monkeypatch.setattr(train.WhisperProcessor, "from_pretrained",
                        lambda *a, **kw: SimpleNamespace(tokenizer=None, feature_extractor=None))
    monkeypatch.setattr(train.WhisperColabDataset, "check_lengths", check or (lambda self: None))
    monkeypatch.setattr(train, "load_and_prepare_model", lambda *a: (None, {}))
    monkeypatch.setattr(train, "resolve_decoder_start_token_id", lambda *a: 3)
    monkeypatch.setattr(train, "build_training_args", lambda *a, **kw: None)
    if trainer is None:
        monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace())
    else:
        monkeypatch.setitem(vars(sys.modules["transformers"]), "Seq2SeqTrainer", trainer)
    monkeypatch.setattr(sys, "argv", ["train", "--train-jsonl", "a", "--valid-jsonl", "b", "--output-dir",
                                     str(out), "--no-augment", "--resume-from-checkpoint", "auto"])
    train.main()


@pytest.mark.parametrize("changed", [False, True])
def test_resume_requires_same_real_speech_source(tmp_path, monkeypatch, changed):
    resumed = []

    class Trainer:
        def __init__(self, **kwargs):
            self.model = SimpleNamespace(save_pretrained=lambda path: None)

        def train(self, resume_from_checkpoint):
            resumed.append(resume_from_checkpoint)
            raise InterruptedError

    config = tmp_path / "run/run_config.json"
    config.parent.mkdir()
    config.write_text(json.dumps({"real_speech_source": {"dataset_name": "primary"}}), encoding="utf-8")
    before = config.read_bytes()
    source = {"dataset_name": "backup" if changed else "primary"}
    if changed:
        with pytest.raises(ValueError, match="real speech source"):
            run_main(tmp_path, monkeypatch, source, Trainer)
        assert config.read_bytes() == before and not resumed
    else:
        with pytest.raises(InterruptedError):
            run_main(tmp_path, monkeypatch, source, Trainer)
        assert len(resumed) == 1


def test_length_error_stops_before_loading_model(tmp_path, monkeypatch):
    def check(self):
        if not self.is_train:
            raise ValueError("too long")

    with pytest.raises(ValueError, match="too long"):
        run_main(tmp_path, monkeypatch, None, object, check)
    assert not (tmp_path / "run/run_config.json").exists()


def test_missing_trainer_keeps_previous_run_config(tmp_path, monkeypatch):
    config = tmp_path / "run/run_config.json"
    config.parent.mkdir()
    config.write_text("{}", encoding="utf-8")
    with pytest.raises(ImportError):
        run_main(tmp_path, monkeypatch, None, None)
    assert config.read_text(encoding="utf-8") == "{}"
