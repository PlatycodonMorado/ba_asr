"""合成の中断・再開とバンドルの検査。外部モデルや実録音を使わない。"""
import builtins
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import prepare_colab_bundle as bundle  # noqa: E402
import prepare_fast_whisper_synth as fast  # noqa: E402


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def tone(path):
    sf.write(path, np.sin(np.arange(1600) * 0.1) * 0.1, 16000)


@pytest.mark.parametrize("problem", ["id", "audio", "path"])
def test_bundle_rejects_collisions_and_invalid_id(tmp_path, problem):
    tone(tmp_path / "a.flac")
    tone(tmp_path / "b.flac")
    rows = [
        {"id": "a", "text": "アルファ", "audio_file": "a.flac"},
        {"id": "b", "text": "ベータ", "audio_file": "b.flac"},
    ]
    if problem == "id":
        rows[1]["id"] = "a"
    elif problem == "audio":
        rows[1]["audio_file"] = "./a.flac"
    else:
        rows[1]["id"] = "a/b"
    with pytest.raises(ValueError):
        bundle.build_and_dedup_records(rows, tmp_path, "flac")


def test_bundle_dedup_and_group_split(tmp_path):
    rows = []
    for i, text in enumerate(["アルファ😊", "アルファ", "アルファ。", "ベータ", "ガンマ"]):
        tone(tmp_path / f"{i}.flac")
        rows.append(dict(id=str(i), text=text, audio_file=f"{i}.flac", used_emojis=["😊"]))
    records, stats = bundle.build_and_dedup_records(rows, tmp_path, "flac")
    assert stats["exact_duplicates_removed"] == 1
    splits = bundle.group_split(records, train_ratio=0.5, valid_ratio=0.25)
    assert sum(any(r["text"].startswith("アルファ") for r in s) for s in splits.values()) == 1


@pytest.mark.parametrize("case", ["missing", "changed", "overlap"])
def test_plan_requires_bundle_and_uses_only_train(tmp_path, case):
    metadata = tmp_path / "metadata.jsonl"
    write_rows(metadata, [
        dict(id="a", text="アルファ😊", used_emojis=["😊"], audio_file="a.flac"),
        dict(id="b", text="ベータ", audio_file="b.flac"),
    ])
    voices = SCRIPTS.parent / "examples/prompts/example_voice_styles.json"
    archive = tmp_path / "bundle.tar"

    def plan():
        return fast.build_plan(metadata, tmp_path, archive, voices, 2, 1.0, 0.0, 0.0, 42)

    if case == "missing":
        with pytest.raises(FileNotFoundError):
            plan()
    with tarfile.open(archive, "w") as tf:
        valid_key = "a" if case == "overlap" else "b"
        for split, key, label in [("train", "a", "アルファ"), ("valid", valid_key, "ベータ")]:
            data = json.dumps({"id": key, "text": label}).encode()
            info = tarfile.TarInfo(f"manifests/{split}.jsonl")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    if case == "changed":
        write_rows(metadata, [dict(id="a", text="ベータ", audio_file="a.flac")])
    if case == "missing":
        assert [(r["orig_id"], r["text"], r["text_for_tts"]) for r in plan()] == [
            ("a", "アルファ", "⏩アルファ")
        ]
    else:
        with pytest.raises(ValueError):
            plan()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_quality_rejects_nonfinite_audio(bad):
    audio = np.full(16000, 0.1, dtype=np.float32)
    audio[30] = bad
    accepted, metrics = fast.evaluate_audio_quality(audio, "fast", 1.0)
    assert not accepted
    assert metrics["reject_reasons"]
    json.dumps(metrics, allow_nan=False)


@pytest.fixture
def fake_tts(tmp_path, monkeypatch):
    calls = []

    def synthesize(request, log_fn):
        calls.append(request)
        raise RuntimeError("simulated synthesis error")

    runtime = SimpleNamespace(synthesize=synthesize)
    api = SimpleNamespace(
        RuntimeKey=SimpleNamespace, SamplingRequest=SimpleNamespace,
        get_cached_runtime=lambda key: (runtime, None), save_wav=None,
    )
    monkeypatch.setitem(sys.modules, "irodori_tts.inference_runtime", api)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=lambda **kw: "unused"
    ))
    spec = importlib.util.spec_from_file_location("synthesize_v3", SCRIPTS / "synthesize_v3.py")
    synth = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synth)
    prompts = SCRIPTS.parent / "examples/prompts"
    monkeypatch.setattr(sys, "argv", [
        "synthesize_v3.py", "--input", str(tmp_path / "input.jsonl"),
        "--voices", str(prompts / "example_voice_styles.json"),
        "--emotion-styles", str(prompts / "example_emotion_styles.json"),
        "--output-dir", str(tmp_path), "--resume", "--model-device", "cpu",
    ])
    return synth, runtime, calls


@pytest.mark.parametrize("problem", ["changed", "extra", "missing", "duplicate", "invalid_id"])
def test_synthesis_rejects_inconsistent_inputs(tmp_path, fake_tts, problem):
    synth, _, calls = fake_tts
    row = dict(id="a", text="アルファ", text_for_tts="アルファ")
    old = dict(row, audio_file="a.flac")
    if problem == "changed":
        old["text_for_tts"] = "ベータ"
    elif problem == "extra":
        old["id"] = "b"
    elif problem == "invalid_id":
        row["id"] = "a/b"
    if problem != "missing":
        tone(tmp_path / "a.flac")
    write_rows(tmp_path / "metadata.jsonl", [old])
    write_rows(tmp_path / "input.jsonl", [row, row] if problem == "duplicate" else [row])
    with pytest.raises((ValueError, FileNotFoundError)):
        synth.main()
    assert not calls


def test_synthesis_failure_exits_nonzero(tmp_path, fake_tts):
    synth, _, calls = fake_tts
    write_rows(tmp_path / "input.jsonl", [dict(id="a", text="ガンマ", text_for_tts="ガンマ")])
    with pytest.raises(SystemExit) as exc:
        synth.main()
    assert exc.value.code == 1 and len(calls) == 1


def test_styles_are_utf8_on_non_utf8_host(fake_tts, monkeypatch):
    synth, _, _ = fake_tts
    prompts = SCRIPTS.parent / "examples/prompts"
    original_open = builtins.open

    def local_open(*args, **kwargs):
        kwargs.setdefault("encoding", "cp932")
        return original_open(*args, **kwargs)

    monkeypatch.setattr(builtins, "open", local_open)
    voices, styles = synth.load_styles(prompts / "example_voice_styles.json",
                                      prompts / "example_emotion_styles.json")
    assert voices and styles["neutral"]


def test_synthesis_resume_preserves_requests(tmp_path, fake_tts):
    synth, _, calls = fake_tts
    rows = [dict(id=str(i), text=word, text_for_tts=word)
            for i, word in enumerate(["アルファ", "ベータ", "ガンマ"])]
    write_rows(tmp_path / "input.jsonl", rows)

    def requests():
        calls.clear()
        try:
            synth.main()
        except SystemExit as exc:
            assert exc.code == 1
        return {req.text: (req.caption, req.seed) for req in calls}

    expected = requests()
    expected.pop("アルファ")
    tone(tmp_path / "a.flac")
    write_rows(tmp_path / "metadata.jsonl", [dict(rows[0], audio_file="a.flac")])
    assert requests() == expected


def run_extra(tmp_path, plan):
    fast.run_synthesis(plan, tmp_path, tmp_path / "unused", "unused", "cpu", "fp32",
                       1, 4.0, 4.0, None, True, 42)


def extra_row():
    return dict(id="fq_f_00000", orig_id="a", style="fast", caption="早く",
                text="アルファ", text_for_tts="⏩アルファ", orig_duration=1.0)


@pytest.mark.parametrize("problem", ["changed", "missing"])
def test_extra_synthesis_resume_checks_plan_and_audio(tmp_path, fake_tts, problem):
    row = extra_row()
    old = dict(row, audio="a.flac")
    if problem == "changed":
        old["orig_id"] = "b"
        tone(tmp_path / "a.flac")
    write_rows(tmp_path / "manifest_accepted.jsonl", [old])
    with pytest.raises((ValueError, FileNotFoundError)):
        run_extra(tmp_path, [row])


def test_extra_synthesis_failure_exits_nonzero(tmp_path, fake_tts):
    with pytest.raises(SystemExit) as exc:
        run_extra(tmp_path, [extra_row()])
    assert exc.value.code == 1


def test_extra_synthesis_resume_preserves_seed(tmp_path, fake_tts):
    _, runtime, calls = fake_tts

    def success(request, log_fn):
        calls.append(request)
        return SimpleNamespace(audio=np.full(16000, 0.1, dtype=np.float32),
                               sample_rate=16000, used_seed=request.seed)

    runtime.synthesize = success
    rows = [extra_row(), dict(extra_row(), id="fq_f_00001", orig_id="b")]
    run_extra(tmp_path, rows[:1])
    run_extra(tmp_path, rows)
    assert len(calls) == 2 and calls[0].seed != calls[1].seed


def test_extra_synthesis_rejects_inf_before_clipping(tmp_path, fake_tts):
    _, runtime, _ = fake_tts
    runtime.synthesize = lambda request, log_fn: SimpleNamespace(
        audio=np.full(16000, np.inf, dtype=np.float32), sample_rate=16000, used_seed=request.seed,
    )
    run_extra(tmp_path, [extra_row()])
    assert not (tmp_path / "manifest_accepted.jsonl").read_text()
    rejected = json.loads((tmp_path / "manifest_rejected.jsonl").read_text(encoding="utf-8"))
    assert rejected["reject_reasons"]
    json.dumps(rejected, allow_nan=False)


def succeed(calls):
    def synthesize(request, log_fn):
        calls.append(request)
        return SimpleNamespace(audio=np.full(16000, 0.1, dtype=np.float32),
                               sample_rate=16000, used_seed=request.seed)
    return synthesize


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_resume_after_record_without_newline(tmp_path, fake_tts, monkeypatch):
    synth, runtime, calls = fake_tts
    monkeypatch.setattr(runtime, "synthesize", succeed(calls))
    monkeypatch.setattr(synth, "save_wav", lambda path, audio, sr: Path(path).touch())
    rows = [dict(id=str(i), text=t, text_for_tts=t) for i, t in enumerate(["アルファ", "ベータ"])]
    write_rows(tmp_path / "input.jsonl", rows)
    tone(tmp_path / "a.flac")
    metadata = tmp_path / "metadata.jsonl"
    metadata.write_text(json.dumps(dict(rows[0], audio_file="a.flac")), encoding="utf-8")
    synth.main()
    assert [r["id"] for r in read_rows(metadata)] == ["0", "1"]


def test_extra_resume_after_record_without_newline(tmp_path, fake_tts, monkeypatch):
    _, runtime, calls = fake_tts
    monkeypatch.setattr(runtime, "synthesize", succeed(calls))
    rows = [extra_row(), dict(extra_row(), id="fq_f_00001", orig_id="b")]
    run_extra(tmp_path, rows[:1])
    accepted = tmp_path / "manifest_accepted.jsonl"
    accepted.write_text(accepted.read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8")
    run_extra(tmp_path, rows)
    assert [r["id"] for r in read_rows(accepted)] == ["fq_f_00000", "fq_f_00001"]


def extra_inputs(tmp_path):
    """One usable row, plus one without an ID that the bundle builder also skips."""
    write_rows(tmp_path / "metadata.jsonl", [
        dict(id="a", text="アルファ。", audio_file="a.flac"), dict(text="ベータ", audio_file="b.flac")])
    archive = tmp_path / "bundle.tar"
    with tarfile.open(archive, "w") as tf:
        data = json.dumps({"id": "a", "text": "アルファ"}).encode()
        info = tarfile.TarInfo("manifests/train.jsonl")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    return ["--dataset-root", str(tmp_path), "--bundle-tar", str(archive), "--output-dir", str(tmp_path / "out"),
            "--voices", str(SCRIPTS.parent / "examples/prompts/example_voice_styles.json"), "--count", "1"]


def test_rejected_resume_keeps_previous_plan(tmp_path, fake_tts, monkeypatch):
    args = extra_inputs(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["extra", *args, "--plan-only"])
    fast.main()
    # Labels written before the bundle became the source of the text.
    old = [dict(r, text="アルファ。") for r in read_rows(out / "plan.jsonl")]
    write_rows(out / "plan.jsonl", old)
    write_rows(out / "manifest_accepted.jsonl", [dict(old[0], audio="audio/x.flac")])
    before = (out / "plan.jsonl").read_bytes()
    monkeypatch.setattr(sys, "argv", ["extra", *args, "--synthesize", "--resume"])
    with pytest.raises(ValueError, match="Inconsistent resume"):
        fast.main()
    assert (out / "plan.jsonl").read_bytes() == before


def test_extra_synthesis_runs_as_module(tmp_path):
    subprocess.run([sys.executable, "-m", "scripts.prepare_fast_whisper_synth", *extra_inputs(tmp_path), "--plan-only"],
                   cwd=SCRIPTS.parent, check=True, capture_output=True)
