"""Evaluate generated predictions without a recognizer or recordings."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_labeled_compare as compare


def run_compare(monkeypatch, tmp_path, *args):
    result = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["compare", "--n-boot", "20", "--output-json",
                                     str(result), *map(str, args)])
    compare.main()
    return json.loads(result.read_text(encoding="utf-8"))


def test_missing_predictions_are_not_empty_transcripts(monkeypatch, tmp_path):
    csv = tmp_path / "labels.csv"
    csv.write_text("filename,ref,base_preview,lora_preview\na.flac,アルファ,アル,アルファ\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hyp_prev"):
        run_compare(monkeypatch, tmp_path, "--labels", csv)


@pytest.mark.parametrize("row", [
    {"ref": "アルファ", "hyp_a": ""},
    {"ref": "アルファ", "hyp_a": None, "hyp_b": "アルファ"},
])
def test_missing_json_predictions(monkeypatch, tmp_path, row):
    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="hyp_"):
        run_compare(monkeypatch, tmp_path, "--input", path)


def test_missing_summary_prediction(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"samples": [{"id": "a", "base": ""}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="lora"):
        compare.load_summary_hyp_map(path, "lora")


def test_ambiguous_summary_alias(monkeypatch, tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("audio_id,ref,hyp_curr\nz,アルファ,アルファ\n", encoding="utf-8")
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"samples": [
        {"filename": "z.flac", "lora": "アルファ"},
        {"filename": "z.ogg", "lora": "ベータ"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="z"):
        run_compare(monkeypatch, tmp_path, "--labels", labels, "--summary-a", summary)


@pytest.mark.parametrize("case,err", [
    ("empty_ref", RuntimeError), ("no_rules", FileNotFoundError), ("no_draws", SystemExit),
    ("mixed_inputs", SystemExit),
])
def test_invalid_evaluation_stops(monkeypatch, tmp_path, case, err):
    path = tmp_path / "pairs.jsonl"
    row = {"ref": "！？" if case == "empty_ref" else "アルファ", "hyp_a": "", "hyp_b": ""}
    path.write_text(json.dumps(row), encoding="utf-8")
    args = {"no_rules": ["--replacements", tmp_path / "missing.json"],
            "no_draws": ["--n-boot", 0], "mixed_inputs": ["--labels", path]}
    with pytest.raises(err):
        run_compare(monkeypatch, tmp_path, "--input", path, *args.get(case, []))


def test_blank_is_valid_and_tags_overlap(monkeypatch, tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text('filename,ref,tag\na.flac,アルファ,"fast,quiet"\nb.ogg,イ,fast\n', encoding="utf-8-sig")
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"samples": [
        {"filename": "b.ogg", "base": "イ", "lora": "イ"},
        {"filename": "a.flac", "base": "", "lora": "アルファ"}]}), encoding="utf-8")
    data = run_compare(monkeypatch, tmp_path, "--labels", labels, "--summary-a", path,
                       "--field-a", "base", "--summary-b", path, "--field-b", "lora")
    assert data["overall"]["cer_a_pct"] == 80.0
    assert data["overall"]["cer_b_pct"] == 0.0
    assert data["overall"]["stats"]["sign_test"]["wins_b"] == 1
    assert data["by_tag"]["fast"]["utterances"] == 2
    assert data["by_tag"]["quiet"]["cer_diff_pt"] == -100.0


@pytest.fixture
def real():
    pytest.importorskip("soundfile")
    import eval_real_ct2
    return eval_real_ct2


def test_missing_manifest_audio_is_not_a_smaller_eval(real, tmp_path):
    path = tmp_path / "items.jsonl"
    (tmp_path / "ok.flac").touch()
    path.write_text("".join(json.dumps({"audio": f"{name}.flac", "duration": 1}) + "\n"
                            for name in ("missing", "ok")), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing"):
        real.load_eval_samples(None, path, tmp_path, None, None)


def test_ambiguous_reference_alias(real, tmp_path, monkeypatch):
    labels = tmp_path / "labels.csv"
    labels.write_text("filename,ref\na.flac,アルファ\na.ogg,ベータ\n", encoding="utf-8")
    (tmp_path / "a.mp3").touch()
    monkeypatch.setattr(real, "get_audio_duration", lambda p: 1)
    with pytest.raises(ValueError, match="a"):
        real.load_eval_samples(tmp_path, None, None, labels, None)


def test_prediction_counts_must_match(real):
    with pytest.raises(ValueError):
        real.evaluate_predictions([{}], [], [], None)


def test_inference_options_in_summary(real, monkeypatch, tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    row = dict(id="a", filename="a.flac", audio_path="a.flac", duration=1, ref=None)
    monkeypatch.setattr(real, "load_eval_samples", lambda **kw: [row])
    monkeypatch.setattr(real, "run_single_model_pass",
                        lambda **kw: ([dict(text="アルファ", elapsed_sec=0.25)], 1.0))
    monkeypatch.setattr(sys, "argv", ["infer", "--device", "cpu", "--lora-model", str(model),
                                     "--output-dir", str(tmp_path), "--run-name", "demo",
                                     "--hotwords", "アルファ", "--initial-prompt", "テスト"])
    real.main()
    cfg = json.loads((tmp_path / "demo_summary.json").read_text(encoding="utf-8"))["config"]
    assert cfg["hotwords"] == "アルファ"
    assert cfg["initial_prompt"] == "テスト"


def test_zero_duration_summary(real, capsys):
    sample = dict(id="a", filename="a.flac", audio_path="a.flac", duration=0, ref=None)
    preds = [dict(text="", elapsed_sec=0.01)]
    _, summary = real.evaluate_predictions([sample], preds, preds, None)
    real.print_console_summary({"run_name": "tiny"}, summary)
    assert "RTF=N/A" in capsys.readouterr().out



def test_empty_explicit_prediction_is_never_replaced(monkeypatch, tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(json.dumps(dict(ref="ガンマ", custom="", hyp_a="ガンマ", hyp_b="ガンマ")),
                     encoding="utf-8")
    data = run_compare(monkeypatch, tmp_path, "--input", pairs, "--col-hyp-a", "custom")
    assert data["overall"]["cer_a_pct"] == 100.0


def test_empty_ref_column_distinct_from_missing(monkeypatch, tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(json.dumps(dict(ref="ガンマ", hyp_a="", hyp_b="ガンマ")) + "\n" +
                     json.dumps(dict(hyp_a="", hyp_b="ガンマ")), encoding="utf-8")
    with pytest.raises(ValueError, match="ref"):
        run_compare(monkeypatch, tmp_path, "--input", pairs)


SUMMARY = [
    {"id": "z.2", "filename": "two.flac", "lora": "イ"},
    {"id": "z", "filename": "one.flac", "lora": "ア"},
]


@pytest.mark.parametrize("samples,header,row", [
    (SUMMARY, "audio_id,filename", "z,one.flac"),
    (SUMMARY[::-1], "audio_id,filename", "z,one.flac"),
    ([{"filename": "x.flac", "lora": "イ"}, {"filename": "y.ogg", "lora": "ア"}],
     "audio_id,filename", "x.1,y.ogg"),
    ([{"filename": "a.flac", "audio": "p/a.flac", "lora": "ア"},
      {"filename": "a.flac", "audio": "q/a.flac", "lora": "イ"}], "filename,audio", "a.flac,p/a.flac"),
    ([{"filename": "rec_1.wav", "lora": "ア"}], "audio_id", "rec_1"),
])
def test_label_selects_its_own_prediction(tmp_path, samples, header, row):
    labels, summary = tmp_path / "labels.csv", tmp_path / "summary.json"
    labels.write_text(f"{header},ref\n{row},ア\n", encoding="utf-8")
    summary.write_text(json.dumps({"samples": samples}), encoding="utf-8")
    args = SimpleNamespace(input=None, labels=labels, summary_a=summary, summary_b=summary,
                           field_a="lora", field_b="lora", col_id="audio_id", col_ref="ref",
                           col_hyp_a="hyp_prev", col_hyp_b="hyp_curr", col_tag="tag")
    assert [r["hyp_a"] for r in compare.load_records(args)] == ["ア"]


def test_conflicting_id_and_filename_stop(monkeypatch, tmp_path):
    labels, summary = tmp_path / "labels.csv", tmp_path / "summary.json"
    labels.write_text("audio_id,filename,ref\nz,two.flac,ア\n", encoding="utf-8")
    summary.write_text(json.dumps({"samples": SUMMARY}), encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous"):
        run_compare(monkeypatch, tmp_path, "--labels", labels, "--summary-a", summary, "--summary-b", summary)


def test_mistyped_prediction_column_stops(monkeypatch, tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(json.dumps(dict(ref="ア", custom="イ", hyp_a="ア", hyp_b="ア")), encoding="utf-8")
    with pytest.raises(ValueError, match="custm"):
        run_compare(monkeypatch, tmp_path, "--input", pairs, "--col-hyp-a", "custm")


def test_unlabeled_row_needs_no_prediction(monkeypatch, tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(json.dumps(dict(ref="ア", hyp_a="ア", hyp_b="ア")) + "\n" + json.dumps(dict(ref="")),
                     encoding="utf-8")
    assert run_compare(monkeypatch, tmp_path, "--input", pairs)["overall"]["cer_a_pct"] == 0.0


def test_max_samples_ignores_later_missing_audio(real, tmp_path):
    path = tmp_path / "items.jsonl"
    (tmp_path / "ok.flac").touch()
    path.write_text("".join(json.dumps({"audio": f"{name}.flac", "duration": 1}) + "\n"
                            for name in ("ok", "missing")), encoding="utf-8")
    assert [s["id"] for s in real.load_eval_samples(None, path, tmp_path, None, 1)] == ["ok"]


def run_infer(real, monkeypatch, tmp_path, *args):
    (tmp_path / "model").mkdir(exist_ok=True)
    monkeypatch.setattr(real, "get_audio_duration", lambda p: 1)
    monkeypatch.setattr(real, "run_single_model_pass",
                        lambda **kw: ([dict(text="ア", elapsed_sec=0.25)] * len(kw["samples"]), 1.0))
    monkeypatch.setattr(sys, "argv", ["infer", "--device", "cpu", "--lora-model", str(tmp_path / "model"),
                                     "--output-dir", str(tmp_path / "out"), "--run-name", "demo",
                                     *map(str, args)])
    real.main()


def test_filled_label_template_is_kept(real, monkeypatch, tmp_path):
    audio = tmp_path / "audio"
    audio.mkdir()
    (audio / "ok.flac").touch()
    run_infer(real, monkeypatch, tmp_path, "--recordings-dir", audio)
    template = tmp_path / "out/demo_labels_template.csv"
    template.write_text("filename,ref,tag\nok.flac,ワ,fast\n", encoding="utf-8-sig")
    before = template.read_bytes()
    run_infer(real, monkeypatch, tmp_path, "--recordings-dir", audio)
    assert template.read_bytes() == before


def test_labels_file_is_not_silently_ignored_with_manifest(real, monkeypatch, tmp_path):
    (tmp_path / "ok.flac").touch()
    manifest, labels = tmp_path / "m.jsonl", tmp_path / "labels.csv"
    manifest.write_text(json.dumps({"audio": "ok.flac", "duration": 1}), encoding="utf-8")
    labels.write_text("filename,ref\nok.flac,ワ\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        run_infer(real, monkeypatch, tmp_path, "--manifest", manifest, "--labels-file", labels)
