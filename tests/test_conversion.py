"""CT2 export checks with a simulated converter. No downloads or subprocesses."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("soundfile")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import merge_and_convert_ct2 as export

PROCESSOR = ["tokenizer.json", "preprocessor_config.json"]


@pytest.fixture
def converter(tmp_path, monkeypatch):
    source, target = tmp_path / "merged", tmp_path / "ct2"
    source.mkdir()
    for name in PROCESSOR:
        (source / name).write_text("{}", encoding="utf-8")
    calls = []

    def run(cmd, check):
        calls.append(cmd)
        target.mkdir(exist_ok=True)
        for name in ["model.bin", "config.json", *PROCESSOR]:
            (target / name).touch()

    monkeypatch.setattr(export.shutil, "which", lambda name: "converter")
    monkeypatch.setattr(export.subprocess, "run", run)
    return source, target, calls


def test_export_does_not_force_delete_directory(converter):
    source, target, calls = converter
    target.mkdir()
    (target / "keep.txt").touch()
    with pytest.raises(FileExistsError):
        export.run_ct2_converter(source, target, "int8", PROCESSOR)
    assert not calls


@pytest.mark.parametrize("name", PROCESSOR)
def test_missing_requested_artifact_stops_export(converter, name):
    source, target, calls = converter
    (source / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        export.run_ct2_converter(source, target, "int8", PROCESSOR)
    assert not calls


def test_conversion_never_forces_overwrite(converter):
    source, target, calls = converter
    export.run_ct2_converter(source, target, "int8", PROCESSOR)
    assert "--force" not in calls[0]
    start = calls[0].index("--copy_files") + 1
    assert set(calls[0][start:start + 2]) == set(PROCESSOR)


def test_converter_windows_venv_fallback(converter, monkeypatch):
    source, target, calls = converter
    program = source / "ct2-transformers-converter.exe"
    program.touch()
    monkeypatch.setattr(export.sys, "executable", str(source / "python.exe"))
    monkeypatch.setattr(export.shutil, "which", lambda name: None)
    export.run_ct2_converter(source, target, "int8", PROCESSOR)
    assert calls[0][0] == str(program)


@pytest.mark.parametrize("problem", ["exists", "merged_inside"])
def test_cli_checks_paths_before_merging(tmp_path, monkeypatch, problem):
    adapter, out = tmp_path / "adapter", tmp_path / "ct2"
    adapter.mkdir()
    args = ["export", "--adapter-dir", str(adapter), "--output-dir", str(out)]
    if problem == "exists":
        out.mkdir()
    else:
        args += ["--merged-dir", str(out / "merged")]
    merged = []
    monkeypatch.setattr(export, "merge_lora_to_dir", lambda **kw: merged.append(kw))
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises((FileExistsError, SystemExit)):
        export.main()
    assert not merged
