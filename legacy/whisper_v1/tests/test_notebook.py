"""Offline tests for the file-only notebook cells."""
import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def notebook_cell(marker):
    cells = json.loads((ROOT / "colab_runner.ipynb").read_text(encoding="utf-8"))["cells"]
    return next("".join(c["source"]) for c in cells
                if c["cell_type"] == "code" and marker in "".join(c["source"]))


def write_bundle(archive, empty=None, prefix="", blank=""):
    with tarfile.open(archive, "w") as tf:
        for split in ("train", "valid", "test"):
            row = blank + json.dumps({"id": split, "audio": f"audio/{split}.flac", "text": "アルファ"})
            for name, data in [(f"manifests/{split}.jsonl", b"" if split == empty else row.encode()),
                               (f"audio/{split}.flac", b"placeholder")]:
                item = tarfile.TarInfo(prefix + name)
                item.size = len(data)
                tf.addfile(item, io.BytesIO(data))


@pytest.mark.parametrize("style", [{}, {"prefix": "./"}, {"blank": "\n"}])
def test_colab_extracts_current_bundle(tmp_path, style):
    target = tmp_path / "dataset"
    old = target / "manifests/train.jsonl"
    old.parent.mkdir(parents=True)
    old.write_text("old", encoding="utf-8")
    archive = tmp_path / "bundle.tar"
    write_bundle(archive, **style)
    settings = dict(BUNDLE_TAR_PATH=archive, DATASET_DIR=target)
    exec(notebook_cell("tarfile.open"), settings)
    assert json.loads(old.read_text(encoding="utf-8"))["id"] == "train"
    assert (target / "audio/test.flac").exists()


@pytest.mark.parametrize("split", ["train", "valid", "test"])
def test_colab_rejects_empty_split(tmp_path, split):
    archive = tmp_path / "bundle.tar"
    write_bundle(archive, empty=split)
    with pytest.raises(ValueError, match=split):
        exec(notebook_cell("tarfile.open"), dict(BUNDLE_TAR_PATH=archive, DATASET_DIR=tmp_path / "dataset"))
    assert not (tmp_path / "dataset").exists()


def test_colab_failed_extraction_leaves_no_training_manifest(tmp_path, monkeypatch):
    archive, target = tmp_path / "bundle.tar", tmp_path / "dataset"
    write_bundle(archive)
    settings = dict(BUNDLE_TAR_PATH=archive, DATASET_DIR=target)
    exec(notebook_cell("tarfile.open"), settings)
    original = tarfile.TarFile.makefile

    def disk_error(self, item, path):
        if item.name == "audio/test.flac":
            raise OSError("disk")
        return original(self, item, path)

    with monkeypatch.context() as patch:
        patch.setattr(tarfile.TarFile, "makefile", disk_error)
        with pytest.raises(OSError):
            exec(notebook_cell("tarfile.open"), settings)
    # The training cell must not start with a mixture of two bundles.
    assert not (target / "manifests/train.jsonl").exists()
    exec(notebook_cell("tarfile.open"), settings)
    assert (target / "manifests/train.jsonl").is_file()


def test_drive_export_keeps_previous_model(tmp_path):
    src, dest = tmp_path / "new", tmp_path / "saved"
    src.mkdir()
    dest.mkdir()
    saved = dest / "old.txt"
    saved.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        exec(notebook_cell("DRIVE_CT2_DIR.parent"), dict(LOCAL_CT2_DIR=src, DRIVE_CT2_DIR=dest))
    assert saved.read_text(encoding="utf-8") == "keep"


def test_drive_export_retries_after_copy_error(tmp_path, monkeypatch):
    src, dest = tmp_path / "new", tmp_path / "models/saved"
    src.mkdir()
    for name in ("config.json", "model.bin"):
        (src / name).write_text(name, encoding="utf-8")
    settings = dict(LOCAL_CT2_DIR=src, DRIVE_CT2_DIR=dest)
    original = shutil.copy2

    def drive_error(source, target, **kwargs):
        if Path(source).name == "model.bin":
            raise OSError("drive")
        return original(source, target, **kwargs)

    code = notebook_cell("DRIVE_CT2_DIR.parent")
    copytree = shutil.copytree
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copytree", lambda *a, **kw: copytree(*a, **{**kw, "copy_function": drive_error}))
        with pytest.raises(OSError):
            exec(code, settings)
    assert not dest.exists()
    exec(code, settings)
    assert {p.name for p in dest.iterdir()} == {"config.json", "model.bin"}
