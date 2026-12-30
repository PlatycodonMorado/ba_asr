"""Offline tests for the example shell script."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path,absolute", [
    ("C:/a b", True), ("C:\\a b", True), ("/c/a", True), ("work/a", False)])
def test_project_path_accepts_windows_drives(tmp_path, path, absolute):
    bash = Path("C:/Program Files/Git/bin/bash.exe") if os.name == "nt" else shutil.which("bash")
    if not bash or not Path(bash).is_file():
        pytest.skip("Bash unavailable")
    text = (ROOT / "run_example.sh").read_text(encoding="utf-8")
    function = text[text.index("project_path() {"):].split("\n}\n")[0] + "\n}\n"
    script = tmp_path / "check.sh"
    script.write_text("SCRIPT_DIR=/repo\n" + function + 'project_path "$1"\n', encoding="utf-8", newline="\n")
    result = subprocess.run([str(bash), script.as_posix(), path], check=True, capture_output=True, encoding="utf-8")
    assert result.stdout.strip() == (path if absolute else "/repo/" + path)


def test_absolute_example_paths(tmp_path):
    if os.name == "nt":
        bash = Path("C:/Program Files/Git/bin/bash.exe")
        if not bash.is_file():
            pytest.skip("Git Bash unavailable")
    else:
        bash = shutil.which("bash")
        if not bash:
            pytest.skip("Bash unavailable")
    # Replace both commands with shell functions. No TTS, uv or Python child.
    command = """
    export WORK_DIR="$PWD/with spaces" VOICES="$PWD/v.json" EMOTION_STYLES="$PWD/e.json"
    export IRODORI_TTS_DIR="$PWD"
    python3() { :; }
    uv() { printf 'arg=%s\\n' "$@"; }
    source "$1"
    """
    result = subprocess.run([str(bash), "--noprofile", "--norc", "-c", command, "bash",
                             (ROOT / "run_example.sh").as_posix()],
                            cwd=tmp_path, check=True, capture_output=True, encoding="utf-8")
    work = next(s[9:] for s in result.stdout.splitlines() if s.startswith("WORK_DIR="))
    args = [s[4:] for s in result.stdout.splitlines() if s.startswith("arg=")]
    assert args[args.index("--input") + 1] == work + "/intermediate/sentences_with_kana.jsonl"
    assert args[args.index("--output-dir") + 1] == work + "/tts_dataset"
    assert args[args.index("--voices") + 1] == work.rsplit("/", 1)[0] + "/v.json"
    assert args[args.index("--emotion-styles") + 1] == work.rsplit("/", 1)[0] + "/e.json"
