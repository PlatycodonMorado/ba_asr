"""文生成、テンプレート展開、TTS 読み変換の回帰テスト。"""
import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import normalize_reading_v2 as reading  # noqa: E402


def test_identity_reading_protects_longer_match(tmp_path):
    path = tmp_path / "terms.json"
    path.write_text(json.dumps({"character": [
        {"surface": "アルファ", "reading": "アルファ"},
        {"surface": "アル", "reading": "アルル"},
        {"surface": "ルル", "reading": "リリ"},
    ]}), encoding="utf-8")
    mapping = reading.build_term_map(path)
    result = reading.normalize("アルファとアル", reading.build_pattern(mapping), mapping)
    assert result == "アルファとアルル"


def test_normalization_refuses_to_truncate_input(tmp_path, monkeypatch):
    source = tmp_path / "sample.jsonl"
    original = '{"text":"黒曜竜"}\n'
    source.write_text(original, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "normalize_reading_v2.py", "--input", str(source), "--output", str(source),
        "--terms", str(ROOT / "examples/terms/example_terms.json"),
    ])
    with pytest.raises(SystemExit) as error:
        reading.main()
    assert error.value.code == 2
    assert source.read_text(encoding="utf-8") == original


def test_slot_category_is_not_expanded_twice(tmp_path):
    pytest.importorskip("yaml")
    from template_loader import load_templates

    path = tmp_path / "test.yaml"
    path.write_text(
        '- text: "{SUBJ}と{boss}と{task}"\n'
        '  slots: {SUBJ: [boss, skill], boss: [character]}\n',
        encoding="utf-8",
    )
    terms = json.loads((ROOT / "examples/terms/example_terms.json").read_text(encoding="utf-8"))
    records = load_templates(path, terms, {})
    assert [r["text"] for r in records] == [
        "{boss}と{character}と{task}", "{skill}と{character}と{task}",
    ]


def test_rejects_empty_emoji_pool_at_template_load(tmp_path):
    pytest.importorskip("yaml")
    from template_loader import load_templates

    path = tmp_path / "test.yaml"
    path.write_text('- text: "アルファ"\n  emoji: true\n  emotion: happy\n', encoding="utf-8")
    with pytest.raises(ValueError, match="happy"):
        load_templates(path, {}, {"happy": []})


@pytest.fixture
def generator(monkeypatch, tmp_path):
    pytest.importorskip("yaml")
    pytest.importorskip("scipy")
    import generate_sentences_lp_v3 as gen

    monkeypatch.setattr(sys, "argv", [
        "generate_sentences_lp_v3.py",
        "--templates", str(ROOT / "examples/prompts/example_templates.yaml"),
        "--terms", str(ROOT / "examples/terms/example_terms.json"),
        "--emojis", str(ROOT / "examples/prompts/example_emoji_styles.json"),
        "--output", str(tmp_path / "generated.jsonl"),
        "--min-count", "1", "--limit", "1",
    ])
    monkeypatch.setattr(gen, "plot_term_frequencies", lambda *a: None)
    return gen


def test_infeasible_lp_is_reported_as_fallback(generator, monkeypatch, capsys):
    def infeasible(**kwargs):
        return SimpleNamespace(success=False, message="infeasible")

    monkeypatch.setattr(generator, "linprog", infeasible)
    generator.main()
    log = capsys.readouterr().out
    assert "infeasible" in log
    assert "fallback" in log.lower()
    assert "LP solved" not in log


def test_limit_does_not_claim_full_coverage(generator, monkeypatch, capsys):
    def solved(templates, *args, **kwargs):
        return [2] * len(templates), [2.0] * len(templates)

    monkeypatch.setattr(generator, "solve_template_counts", solved)
    generator.main()
    log = capsys.readouterr().out
    assert "LP solved" in log and "terms not covered" in log
    assert "all constrained terms reached" not in log


def _legacy_open(path, *args, **kwargs):
    # Windows の非 UTF-8 ロケールを模擬。明示した符号化はそのまま使う。
    kwargs.setdefault("encoding", "cp932")
    return open(path, *args, **kwargs)


def test_reading_uses_utf8(monkeypatch):
    monkeypatch.setattr(reading, "open", _legacy_open, raising=False)
    mapping = reading.build_term_map(ROOT / "examples/terms/example_terms.json")
    assert mapping["黒曜竜"] == "コクヨウリュウ"


def test_template_cli_uses_utf8(monkeypatch):
    pytest.importorskip("yaml")
    monkeypatch.setattr(sys, "argv", [
        "template_loader.py",
        "--templates", str(ROOT / "examples/prompts/example_templates.yaml"),
        "--terms", str(ROOT / "examples/terms/example_terms.json"),
        "--emojis", str(ROOT / "examples/prompts/example_emoji_styles.json"),
    ])
    runpy.run_path(str(SCRIPTS / "template_loader.py"), run_name="__main__",
                   init_globals={"open": _legacy_open})


def test_generation_uses_utf8(generator, monkeypatch):
    monkeypatch.setattr(generator, "open", _legacy_open, raising=False)
    monkeypatch.setattr(generator, "solve_template_counts",
                        lambda templates, *a, **kw: ([2] * len(templates), [2.0] * len(templates)))
    generator.main()


def test_lp_constraints_ignore_hash_order(generator, monkeypatch):
    # PYTHONHASHSEED による set の走査順の違いを同じプロセスで模擬する。
    orders = []

    def capture(templates, *args, **kwargs):
        orders.append((list(kwargs["emotion_max_ratios"]), list(kwargs["emotion_min_ratios"])))
        return [2] * len(templates), [2.0] * len(templates)

    monkeypatch.setattr(generator, "solve_template_counts", capture)
    for reverse in (False, True):
        class OrderedSet(set):
            def __iter__(self):
                return iter(sorted(super().__iter__(), reverse=reverse))

        monkeypatch.setattr(generator, "set", OrderedSet, raising=False)
        generator.main()
    assert orders[0] == orders[1]


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_invalid_limit_never_runs_full_generation(generator, monkeypatch, limit):
    monkeypatch.setattr(sys, "argv", [*sys.argv[:-1], limit])
    monkeypatch.setattr(generator, "solve_template_counts",
                        lambda *a, **kw: pytest.fail("unexpected generation"))
    with pytest.raises(SystemExit) as stop:
        generator.main()
    assert stop.value.code == 2


def test_normalization_keeps_terms_file(tmp_path):
    terms, source = tmp_path / "terms.json", tmp_path / "in.jsonl"
    terms.write_text('{"a": [{"surface": "甲", "reading": "コウ"}]}', encoding="utf-8")
    source.write_text('{"text": "甲"}\n', encoding="utf-8")
    before = terms.read_bytes()
    result = subprocess.run([sys.executable, str(ROOT / "scripts/normalize_reading_v2.py"), "--terms", str(terms),
                             "--input", str(source), "--output", str(terms)], capture_output=True)
    assert result.returncode and terms.read_bytes() == before


@pytest.mark.parametrize("option", ["--min-count", "--min-template-use"])
def test_negative_counts_stop_before_writing(tmp_path, option):
    output = tmp_path / "old.jsonl"
    output.write_text("keep", encoding="utf-8")
    result = subprocess.run([sys.executable, str(ROOT / "scripts/generate_sentences_lp_v3.py"), option, "-1",
                             "--templates", str(ROOT / "examples/prompts/example_templates.yaml"),
                             "--terms", str(ROOT / "examples/terms/example_terms.json"),
                             "--emojis", str(ROOT / "examples/prompts/example_emoji_styles.json"),
                             "--output", str(output), "--plot", str(tmp_path / "p.png")], capture_output=True)
    assert result.returncode == 2 and output.read_text(encoding="utf-8") == "keep"
