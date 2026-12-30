"""
sentences.jsonl の text を「TTSに渡す用テキスト」(text_for_tts)に変換する。

方針:
- 用語(terms.json の surface)を reading に置換する。ただしドメイン語だけ。
- 絵文字・一般語(漢字混じり含む)はそのまま保持し、モデルの読み能力に任せる。
- 「ドメイン語の読み間違い」を防ぐのが目的。

重要な実装上の注意(旧版のバグ修正):
  旧版は term_pairs を1つずつ str.replace で適用していた。これだと
    (1) ある用語の reading が別の用語の surface を部分文字列として含む場合、
        置換で生まれた文字列が後続の置換で再度書き換わる(連鎖置換)。
    (2) surface 長でソートしても、置換結果の再マッチは防げない。
  例: 「セト戦」が後続置換で「ティファレト戦」に化ける、といった事故が起きる。

  本版は全 surface を1本の正規表現(長い順の交替)にまとめ、元テキストを
  一度だけ走査して置換する。マッチした区間は確定し、置換後の文字列は
  二度とマッチ対象にならない(re.sub の単一パス性質)。これで連鎖置換を根絶する。

Usage:
    python scripts/normalize_reading_v2.py --input work/example/intermediate/sentences.jsonl \
        --output work/example/intermediate/sentences_with_kana.jsonl --terms examples/terms/example_terms.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re


def build_term_map(terms_path, excluded=None):
    """surface→reading の辞書を作る。同じ読みの語も短い部分語の置換を防ぐため残す。

    excluded: 変換対象から外すカテゴリ集合(例: student_familyname)。
    """
    excluded = excluded or set()
    with open(terms_path, encoding="utf-8") as f:
        db = json.load(f)
    mapping = {}
    for cat, items in db.items():
        if cat in excluded:
            continue
        for it in items:
            surface = it.get("surface")
            reading = it.get("reading")
            if surface and reading:
                # 同一 surface が複数カテゴリで別 reading を持つ場合は
                # 先勝ち(必要なら警告)。基本は一意の想定。
                if surface in mapping and mapping[surface] != reading:
                    print(f"[warn] surface {surface!r} に複数 reading: "
                          f"{mapping[surface]!r} / {reading!r}。先のものを使用")
                    continue
                mapping[surface] = reading
    return mapping


def build_pattern(mapping):
    """全 surface を長い順に並べた交替パターンを作る(最長一致)。

    長い surface を先に並べることで「水着ハナコ」を「ハナコ」より優先して
    マッチさせる。re は交替の左側を優先するため、この順序が最長一致を保証する。
    """
    if not mapping:
        return None
    surfaces = sorted(mapping.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(s) for s in surfaces))
    return pattern


def normalize(text, pattern, mapping):
    """ドメイン用語だけ reading に置換。単一パスなので連鎖置換は起きない。"""
    if pattern is None:
        return text
    return pattern.sub(lambda m: mapping[m.group(0)], text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="../data/intermediate/sentences.jsonl")
    ap.add_argument("--output", default="../data/intermediate/sentences_with_kana.jsonl")
    ap.add_argument("--terms", default="../data/terms/terms.json")
    ap.add_argument("--exclude", nargs="*", default=["student_familyname"],
                    help="読み変換から除外するカテゴリ")
    args = ap.parse_args()

    mapping = build_term_map(args.terms, excluded=set(args.exclude))
    pattern = build_pattern(mapping)
    print(f"[init] loaded {len(mapping)} terms")

    out_path = pathlib.Path(args.output)
    if out_path.exists() and any(out_path.samefile(p) for p in (args.input, args.terms)):
        ap.error("--output には --input や --terms と別のファイルを指定してください")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    n_changed = 0
    with open(args.input, encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            tts = normalize(rec["text"], pattern, mapping)
            rec["text_for_tts"] = tts
            if tts != rec["text"]:
                n_changed += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"normalized: {n} sentences ({n_changed} changed) -> {out_path}")


if __name__ == "__main__":
    main()
