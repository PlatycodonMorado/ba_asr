"""
templates.yaml を読み込み、slots を直積展開してフラットなテンプレレコード
リストにする。各レコードは LP / 生成側に渡される。

レコード形式:
    {
      "text": "{boss}は{defense_type}だから{attack_type}で殴ろう。",  # カテゴリ名スロットのみ
      "act": "statement",
      "emotion": "neutral",
      "register": "casual",
      "emoji": False,
      "emoji_key": None,     # None なら emotion 名で引く
      "emoji_pos": "tail",
    }

展開規則:
- slots が無いテンプレ: text 内の {name} はすべて terms_db のカテゴリ名として扱う。
- slots がある: 各可変スロットに許可カテゴリを当てた直積を生成。
  例 slots={"SUBJ":[boss,enemy], "CHAR":[a,b]} -> 2*2=4 本に展開。
  展開後の text では {SUBJ} -> {boss} のようにカテゴリ名スロットへ置換される。

バリデーション(読み込み時):
- emoji:true で引く emoji キーが emoji_db に存在するか
- slots のカテゴリが terms_db に存在するか
- 展開後 text のカテゴリ名スロットが terms_db に存在するか
- emoji_pos が head/tail のいずれか
失敗時は ValueError を送出し、どのテンプレが原因かを示す。
"""
from __future__ import annotations

import itertools
import re

import yaml

SLOT_RE = re.compile(r"\{(\w+)\}")

VALID_EMOJI_POS = {"head", "tail"}
DEFAULTS = {
    "act": "statement",
    "emotion": "neutral",
    "register": "casual",
    "emoji": False,
    "emoji_key": None,
    "emoji_pos": "tail",
}


def _resolve_emoji_key(entry):
    """emoji:true のとき実際に引くプール名を返す(emoji_key 優先、無ければ emotion)。"""
    return entry.get("emoji_key") or entry.get("emotion", DEFAULTS["emotion"])


def _make_record(text, entry):
    rec = dict(DEFAULTS)
    for k in ("act", "emotion", "register", "emoji", "emoji_key", "emoji_pos"):
        if k in entry and entry[k] is not None:
            rec[k] = entry[k]
    rec["text"] = text
    return rec


def _validate_entry(entry, terms_db, emoji_db, idx):
    where = f"[template #{idx}] text={entry.get('text', '<no text>')!r}"

    if "text" not in entry:
        raise ValueError(f"{where}: 'text' フィールドが無い")

    # emoji キー存在チェック
    if entry.get("emoji"):
        key = _resolve_emoji_key(entry)
        if key not in emoji_db:
            raise ValueError(
                f"{where}: emoji キー {key!r} が emoji_styles.json に無い。"
                f" emotion={entry.get('emotion')!r}, emoji_key={entry.get('emoji_key')!r}"
            )
        if key == "neutral":
            raise ValueError(
                f"{where}: emotion=neutral で emoji=true だが emoji_key 未指定。"
                f" neutral には emoji プールが無いので emoji_key を明示すること"
            )
        if not emoji_db[key]:
            raise ValueError(f"{where}: emoji キー {key!r} の候補が空です")

    # emoji_pos チェック
    pos = entry.get("emoji_pos", DEFAULTS["emoji_pos"])
    if pos not in VALID_EMOJI_POS:
        raise ValueError(f"{where}: emoji_pos は head/tail のいずれか。got {pos!r}")

    # slots のカテゴリ存在チェック
    slots = entry.get("slots") or {}
    for slot_name, cats in slots.items():
        if not isinstance(cats, list) or not cats:
            raise ValueError(f"{where}: slot {slot_name!r} はカテゴリの非空リストであること")
        for c in cats:
            if c not in terms_db:
                raise ValueError(
                    f"{where}: slot {slot_name!r} のカテゴリ {c!r} が terms.json に無い"
                )

    # text 中のスロットのうち、可変スロット(slots に列挙)でないものは
    # terms のカテゴリ名でなければならない
    text_slots = set(SLOT_RE.findall(entry["text"]))
    var_slots = set(slots.keys())
    for s in text_slots:
        if s in var_slots:
            continue
        if s not in terms_db:
            raise ValueError(
                f"{where}: スロット {{{s}}} が terms.json のカテゴリでも"
                f" 可変スロット定義(slots)でもない"
            )
    # 逆に slots に定義したのに text に現れないスロットは警告対象
    for v in var_slots:
        if v not in text_slots:
            raise ValueError(
                f"{where}: slots に {v!r} を定義したが text に {{{v}}} が無い"
            )


def _expand_entry(entry):
    """slots を直積展開し、(展開後text, entry) のレコード列を返す。"""
    slots = entry.get("slots") or {}
    if not slots:
        yield _make_record(entry["text"], entry)
        return

    keys = list(slots.keys())
    for combo in itertools.product(*[slots[k] for k in keys]):
        # 置換先が別の可変スロット名でも、元のスロットだけを展開する。
        categories = dict(zip(keys, combo))
        text = SLOT_RE.sub(
            lambda m: "{" + categories.get(m[1], m[1]) + "}", entry["text"]
        )
        yield _make_record(text, entry)


def load_templates(yaml_path, terms_db, emoji_db, dedup=True):
    """templates.yaml を読み込み、展開済みレコードのリストを返す。

    dedup=True のとき、展開後 text が完全一致するレコードは1つに畳む
    (比較構文で同カテゴリを2スロットに展開した際の自明な重複などを抑制)。
    """
    with open(yaml_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, list):
        raise ValueError("templates.yaml はトップレベルがリストであること")

    records = []
    seen_text = set()
    for idx, entry in enumerate(raw):
        _validate_entry(entry, terms_db, emoji_db, idx)
        for rec in _expand_entry(entry):
            if dedup and rec["text"] in seen_text:
                continue
            seen_text.add(rec["text"])
            records.append(rec)
    return records


def summarize(records):
    """展開結果の内訳を集計して返す(デバッグ/レポート用)。"""
    from collections import Counter
    by_act = Counter(r["act"] for r in records)
    by_emotion = Counter(r["emotion"] for r in records)
    by_register = Counter(r["register"] for r in records)
    n_emoji = sum(1 for r in records if r["emoji"])
    return {
        "total": len(records),
        "with_emoji": n_emoji,
        "by_act": dict(by_act),
        "by_emotion": dict(by_emotion),
        "by_register": dict(by_register),
    }


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", default="../data/prompts/templates.yaml")
    ap.add_argument("--terms", default="../data/terms/terms.json")
    ap.add_argument("--emojis", default="../data/prompts/emoji_styles.json")
    args = ap.parse_args()

    with open(args.terms, encoding="utf-8") as f:
        terms_db = {k: v for k, v in json.load(f).items() if v}
    with open(args.emojis, encoding="utf-8") as f:
        emoji_db = json.load(f)
    recs = load_templates(args.templates, terms_db, emoji_db)
    s = summarize(recs)
    print(f"expanded templates: {s['total']}  (with emoji: {s['with_emoji']})")
    print("by act     :", s["by_act"])
    print("by emotion :", s["by_emotion"])
    print("by register:", s["by_register"])
