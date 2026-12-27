"""
ブルアカドメイン文を生成(線形計画ベース / 外部YAMLテンプレ)。

- テンプレは templates.yaml から読み込み(template_loader)。slots は直積展開済み。
- 各テンプレの生成回数を線形計画(min-max)で決定し、全用語が最低 min_count 回
  出るようにしつつ、最大出現回数 z を最小化して分布をほぼ均等にする。
- カテゴリ内の用語選択は使用回数最小を優先(ラウンドロビン的)で揺らぎを抑える。
- emoji はテンプレの emotion / emoji_key からプールを引いて付与(文字列直書きは廃止)。
- 出力の text から normalize_reading_v2.py が TTS 入力 text_for_tts を作る。
- 用語ごとの出現回数を matplotlib で可視化。

Usage:
    python scripts/generate_sentences_lp_v3.py --templates examples/prompts/example_templates.yaml \
        --terms examples/terms/example_terms.json --emojis examples/prompts/example_emoji_styles.json \
        --output work/example/intermediate/sentences.jsonl --plot work/example/intermediate/term_frequency.png
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linprog

from template_loader import load_templates, summarize

SLOT_RE = re.compile(r"\{(\w+)\}")

EXCLUDED_FROM_COVERAGE = {"student_familyname"}

# 装飾(文頭・文末の軽いバリエーション)
# 空文字の比率を下げ、単一スロット固定文でもバリエーションが出るようにする。
PREFIXES = ["", "", "やっぱり", "正直", "個人的に", "うーん、", "あー、",
            "そういえば", "ぶっちゃけ", "最近思うけど、", "ねえ、", "なんか"]
SUFFIXES_DECL = ["", "よね", "わ", "じゃん", "かな", "気がする", "と思う",
                 "んだよね", "気がするな", "なあ", "でしょ", "んじゃない"]


def template_slots(text):
    return SLOT_RE.findall(text)


# ============================================================
# 装飾: prefix/suffix を先に「決定」し、label と tts_input の双方に
# 同一の装飾を適用してズレを防ぐ。
# emoji や終端記号で終わる場合は文末(suffix/句点)をいじらない。
# ============================================================
def decide_decoration(base_text, rng, has_emoji_tail, act="statement"):
    """装飾(prefix, suffix, 句点付与)を決定して返す。実テキストには適用しない。
    base_text は emoji を除いた素のラベル本文(終端判定に使う)。
    act が statement 以外(question/command/quote/condition/compare/wondering)の
    場合、語尾 suffix は付けない(「使える?よね」等の破綻を防ぐ)。"""
    prefix = rng.choice(PREFIXES)
    if has_emoji_tail or (base_text and base_text[-1] in "。？！?!"):
        return {"prefix": prefix, "suffix": "", "add_period": False}
    if act != "statement":
        # 平叙以外は語尾を変えず、句点だけ補う
        return {"prefix": prefix, "suffix": "", "add_period": True}
    suffix = rng.choice(SUFFIXES_DECL)
    return {"prefix": prefix, "suffix": suffix, "add_period": True}


def apply_decoration(text, deco, is_tts=False):
    """決定済み装飾を text に適用。
    is_tts=True のときは emoji が元々付いていない前提(本文のみ)。"""
    body = text + deco["suffix"]
    if deco["add_period"] and body and body[-1] not in "。!！?？":
        body += "。"
    return (deco["prefix"] + body).strip()


# ============================================================
# 線形計画: 各テンプレの生成回数を決める(min-max, 元実装を踏襲)
# ============================================================
def solve_template_counts(template_texts, terms_db, min_count, excluded,
                          min_template_use=2, max_ratio=None,
                          emotions=None, neutral_max_ratio=None,
                          emotion_max_ratios=None, emotion_min_ratios=None):
    """
    minimize  z
    s.t.  sum_t a[t][v] x_t >= min_count          (下限)
          sum_t a[t][v] x_t <= z                  (上限を z に揃える)
          x_t >= min_template_use
          z >= min_count
          (max_ratio 指定時) z <= max_ratio * min_count   ← 相対上限で突出を締める
          (neutral_max_ratio 指定時)
              sum_{t: neutral} x_t <= neutral_max_ratio * sum_t x_t
              ← neutral テンプレの総生成回数を全体の一定割合以下に抑える
    a[t][v] = (テンプレ t のカテゴリ c スロット数) / |c|,  v in c
    """
    cat_terms = {c: [it["surface"] for it in pool] for c, pool in terms_db.items()}

    constrained = []
    for c, surfs in cat_terms.items():
        if c in excluded:
            continue
        for s in surfs:
            constrained.append((s, c))

    n_t = len(template_texts)
    n_v = len(constrained)
    A = np.zeros((n_v, n_t), dtype=float)

    tpl_slot_counts = []
    for text in template_texts:
        counts = Counter(template_slots(text))
        tpl_slot_counts.append(counts)

    for vi, (surf, cat) in enumerate(constrained):
        cat_size = len(cat_terms[cat])
        if cat_size == 0:
            continue
        for ti, counts in enumerate(tpl_slot_counts):
            k = counts.get(cat, 0)
            if k > 0:
                A[vi, ti] = k / cat_size

    n_vars = n_t + 1
    c_obj = np.zeros(n_vars)
    c_obj[-1] = 1.0

    A_lower = np.hstack([-A, np.zeros((n_v, 1))])
    b_lower = -np.full(n_v, float(min_count))
    A_upper = np.hstack([A, -np.ones((n_v, 1))])
    b_upper = np.zeros(n_v)
    A_ub = np.vstack([A_lower, A_upper])
    b_ub = np.concatenate([b_lower, b_upper])

    # 感情ごとの比率上限: 各 emotion e について
    #   sum_{t: emo==e} x_t <= r_e * sum_all x_t
    #   <=> (1-r_e)*sum_{e} x_t - r_e*sum_{others} x_t <= 0
    # neutral_max_ratio は後方互換(neutral だけに上限を課す簡易指定)。
    # emotion_max_ratios(dict)が渡されればそちらを優先し、全感情に課す。
    ratios = {}
    if emotion_max_ratios:
        ratios.update(emotion_max_ratios)
    elif neutral_max_ratio is not None:
        ratios["neutral"] = float(neutral_max_ratio)

    if ratios and emotions is not None:
        for target_emo, r in ratios.items():
            r = float(r)
            row = np.zeros(n_vars)
            for ti, emo in enumerate(emotions):
                row[ti] = (1.0 - r) if emo == target_emo else (-r)
            A_ub = np.vstack([A_ub, row])
            b_ub = np.concatenate([b_ub, [0.0]])

    # 感情ごとの比率下限: 各 emotion e について
    #   sum_{t: emo==e} x_t >= L_e * sum_all x_t
    #   <=> -(1-L_e)*sum_{e} x_t + L_e*sum_{others} x_t <= 0
    # 上限に達しない感情が下限(放置)に沈むのを防ぎ、全感情を一定量確保する。
    if emotion_min_ratios and emotions is not None:
        for target_emo, L in emotion_min_ratios.items():
            L = float(L)
            row = np.zeros(n_vars)
            for ti, emo in enumerate(emotions):
                row[ti] = -(1.0 - L) if emo == target_emo else L
            A_ub = np.vstack([A_ub, row])
            b_ub = np.concatenate([b_ub, [0.0]])

    z_upper = None if max_ratio is None else float(max_ratio) * min_count
    bounds = [(min_template_use, None)] * n_t + [(float(min_count), z_upper)]

    res = linprog(c=c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        print(f"WARNING: linprog failed: {res.message}")
        fallback = math.ceil(min_count * 3)
        return [fallback] * n_t, None

    x_cont = res.x[:n_t]
    z_val = res.x[-1]
    print(f"  LP solution: z (max expected occurrences) = {z_val:.2f}")
    x_int = [int(math.ceil(v)) for v in x_cont]
    return x_int, x_cont


# ============================================================
# 用語選択: 使用回数最小を優先
# ============================================================
def sample_term(category, terms_db, usage_counter, rng, exclude_surfaces=None):
    pool = terms_db[category]
    if exclude_surfaces is None:
        exclude_surfaces = set()
    candidates = [it for it in pool if it["surface"] not in exclude_surfaces]
    if not candidates:
        candidates = pool
    min_used = min(usage_counter[category][it["surface"]] for it in candidates)
    least_used = [it for it in candidates
                  if usage_counter[category][it["surface"]] == min_used]
    return rng.choice(least_used)


def maybe_concat(records_buffer, rng, concat_prob=0.35):
    """生成済みレコード列の一部を2文連結して長文化&重複削減する。

    連結は label/tts 双方で行い、emoji は各文の位置を保つ。
    同程度の register 同士をつなぐと自然(narration同士、casual同士など)。
    連結対象は「単一スロットになりがちで重複しやすい casual statement」を優先。
    返り値は新しいレコード列(連結済み)。
    """
    # register ごとに束ねる
    by_reg = defaultdict(list)
    for r in records_buffer:
        by_reg[r["register"]].append(r)

    out = []
    for reg, recs in by_reg.items():
        rng.shuffle(recs)
        i = 0
        # narration/phone/fast/slow は雰囲気が壊れやすいので連結しない
        allow_concat = reg in ("casual", "polite")
        while i < len(recs):
            # 連結は同一 emotion 同士のみ(TTSスタイルが1文1指定のため、
            # 異なる感情を1音声に混ぜるとスタイル指定が曖昧になる)
            same_emotion = (
                i + 1 < len(recs) and recs[i]["emotion"] == recs[i + 1]["emotion"]
            )
            if allow_concat and same_emotion and rng.random() < concat_prob:
                a, b = recs[i], recs[i + 1]
                merged = {
                    "id": None,
                    "text": _join(a["text"], b["text"]),
                    "act": a["act"],            # 先頭の属性を代表に
                    "emotion": a["emotion"],
                    "register": reg,
                    "used_terms": a["used_terms"] + b["used_terms"],
                    "used_emojis": a["used_emojis"] + b["used_emojis"],
                    "has_emoji": a["has_emoji"] or b["has_emoji"],
                }
                out.append(merged)
                i += 2
            else:
                out.append(recs[i])
                i += 1
    rng.shuffle(out)
    return out


def _join(s1, s2):
    """2文を自然に連結。s1 の末尾が句点/記号/emojiならそのまま、なければ句点を補う。"""
    s1 = s1.rstrip()
    if s1 and s1[-1] not in "。！？!?）」":
        # emoji で終わる場合はそのまま、それ以外は句点
        if not _ends_with_emoji(s1):
            s1 += "。"
    return s1 + s2


def _ends_with_emoji(s):
    if not s:
        return False
    # ざっくり: 最後の文字が記号/絵文字領域か
    cp = ord(s[-1])
    return cp >= 0x1F000 or 0x2600 <= cp <= 0x27BF or cp in (0x203C, 0x2049) \
        or 0xFE00 <= cp <= 0xFE0F


def fill_record(rec, terms_db, emoji_db, rng, usage_counter):
    """1レコードを用語で埋める。装飾前の状態で返す。

    返り値:
      label_body : 表記(surface)で埋めた本文(emojiなし)
      tts_body   : 読み(reading)で埋めた本文(emojiなし)
      used_terms : 使用用語リスト
      emoji      : 付与するemoji文字列 or None
      emoji_pos  : "head"/"tail"
    """
    used_terms = []
    used_in_sentence = defaultdict(set)

    slots_seq = template_slots(rec["text"])
    decided = []
    for cat in slots_seq:
        item = sample_term(cat, terms_db, usage_counter, rng,
                           exclude_surfaces=used_in_sentence[cat])
        used_in_sentence[cat].add(item["surface"])
        usage_counter[cat][item["surface"]] += 1
        used_terms.append({"surface": item["surface"], "category": cat,
                          "reading": item["reading"]})
        decided.append(item)

    it1 = iter(decided)
    label_body = SLOT_RE.sub(lambda m: next(it1)["surface"], rec["text"])
    it2 = iter(decided)
    tts_body = SLOT_RE.sub(lambda m: next(it2)["reading"], rec["text"])

    emoji = None
    emoji_pos = rec["emoji_pos"]
    if rec["emoji"]:
        key = rec["emoji_key"] or rec["emotion"]
        emoji = rng.choice(emoji_db[key])

    return label_body, tts_body, used_terms, emoji, emoji_pos


# ============================================================
# プロット
# ============================================================
def plot_term_frequencies(usage_counter, terms_db, plot_path, min_count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm

    for font_name in ["IPAexGothic", "Noto Sans CJK JP", "TakaoGothic",
                      "Hiragino Sans", "Yu Gothic", "Noto Sans JP"]:
        if any(font_name in f.name for f in fm.fontManager.ttflist):
            plt.rcParams["font.family"] = font_name
            break

    ordered_cats = [c for c in terms_db if c not in EXCLUDED_FROM_COVERAGE] + \
                   [c for c in terms_db if c in EXCLUDED_FROM_COVERAGE]

    labels, counts, colors = [], [], []
    boundaries = []
    cmap = plt.get_cmap("tab20")
    cat_color = {c: cmap(i % 20) for i, c in enumerate(ordered_cats)}

    x_pos = 0
    for cat in ordered_cats:
        pool = terms_db[cat]
        items = sorted(pool, key=lambda it: -usage_counter[cat][it["surface"]])
        boundaries.append((cat, x_pos, x_pos + len(items)))
        for it in items:
            labels.append(it["surface"])
            counts.append(usage_counter[cat][it["surface"]])
            colors.append(cat_color[cat])
            x_pos += 1

    n_terms = len(labels)
    width = max(20, n_terms * 0.08)
    fig, ax = plt.subplots(figsize=(width, 8))
    ax.bar(range(n_terms), counts, color=colors, width=0.8)
    ax.set_xticks(range(n_terms))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_ylabel("出現回数")
    ax.set_title(f"用語ごとの出現回数 (min_count={min_count})")
    ax.axhline(y=min_count, color="red", linestyle="--", linewidth=0.8,
               label=f"min_count = {min_count}")
    ax.legend(loc="upper right")

    ymax = max(counts) if counts else 1
    for cat, x_start, x_end in boundaries:
        ax.axvline(x=x_start - 0.5, color="gray", linewidth=0.3, alpha=0.5)
        ax.text((x_start + x_end - 1) / 2, ymax * 1.02, cat,
                ha="center", va="bottom", fontsize=8, color=cat_color[cat])
    ax.set_ylim(0, ymax * 1.15)
    ax.set_xlim(-0.5, n_terms - 0.5)
    plt.tight_layout()

    plot_path = pathlib.Path(plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"plot saved: {plot_path}")


# ============================================================
# メイン
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", default="../data/prompts/templates.yaml")
    ap.add_argument("--terms", default="../data/terms/terms.json")
    ap.add_argument("--emojis", default="../data/prompts/emoji_styles.json")
    ap.add_argument("--output", default="../data/intermediate/sentences.jsonl")
    ap.add_argument("--plot", default="../data/intermediate/term_frequency.png")
    ap.add_argument("--min-count", type=int, default=30,
                    help="全用語の期待最低出現回数")
    ap.add_argument("--min-template-use", type=int, default=2)
    ap.add_argument("--max-ratio", type=float, default=None,
                    help="最大出現回数の上限を min_count の何倍に締めるか(例 1.5)")
    ap.add_argument("--concat-prob", type=float, default=0.35,
                    help="隣接文を連結して長文化する確率(casual/politeのみ)")
    ap.add_argument("--neutral-max-ratio", type=float, default=0.4,
                    help="neutralテンプレの総生成回数を全体のこの割合未満に抑える")
    ap.add_argument("--emotion-cap", type=float, default=0.12,
                    help="neutral以外の各感情1種あたりの生成回数上限(全体比)")
    ap.add_argument("--emotion-floor", type=float, default=0.025,
                    help="neutral以外の各感情1種あたりの生成回数下限(全体比)")
    ap.add_argument("--limit", type=int, default=None,
                    help="試走用: LP後のタスクを先頭N件に切る(均等性は保証されない)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.limit is not None and args.limit <= 0:
        ap.error("--limit must be positive")
    if args.min_count < 0 or args.min_template_use < 0:
        ap.error("--min-count and --min-template-use must not be negative")

    rng = random.Random(args.seed)
    with open(args.terms, encoding="utf-8") as f:
        terms_db = {k: v for k, v in json.load(f).items() if v}
    with open(args.emojis, encoding="utf-8") as f:
        emoji_db = json.load(f)

    records = load_templates(args.templates, terms_db, emoji_db)
    s = summarize(records)
    print(f"templates expanded: {s['total']} (emoji: {s['with_emoji']})")
    print(f"  by act: {s['by_act']}")

    template_texts = [r["text"] for r in records]
    template_emotions = [r["emotion"] for r in records]

    # 感情ごと上限: neutral は --neutral-max-ratio、その他は --emotion-cap 一律。
    # 受け皿(各感情の単独スロット受け)が揃っている前提で、上限が分散を強制する。
    # 同一 seed でも制約行の順が異なると LP 解の丸め結果が変わり得る。
    present_emotions = sorted(set(template_emotions))
    emotion_caps = {}
    emotion_floors = {}
    for e in present_emotions:
        if e == "neutral":
            emotion_caps[e] = args.neutral_max_ratio
            # neutral には下限を課さない(上限のみ)
        else:
            emotion_caps[e] = args.emotion_cap
            emotion_floors[e] = args.emotion_floor

    print(f"solving LP for min_count={args.min_count} ...")
    x_int, x_cont = solve_template_counts(
        template_texts, terms_db, args.min_count, EXCLUDED_FROM_COVERAGE,
        min_template_use=args.min_template_use, max_ratio=args.max_ratio,
        emotions=template_emotions, emotion_max_ratios=emotion_caps,
        emotion_min_ratios=emotion_floors,
    )
    total = sum(x_int)
    if not total:
        ap.error("No sentences to generate. Check templates and count settings.")
    if x_cont is None:
        print(f"WARNING: using fallback counts ({total} sentences). LP constraints are not guaranteed.")
    else:
        print(f"LP solved. total sentences to generate: {total}")

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    usage_counter = {c: Counter() for c in terms_db}

    tasks = []
    for ti, rec in enumerate(records):
        tasks.extend([rec] * x_int[ti])
    rng.shuffle(tasks)

    if args.limit:
        tasks = tasks[:args.limit]
        print(f"[limit] 試走モード: {len(tasks)} 文だけ生成(カバレッジ/均等性は保証されない)")

    n = 0
    buffer = []
    for rec in tasks:
        label_body, tts_body, used, emoji, emoji_pos = fill_record(
            rec, terms_db, emoji_db, rng, usage_counter
        )
        has_emoji_tail = (emoji is not None and emoji_pos == "tail")
        deco = decide_decoration(label_body, rng, has_emoji_tail, act=rec["act"])
        label_text = apply_decoration(label_body, deco)
        if emoji is not None:
            if emoji_pos == "head":
                label_text = emoji + label_text
            else:
                label_text = label_text + emoji
        buffer.append({
            "text": label_text,
            "act": rec["act"],
            "emotion": rec["emotion"],
            "register": rec["register"],
            "used_terms": [u["surface"] for u in used],
            "used_emojis": [emoji] if emoji else [],
            "has_emoji": emoji is not None,
        })

    # 文連結パス(重複削減 + 長文化)
    buffer = maybe_concat(buffer, rng, concat_prob=args.concat_prob)

    seen = set()
    len_hist = Counter()
    with open(out_path, "w", encoding="utf-8") as fout:
        for item in buffer:
            item["id"] = f"{n:05d}"
            seen.add(item["text"])
            len_hist[len(item["text"]) // 10 * 10] += 1
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            n += 1

    dup = n - len(seen)
    print(f"generated: {n} sentences ({dup} duplicates by label text, "
          f"{dup/n*100:.1f}%)")

    # 長さ分布
    print("length distribution (chars):")
    for b in sorted(len_hist):
        bar = "#" * (len_hist[b] * 40 // max(len_hist.values()))
        print(f"  {b:3d}-{b+9:3d}: {len_hist[b]:5d} {bar}")

    # カバレッジ / 最低回数レポート
    below, uncovered = [], []
    for cat, pool in terms_db.items():
        if cat in EXCLUDED_FROM_COVERAGE:
            continue
        for it in pool:
            cnt = usage_counter[cat][it["surface"]]
            if cnt < 1:
                uncovered.append((cat, it["surface"]))
            elif cnt < args.min_count:
                below.append((cat, it["surface"], cnt))

    if uncovered:
        print(f"WARNING: {len(uncovered)} terms not covered:")
        for cat, sf in uncovered[:10]:
            print(f"  [{cat}] {sf}")
    else:
        print("coverage OK: all required terms appear >= 1 time.")
    if below:
        print(f"NOTE: {len(below)} terms below min_count={args.min_count}:")
        for cat, sf, cnt in below[:10]:
            print(f"  [{cat}] {sf} = {cnt}")
    elif not uncovered:
        print(f"all constrained terms reached >= {args.min_count}.")

    # 出現回数の均等性(カテゴリ別 min/max/mean)
    print("uniformity per category (min / mean / max):")
    for cat, pool in terms_db.items():
        if cat in EXCLUDED_FROM_COVERAGE:
            continue
        cs = [usage_counter[cat][it["surface"]] for it in pool]
        print(f"  {cat:22s}: {min(cs):4d} / {sum(cs)/len(cs):6.1f} / {max(cs):4d}")

    plot_term_frequencies(usage_counter, terms_db, args.plot, args.min_count)


if __name__ == "__main__":
    main()
