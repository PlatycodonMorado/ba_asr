#!/usr/bin/env python3
"""
正解ラベル付き評価データを用いた 2モデル比較・統計検定スクリプト（標準ライブラリのみ）。

機能:
  1. テキスト正規化: NFKC 正規化（濁点・半濁点を保持; remove_diacritics は絶対に行わない）、
     小文字化、句読点・記号・空白の除去、外部置換表（JSON）による表記ゆれ吸収
  2. 全体およびタグ別（normal / fast / quiet 等、カンマ区切り複数タグ対応）の Micro CER
     （全発話の誤り文字数合計 ÷ 全発話の正解文字数合計）および置換/挿入/削除内訳
  3. terms.json に基づく「最長一致・単一パス正規表現」ドメイン用語評価
     （部分一致の二重計上を防止し、再現率・適合率・過剰出力数を算出）
  4. 統計検定（Model A vs Model B）:
     - 発話単位の対応ありブートストラップ（10,000回、CER差 B-A および用語再現率差 B-A の 95%信頼区間）
     - 符号検定（Sign Test、両側 p値）

入力モード（いずれかを選択）:
  [モード1] 下書き/ラベルCSV直接比較（real63_labels_draft.csv の hyp_prev vs hyp_curr）:
      python3 scripts/eval_labeled_compare.py --labels data/eval_labels.csv

  [モード2] 任意の eval_real_ct2.py サマリーJSON 2本 + ラベルCSV比較:
      python3 scripts/eval_labeled_compare.py \
        --labels data/eval_labels.csv \
        --summary-a outputs/eval_reports/runA_summary.json --field-a lora --name-a model_A \
        --summary-b outputs/eval_reports/runB_summary.json --field-b lora --name-b model_B

  [モード3] 統合JSONL直接比較（1行に ref, hyp_a, hyp_b, tag を含む形式）:
      python3 scripts/eval_labeled_compare.py --input path/to/eval.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import unicodedata
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any


# ============================================================
# Text Normalization (NFKC + lowercase + strip P/S/Z/C + replacements)
# ============================================================

def _strip_pszc(s: str) -> str:
    """
    Unicode カテゴリの先頭が P(句読点), S(記号), Z(空白), C(制御) の文字を除去。
    NFKC 正規化後に呼ぶため、濁点・半濁点は基底文字と合成済み（Lo）であり絶対に消えない。
    長音記号「ー」および踊り字「々」はカテゴリ Lm のため保持される。
    """
    return "".join(c for c in s if unicodedata.category(c)[0] not in "PSZC")


def load_replacements(path: Path | None) -> list[tuple[str, str]]:
    """
    外部置換表 JSON を読み込む。
    対応形式:
      1) {"replacements": [{"from": "...", "to": "..."}, ...]}
      2) [{"from": "...", "to": "..."}, ...]
      3) {"from_str": "to_str", ...}
    """
    if path is None:
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    pairs: list[tuple[str, str]] = []

    if isinstance(raw, dict) and "replacements" in raw and isinstance(raw["replacements"], list):
        items = raw["replacements"]
        for it in items:
            src = _strip_pszc(unicodedata.normalize("NFKC", str(it["from"])).lower())
            dst = _strip_pszc(unicodedata.normalize("NFKC", str(it["to"])).lower())
            if src:
                pairs.append((src, dst))
    elif isinstance(raw, list):
        for it in raw:
            if isinstance(it, dict):
                src_raw, dst_raw = it["from"], it["to"]
            else:
                src_raw, dst_raw = it[0], it[1]
            src = _strip_pszc(unicodedata.normalize("NFKC", str(src_raw)).lower())
            dst = _strip_pszc(unicodedata.normalize("NFKC", str(dst_raw)).lower())
            if src:
                pairs.append((src, dst))
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if str(k).startswith("_"):
                continue
            src = _strip_pszc(unicodedata.normalize("NFKC", str(k)).lower())
            dst = _strip_pszc(unicodedata.normalize("NFKC", str(v)).lower())
            if src:
                pairs.append((src, dst))
    else:
        raise ValueError(f"Unsupported replacement table structure in {path}")

    return pairs


def normalize_text(text: str, replacements: list[tuple[str, str]]) -> str:
    # NFKC（互換分解→正準合成）。NFKD / remove_diacritics は絶対に使わない。
    s = unicodedata.normalize("NFKC", str(text)).lower()
    s = _strip_pszc(s)
    for src, dst in replacements:
        if src in s:
            s = s.replace(src, dst)
    return s


# ============================================================
# Edit Distance (with S / I / D counts)
# ============================================================

def edit_ops(ref: str, hyp: str) -> tuple[int, int, int, int]:
    """
    文字単位編集距離と操作内訳を返す: (distance, substitutions, insertions, deletions)
    """
    n = len(ref)
    m = len(hyp)
    if n == 0:
        return (m, 0, m, 0)
    if m == 0:
        return (n, 0, 0, n)

    prev: list[tuple[int, int, int, int]] = [(j, 0, j, 0) for j in range(m + 1)]
    for i, r_ch in enumerate(ref, start=1):
        c0, s0, ins0, d0 = prev[0]
        cur: list[tuple[int, int, int, int]] = [(c0 + 1, s0, ins0, d0 + 1)]
        for j, h_ch in enumerate(hyp, start=1):
            c_sub, s_sub, ins_sub, d_sub = prev[j - 1]
            if r_ch == h_ch:
                best = (c_sub, s_sub, ins_sub, d_sub)
            else:
                best = (c_sub + 1, s_sub + 1, ins_sub, d_sub)

            c_del, s_del, ins_del, d_del = prev[j]
            cand_del = (c_del + 1, s_del, ins_del, d_del + 1)
            if cand_del[0] < best[0]:
                best = cand_del

            c_ins, s_ins, ins_ins, d_ins = cur[j - 1]
            cand_ins = (c_ins + 1, s_ins, ins_ins + 1, d_ins)
            if cand_ins[0] < best[0]:
                best = cand_ins

            cur.append(best)
        prev = cur

    return prev[-1]


# ============================================================
# Longest-match Domain Terms (No partial-match double counting)
# ============================================================

def load_domain_term_pattern(
    terms_path: Path,
    replacements: list[tuple[str, str]],
    exclude_categories: set[str],
) -> tuple[list[str], re.Pattern[str] | None]:
    """
    terms.json（または 1行1語の .txt）を読み込み、正規化済みの用語を長い順に並べた
    単一パス最長一致正規表現を返す。
    例: 「水着ハナコ」がマッチした位置で「ハナコ」を二重計上しない。
    """
    raw_terms: set[str] = set()
    if terms_path.suffix.lower() == ".json":
        data = json.loads(terms_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for cat, items in data.items():
                if cat in exclude_categories:
                    continue
                for item in items:
                    surf = item.get("surface") if isinstance(item, dict) else str(item)
                    if surf:
                        raw_terms.add(str(surf).strip())
        elif isinstance(data, list):
            for item in data:
                surf = item.get("surface") if isinstance(item, dict) else str(item)
                if surf:
                    raw_terms.add(str(surf).strip())
    else:
        for line in terms_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                raw_terms.add(line)

    norm_terms = sorted(
        {normalize_text(t, replacements) for t in raw_terms if normalize_text(t, replacements)},
        key=len,
        reverse=True,
    )
    if not norm_terms:
        return [], None
    pattern = re.compile("|".join(re.escape(t) for t in norm_terms))
    return norm_terms, pattern


def count_longest_match_terms(
    norm_ref: str,
    norm_hyp: str,
    pattern: re.Pattern[str] | None,
) -> dict[str, Any]:
    """
    最長一致・非重複マッチで ref と hyp 中のドメイン用語出現回数を集計し、
    hit / miss / extra（過剰出力数）および用語別の内訳を返す。
    """
    if pattern is None:
        return {"hit": 0, "miss": 0, "extra": 0, "ref_counter": Counter(), "hyp_counter": Counter()}

    ref_c = Counter(m.group(0) for m in pattern.finditer(norm_ref))
    hyp_c = Counter(m.group(0) for m in pattern.finditer(norm_hyp))

    hit = 0
    miss = 0
    for term, r_cnt in ref_c.items():
        h_cnt = hyp_c.get(term, 0)
        hit += min(r_cnt, h_cnt)
        miss += max(r_cnt - h_cnt, 0)

    extra = 0
    for term, h_cnt in hyp_c.items():
        r_cnt = ref_c.get(term, 0)
        extra += max(h_cnt - r_cnt, 0)

    return {
        "hit": hit,
        "miss": miss,
        "extra": extra,
        "ref_counter": ref_c,
        "hyp_counter": hyp_c,
    }


# ============================================================
# Input Loading (CSV / JSONL / eval_real_ct2 summary JSON)
# ============================================================

def parse_tags(raw_tag: str | None) -> list[str]:
    if not raw_tag:
        return []
    parts = re.split(r"[,;+/\s]+", str(raw_tag).strip())
    tags: list[str] = []
    for p in parts:
        p = p.strip().lower()
        if p and p not in tags:
            tags.append(p)
    return tags


AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


def _prediction(row: dict[str, Any], field: str) -> str:
    # 認識結果が空文字なら全削除。列の欠落や null は評価不能。
    if not isinstance(row.get(field), str):
        raise ValueError(f"Missing or invalid prediction '{field}'. Check columns or --summary-a/--summary-b.")
    return row[field].strip()


def _audio_stem(value: str) -> str:
    # ID の "z.2" を拡張子付きのファイル名と誤認しない。
    p = Path(value)
    return p.stem if p.suffix.lower() in AUDIO_EXTENSIONS else p.name


def load_summary_hyp_map(summary_path: Path, field: str) -> dict[str, dict[str, dict[int, str]]]:
    """完全な ID・パス・ファイル名 (exact) と拡張子なしの名前 (stem) から、行番号と予測を引く。"""
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    samples = data.get("samples") if isinstance(data, dict) else data
    if not isinstance(samples, list):
        raise ValueError(f"Expected a list of samples in {summary_path}")
    mapping: dict[str, dict[str, dict[int, str]]] = {"exact": {}, "stem": {}}
    for i, row in enumerate(samples):
        hyp = _prediction(row, field)
        for key_field in ("filename", "id", "audio"):
            val = str(row.get(key_field) or "")
            if val:
                for key in (val, Path(val).name):
                    mapping["exact"].setdefault(key, {})[i] = hyp
                mapping["stem"].setdefault(_audio_stem(val), {})[i] = hyp
    return mapping


def load_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    if args.input is not None:
        # 統合 JSONL モード (ref, hyp_a, hyp_b, tag)
        with args.input.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if args.col_ref not in row:
                    raise ValueError(f"Missing reference column {args.col_ref!r} at line {idx}")
                ref = str(row[args.col_ref] or "").strip()
                if not ref:
                    continue
                # 列名を指定した場合、別の列の予測で代用しない。
                col_a, col_b = args.col_hyp_a, args.col_hyp_b
                if col_a == "hyp_prev" and col_a not in row:
                    col_a = "hyp_a"
                if col_b == "hyp_curr" and col_b not in row:
                    col_b = "hyp_b"
                records.append({
                    "id": str(row.get("id") or row.get("audio_id") or f"row_{idx:04d}"),
                    "ref": ref,
                    "hyp_a": _prediction(row, col_a),
                    "hyp_b": _prediction(row, col_b),
                    "tags": parse_tags(row.get(args.col_tag) or row.get("tag")),
                })
        return records

    if args.labels is None:
        raise ValueError("Specify either --labels (CSV/TSV/JSONL) or --input (JSONL).")

    map_a = load_summary_hyp_map(args.summary_a, args.field_a) if args.summary_a else None
    map_b = load_summary_hyp_map(args.summary_b, args.field_b) if args.summary_b else None

    def _lookup(hmap: dict[str, dict[str, dict[int, str]]] | None, row: dict[str, Any], fallback_col: str) -> str:
        if hmap is None:
            return _prediction(row, fallback_col)
        fields = (args.col_id, "audio_id", "filename", "id", "audio_path", "audio")
        values = [str(row[k]) for k in dict.fromkeys(fields) if row.get(k)]
        exact = [hmap["exact"].get(v) or hmap["exact"].get(Path(v).name) for v in values]
        stems = [hmap["stem"].get(_audio_stem(v)) for v in values]
        # 拡張子なしの照合は、完全な ID やファイル名で見つからない場合だけ使う。
        for hits in (exact, stems):
            hits = [h for h in hits if h]
            if hits:
                matched = set(hits[0]).intersection(*hits[1:])
                if len(matched) != 1:
                    raise ValueError(f"Ambiguous summary match for {values}. Use a unique filename or ID.")
                return hits[0][matched.pop()]
        raise KeyError(f"Could not match row {row.get(args.col_id)!r} in summary JSON.")

    suffix = args.labels.suffix.lower()
    raw_rows: list[dict[str, Any]] = []
    if suffix == ".jsonl":
        with args.labels.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_rows.append(json.loads(line))
    elif suffix in {".csv", ".tsv"}:
        delim = "\t" if suffix == ".tsv" else ","
        with args.labels.open("r", encoding="utf-8-sig", newline="") as f:
            raw_rows = list(csv.DictReader(f, delimiter=delim))
    else:
        raise ValueError(f"Unsupported labels file format: {args.labels}")

    for idx, row in enumerate(raw_rows, start=1):
        rec_id = str(row.get(args.col_id) or row.get("filename") or row.get("id") or f"row_{idx:04d}")
        ref = str(row.get(args.col_ref) or "").strip()
        if not ref:
            continue
        records.append({
            "id": rec_id,
            "ref": ref,
            "hyp_a": _lookup(map_a, row, args.col_hyp_a),
            "hyp_b": _lookup(map_b, row, args.col_hyp_b),
            "tags": parse_tags(row.get(args.col_tag)),
        })

    return records


# ============================================================
# Metrics & Statistical Tests
# ============================================================

def sign_test_two_sided(wins: int, losses: int) -> float:
    """正確な両側二項符号検定の p 値。"""
    n = wins + losses
    if n == 0:
        return 1.0
    k = max(wins, losses)
    tail = sum(comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_stats(
    items: list[dict[str, Any]],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """
    発話単位の対応ありブートストラップ（デフォルト 10,000 回）と符号検定を実行。
    """
    n = len(items)
    if n == 0:
        return {"n": 0}

    rng = random.Random(seed)
    cer_diffs: list[float] = []
    term_diffs: list[float] = []

    for _ in range(n_boot):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        ref_chars = sum(p["ref_len"] for p in sample)
        if ref_chars > 0:
            cer_a = 100.0 * sum(p["dist_a"] for p in sample) / ref_chars
            cer_b = 100.0 * sum(p["dist_b"] for p in sample) / ref_chars
            cer_diffs.append(cer_b - cer_a)

        ref_terms = sum(p["term_total"] for p in sample)
        if ref_terms > 0:
            rec_a = 100.0 * sum(p["term_hit_a"] for p in sample) / ref_terms
            rec_b = 100.0 * sum(p["term_hit_b"] for p in sample) / ref_terms
            term_diffs.append(rec_b - rec_a)

    cer_diffs.sort()
    lo_idx = int(0.025 * len(cer_diffs))
    hi_idx = max(0, int(0.975 * len(cer_diffs)) - 1)
    cer_ci_lo = cer_diffs[lo_idx] if cer_diffs else 0.0
    cer_ci_hi = cer_diffs[hi_idx] if cer_diffs else 0.0
    cer_b_better_prob = (sum(d < 0 for d in cer_diffs) / len(cer_diffs)) if cer_diffs else 0.0

    if cer_ci_hi < 0.0:
        cer_verdict = "有意に改善 (B < A, p<0.05相当)"
    elif cer_ci_lo > 0.0:
        cer_verdict = "有意に悪化 (B > A, p<0.05相当)"
    else:
        cer_verdict = "統計的有意差なし (95%CIが0を跨ぐ)"

    term_boot: dict[str, Any] | None = None
    if term_diffs:
        term_diffs.sort()
        t_lo = term_diffs[int(0.025 * len(term_diffs))]
        t_hi = term_diffs[max(0, int(0.975 * len(term_diffs)) - 1)]
        t_better = sum(d > 0 for d in term_diffs) / len(term_diffs)
        if t_lo > 0.0:
            t_verdict = "有意に改善 (B > A, p<0.05相当)"
        elif t_hi < 0.0:
            t_verdict = "有意に悪化 (B < A, p<0.05相当)"
        else:
            t_verdict = "統計的有意差なし (95%CIが0を跨ぐ)"
        term_boot = {
            "ci95_lo_pt": round(t_lo, 2),
            "ci95_hi_pt": round(t_hi, 2),
            "b_better_prob": round(t_better, 4),
            "verdict": t_verdict,
        }

    wins = sum(p["dist_b"] < p["dist_a"] for p in items)
    losses = sum(p["dist_b"] > p["dist_a"] for p in items)
    ties = n - wins - losses
    p_sign = sign_test_two_sided(wins, losses)

    return {
        "n": n,
        "n_boot": n_boot,
        "cer_diff_b_minus_a": {
            "ci95_lo_pt": round(cer_ci_lo, 2),
            "ci95_hi_pt": round(cer_ci_hi, 2),
            "b_better_prob": round(cer_b_better_prob, 4),
            "verdict": cer_verdict,
        },
        "term_recall_diff_b_minus_a": term_boot,
        "sign_test": {
            "wins_b": wins,
            "losses_b": losses,
            "ties": ties,
            "p_value_two_sided": round(p_sign, 4),
        },
    }


def summarize_slice(items: list[dict[str, Any]], n_boot: int, seed: int, run_boot: bool = True) -> dict[str, Any]:
    ref_chars = sum(p["ref_len"] for p in items)
    dist_a = sum(p["dist_a"] for p in items)
    dist_b = sum(p["dist_b"] for p in items)

    cer_a = (100.0 * dist_a / ref_chars) if ref_chars > 0 else 0.0
    cer_b = (100.0 * dist_b / ref_chars) if ref_chars > 0 else 0.0

    term_total = sum(p["term_total"] for p in items)
    hit_a = sum(p["term_hit_a"] for p in items)
    hit_b = sum(p["term_hit_b"] for p in items)
    extra_a = sum(p["term_extra_a"] for p in items)
    extra_b = sum(p["term_extra_b"] for p in items)

    rec_a = (100.0 * hit_a / term_total) if term_total > 0 else None
    rec_b = (100.0 * hit_b / term_total) if term_total > 0 else None
    prec_a = (100.0 * hit_a / (hit_a + extra_a)) if (hit_a + extra_a) > 0 else None
    prec_b = (100.0 * hit_b / (hit_b + extra_b)) if (hit_b + extra_b) > 0 else None

    stats = paired_bootstrap_stats(items, n_boot=n_boot, seed=seed) if (run_boot and items) else None

    return {
        "utterances": len(items),
        "ref_chars": ref_chars,
        "cer_a_pct": round(cer_a, 2),
        "cer_b_pct": round(cer_b, 2),
        "cer_diff_pt": round(cer_b - cer_a, 2),
        "edits_a": {
            "dist": dist_a,
            "sub": sum(p["sub_a"] for p in items),
            "ins": sum(p["ins_a"] for p in items),
            "del": sum(p["del_a"] for p in items),
        },
        "edits_b": {
            "dist": dist_b,
            "sub": sum(p["sub_b"] for p in items),
            "ins": sum(p["ins_b"] for p in items),
            "del": sum(p["del_b"] for p in items),
        },
        "terms": {
            "ref_total": term_total,
            "hit_a": hit_a,
            "hit_b": hit_b,
            "extra_a": extra_a,
            "extra_b": extra_b,
            "recall_a_pct": round(rec_a, 2) if rec_a is not None else None,
            "recall_b_pct": round(rec_b, 2) if rec_b is not None else None,
            "recall_diff_pt": round(rec_b - rec_a, 2) if (rec_a is not None and rec_b is not None) else None,
            "precision_a_pct": round(prec_a, 2) if prec_a is not None else None,
            "precision_b_pct": round(prec_b, 2) if prec_b is not None else None,
        },
        "stats": stats,
    }


# ============================================================
# Console & Markdown Formatting
# ============================================================

def _fmt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.2f}%"


def print_report(
    name_a: str,
    name_b: str,
    overall: dict[str, Any],
    by_tag: dict[str, dict[str, Any]],
) -> None:
    print("=" * 78)
    print(f"LABELED COMPARISON: A={name_a}  vs  B={name_b}")
    print("=" * 78)

    def _print_block(label: str, s: dict[str, Any]) -> None:
        t = s["terms"]
        print(
            f"[{label}] 発話数={s['utterances']} (正解文字数={s['ref_chars']})\n"
            f"  CER (Micro) : A={s['cer_a_pct']:.2f}%  B={s['cer_b_pct']:.2f}%  "
            f"(差 B-A = {s['cer_diff_pt']:+.2f} pt)\n"
            f"  用語再現率  : A={_fmt_pct(t['recall_a_pct'])} ({t['hit_a']}/{t['ref_total']}, 過剰={t['extra_a']})  "
            f"B={_fmt_pct(t['recall_b_pct'])} ({t['hit_b']}/{t['ref_total']}, 過剰={t['extra_b']})"
        )
        st = s.get("stats")
        if st and "cer_diff_b_minus_a" in st:
            cd = st["cer_diff_b_minus_a"]
            sg = st["sign_test"]
            print(
                f"  Bootstrap({st['n_boot']}) CER差(B-A) 95%CI: "
                f"[{cd['ci95_lo_pt']:+.2f}, {cd['ci95_hi_pt']:+.2f}] pt | "
                f"B優位確率={cd['b_better_prob']:.3f} | {cd['verdict']}"
            )
            if st.get("term_recall_diff_b_minus_a"):
                td = st["term_recall_diff_b_minus_a"]
                print(
                    f"  Bootstrap({st['n_boot']}) 用語再現率差(B-A) 95%CI: "
                    f"[{td['ci95_lo_pt']:+.2f}, {td['ci95_hi_pt']:+.2f}] pt | "
                    f"B優位確率={td['b_better_prob']:.3f} | {td['verdict']}"
                )
            print(
                f"  符号検定    : B勝ち={sg['wins_b']} / B負け={sg['losses_b']} / "
                f"引き分け={sg['ties']} | 両側 p={sg['p_value_two_sided']:.4f}"
            )

    _print_block("全体", overall)
    for tag, sub in by_tag.items():
        print("-" * 78)
        _print_block(f"tag:{tag}", sub)
    print("=" * 78)


def write_markdown(
    path: Path,
    name_a: str,
    name_b: str,
    overall: dict[str, Any],
    by_tag: dict[str, dict[str, Any]],
    per_utt: list[dict[str, Any]],
) -> None:
    def _esc(s: str) -> str:
        return str(s).replace("|", "\\|").replace("\n", " ")

    lines = [
        f"# 正解ラベル付き 2モデル比較・統計検定レポート（A: `{name_a}` vs B: `{name_b}`）",
        "",
        "## 1. 全体・タグ別サマリー",
        "",
        "| 区分 | 発話数 | 正解文字数 | CER A | CER B | CER差 (B-A) | 用語再現率 A (過剰) | 用語再現率 B (過剰) | CER 95%CI (B-A) | 符号検定 p値 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]

    def _row_line(label: str, s: dict[str, Any]) -> str:
        t = s["terms"]
        st = s.get("stats") or {}
        ci = st.get("cer_diff_b_minus_a")
        ci_str = f"[{ci['ci95_lo_pt']:+.2f}, {ci['ci95_hi_pt']:+.2f}] pt" if ci else "—"
        sg = st.get("sign_test")
        p_str = f"{sg['p_value_two_sided']:.4f} ({sg['wins_b']}勝/{sg['losses_b']}敗)" if sg else "—"
        return (
            f"| {label} | {s['utterances']} | {s['ref_chars']} | "
            f"{s['cer_a_pct']:.2f}% | {s['cer_b_pct']:.2f}% | {s['cer_diff_pt']:+.2f} pt | "
            f"{_fmt_pct(t['recall_a_pct'])} ({t['hit_a']}/{t['ref_total']}, +{t['extra_a']}) | "
            f"{_fmt_pct(t['recall_b_pct'])} ({t['hit_b']}/{t['ref_total']}, +{t['extra_b']}) | "
            f"{ci_str} | {p_str} |"
        )

    lines.append(_row_line("**全体**", overall))
    for tag, sub in by_tag.items():
        lines.append(_row_line(f"`{tag}`", sub))

    st_all = overall.get("stats") or {}
    if st_all.get("cer_diff_b_minus_a"):
        cd = st_all["cer_diff_b_minus_a"]
        lines.extend([
            "",
            "## 2. 統計検定の判定（全体）",
            f"- **CER 差（B − A）対応ありブートストラップ ({st_all['n_boot']}回)**: `[{cd['ci95_lo_pt']:+.2f}, {cd['ci95_hi_pt']:+.2f}] pt`（B優位割合 `{cd['b_better_prob']:.3f}`） → **{cd['verdict']}**",
        ])
        if st_all.get("term_recall_diff_b_minus_a"):
            td = st_all["term_recall_diff_b_minus_a"]
            lines.append(
                f"- **ドメイン用語再現率差（B − A）対応ありブートストラップ**: `[{td['ci95_lo_pt']:+.2f}, {td['ci95_hi_pt']:+.2f}] pt`（B優位割合 `{td['b_better_prob']:.3f}`） → **{td['verdict']}**"
            )
        sg = st_all["sign_test"]
        lines.append(
            f"- **符号検定**: B 勝ち `{sg['wins_b']}` / B 負け `{sg['losses_b']}` / 同点 `{sg['ties']}` → 両側 `p = {sg['p_value_two_sided']:.4f}`"
        )

    # 差分のある発話一覧（改善幅・悪化幅の大きい順）
    changed = [p for p in per_utt if p["dist_a"] != p["dist_b"]]
    changed.sort(key=lambda p: (p["dist_b"] - p["dist_a"]))

    lines.extend([
        "",
        f"## 3. 誤り文字数が変化した発話一覧（{len(changed)} / {len(per_utt)} 件）",
        "",
    ])
    if not changed:
        lines.append("誤り文字数に差があった発話はありませんでした。")
    else:
        lines.extend([
            f"| ID | Tag | 正解 (Ref) | A (`{name_a}`) | B (`{name_b}`) | 誤り文字 (A→B) |",
            "| --- | --- | --- | --- | --- | ---: |",
        ])
        for p in changed:
            tstr = ",".join(p["tags"]) if p["tags"] else ""
            lines.append(
                f"| `{p['id']}` | `{tstr}` | {_esc(p['ref'])} | {_esc(p['hyp_a'])} | "
                f"{_esc(p['hyp_b'])} | {p['dist_a']} → {p['dist_b']} ({p['dist_b'] - p['dist_a']:+d}) |"
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ============================================================
# Main
# ============================================================

def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    parser = argparse.ArgumentParser(
        description="Evaluate & statistically compare two ASR models on labeled data (tag-wise CER, longest-match terms, paired bootstrap, sign test)."
    )

    # Inputs
    parser.add_argument("--labels", type=Path, default=None, help="Labeled CSV/TSV/JSONL (e.g. data/eval_labels.csv).")
    parser.add_argument("--input", type=Path, default=None, help="Unified JSONL with ref, hyp_a, hyp_b, tag.")
    parser.add_argument("--summary-a", type=Path, default=None, help="Optional eval_real_ct2.py summary JSON for Model A.")
    parser.add_argument("--field-a", default="lora", choices=["base", "lora"], help="Field to read from --summary-a.")
    parser.add_argument("--summary-b", type=Path, default=None, help="Optional eval_real_ct2.py summary JSON for Model B.")
    parser.add_argument("--field-b", default="lora", choices=["base", "lora"], help="Field to read from --summary-b.")

    # Labels & columns
    parser.add_argument("--name-a", default="prev_ckpt200", help="Display name for Model A.")
    parser.add_argument("--name-b", default="curr_dec_lora_real25", help="Display name for Model B.")
    parser.add_argument("--col-id", default="audio_id")
    parser.add_argument("--col-ref", default="ref")
    parser.add_argument("--col-hyp-a", default="hyp_prev")
    parser.add_argument("--col-hyp-b", default="hyp_curr")
    parser.add_argument("--col-tag", default="tag")

    # Terms & Normalization
    parser.add_argument(
        "--terms-json",
        type=Path,
        default=Path("examples/terms/example_terms.json"),
        help="Read-only terms.json (or 1-term-per-line .txt) for longest-match domain term evaluation.",
    )
    parser.add_argument("--exclude-categories", nargs="*", default=["student_familyname"])
    parser.add_argument(
        "--replacements",
        type=Path,
        default=Path("configs/norm_replacements.json"),
        help="Orthographic replacement table JSON.",
    )
    parser.add_argument("--no-replacements", action="store_true", help="Disable replacement table.")

    # Stats & Outputs
    parser.add_argument("--n-boot", type=int, default=10000, help="Bootstrap iterations (default: 10000).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-md", type=Path, default=None, help="Optional path to save Markdown report.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save JSON report.")

    args = parser.parse_args()
    if args.input and (args.labels or args.summary_a or args.summary_b):
        parser.error("--input cannot be combined with --labels or --summary-a/--summary-b")
    if args.n_boot <= 0:
        parser.error("--n-boot must be positive")

    def _resolve_read(p: Path | None) -> Path | None:
        if p is None or p.exists():
            return p
        alt = project_root / p
        return alt if alt.exists() else p

    args.labels = _resolve_read(args.labels)
    args.input = _resolve_read(args.input)
    args.summary_a = _resolve_read(args.summary_a)
    args.summary_b = _resolve_read(args.summary_b)
    terms_path = _resolve_read(args.terms_json)
    repl_path = None if args.no_replacements else _resolve_read(args.replacements)

    replacements = load_replacements(repl_path)
    print(f"[norm] NFKC + lower + strip(PSZC) | replacements={len(replacements)} rules")

    if terms_path is None or not terms_path.exists():
        raise FileNotFoundError(f"Terms file not found: {args.terms_json}")
    norm_terms, term_pattern = load_domain_term_pattern(
        terms_path, replacements=replacements, exclude_categories=set(args.exclude_categories)
    )
    print(f"[terms] loaded {len(norm_terms)} normalized longest-match terms from {terms_path}")

    records = load_records(args)
    if not records:
        raise RuntimeError("No labeled records found (check that 'ref' column is non-empty).")

    per_utt: list[dict[str, Any]] = []
    for rec in records:
        n_ref = normalize_text(rec["ref"], replacements)
        if not n_ref:
            continue
        n_a = normalize_text(rec["hyp_a"], replacements)
        n_b = normalize_text(rec["hyp_b"], replacements)

        dist_a, sub_a, ins_a, del_a = edit_ops(n_ref, n_a)
        dist_b, sub_b, ins_b, del_b = edit_ops(n_ref, n_b)

        ta = count_longest_match_terms(n_ref, n_a, term_pattern)
        tb = count_longest_match_terms(n_ref, n_b, term_pattern)

        per_utt.append({
            "id": rec["id"],
            "tags": rec["tags"],
            "ref": rec["ref"],
            "hyp_a": rec["hyp_a"],
            "hyp_b": rec["hyp_b"],
            "norm_ref": n_ref,
            "norm_a": n_a,
            "norm_b": n_b,
            "ref_len": len(n_ref),
            "dist_a": dist_a,
            "sub_a": sub_a,
            "ins_a": ins_a,
            "del_a": del_a,
            "dist_b": dist_b,
            "sub_b": sub_b,
            "ins_b": ins_b,
            "del_b": del_b,
            "term_total": ta["hit"] + ta["miss"],
            "term_hit_a": ta["hit"],
            "term_miss_a": ta["miss"],
            "term_extra_a": ta["extra"],
            "term_hit_b": tb["hit"],
            "term_miss_b": tb["miss"],
            "term_extra_b": tb["extra"],
        })

    if not per_utt:
        raise RuntimeError("No reference characters remain after normalization.")
    overall = summarize_slice(per_utt, n_boot=args.n_boot, seed=args.seed, run_boot=True)

    # タグ別集計（カンマ区切り複数タグをそれぞれ展開して集計 + 未付与があれば untagged）
    all_tags = sorted({t for p in per_utt for t in p["tags"]})
    # 主要タグを見やすい順に先頭へ
    preferred_order = ["normal", "fast", "quiet"]
    ordered_tags = [t for t in preferred_order if t in all_tags] + [t for t in all_tags if t not in preferred_order]

    by_tag: dict[str, dict[str, Any]] = {}
    for tag in ordered_tags:
        sub = [p for p in per_utt if tag in p["tags"]]
        by_tag[tag] = summarize_slice(sub, n_boot=args.n_boot, seed=args.seed, run_boot=(len(sub) >= 2))

    untagged = [p for p in per_utt if not p["tags"]]
    if untagged and ordered_tags:
        by_tag["untagged"] = summarize_slice(untagged, n_boot=args.n_boot, seed=args.seed, run_boot=(len(untagged) >= 2))

    print_report(args.name_a, args.name_b, overall, by_tag)

    if args.output_md is not None:
        write_markdown(args.output_md, args.name_a, args.name_b, overall, by_tag, per_utt)
        print(f"Saved Markdown report: {args.output_md}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name_a": args.name_a,
            "name_b": args.name_b,
            "n_boot": args.n_boot,
            "seed": args.seed,
            "overall": overall,
            "by_tag": by_tag,
            "samples": per_utt,
        }
        args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON report    : {args.output_json}")


if __name__ == "__main__":
    main()
