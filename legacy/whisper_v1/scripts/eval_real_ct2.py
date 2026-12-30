#!/usr/bin/env python3
"""
ローカルGPU（VRAM 8GB）向け Base vs CTranslate2変換済みLoRA 比較評価スクリプト。

既存の data/eval_recordings/ と examples/terms/example_terms.json を
読み取り専用・相対パスで参照し、faster-whisper で逐次評価を行う。

特徴:
  1. 省メモリ逐次実行: Base モデル → 全件推論 → VRAM解放 → CT2 LoRA モデル → 全件推論 → 解放
     （デフォルト compute_type="int8_float16"）
  2. 柔軟な入力対応:
     - ディレクトリモード（デフォルト: data/eval_recordings）
       * 正解テキストは --labels-file (.csv / .tsv / .jsonl) または各音声と同名の .txt から自動読込
       * 正解テキストが無い場合も Base/LoRA 差分・反復暴走・用語検出数・RTF を算出し、
         手作業で正解を埋められるラベルテンプレート CSV を出力
     - マニフェストモード（--manifest で train/valid/test.jsonl を直接評価可能）
  3. 指標算出:
     - 全体 CER（Micro / Macro）および置換・挿入・削除数
     - 反復暴走（同一文字/N-gramの異常連続）の発生件数
     - terms.json に含まれるドメイン用語の再現率（ヒット率）
     - 推論時間と RTF（Real Time Factor）
  4. レポート出力:
     - Base と LoRA で出力が異なったサンプルの比較レポート（Markdown & CSV）および
       全件サマリー JSON を outputs/eval_reports/ へ保存

Usage (プロジェクトルート から実行):
    # 実録音63本をラベル無しで比較（差分レポート＋ラベルテンプレート生成）
    python scripts/eval_real_ct2.py --lora-model models/my_ct2_int8_float16

    # 正解ラベル CSV/JSONL を指定して CER・用語再現率まで算出
    python scripts/eval_real_ct2.py \
      --lora-model models/my_ct2_int8_float16 \
      --labels-file data/real_labels.csv

    # manifest JSONL (test.jsonl 等) を評価
    python scripts/eval_real_ct2.py \
      --lora-model models/my_ct2_int8_float16 \
      --manifest /content/dataset/manifests/test.jsonl --audio-root /content/dataset
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import time
from pathlib import Path
from typing import Any

import soundfile as sf

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


# ============================================================
# Text normalization, CER, Repetition, Domain Terms
# ============================================================

def normalize_for_compare(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[、。，．,.!?！？]", "", text)
    text = re.sub(r"[「」『』（）()［］\[\]【】]", "", text)
    return text


def edit_counts(ref: str, hyp: str) -> dict[str, int | float]:
    ref_n = normalize_for_compare(ref)
    hyp_n = normalize_for_compare(hyp)

    n = len(ref_n)
    m = len(hyp_n)

    if n == 0:
        return {
            "distance": m,
            "substitutions": 0,
            "insertions": m,
            "deletions": 0,
            "ref_len": 0,
            "cer": 0.0 if m == 0 else 1.0,
        }

    dp: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)
    ]

    for i in range(1, n + 1):
        c, s, ins, d = dp[i - 1][0]
        dp[i][0] = (c + 1, s, ins, d + 1)

    for j in range(1, m + 1):
        c, s, ins, d = dp[0][j - 1]
        dp[0][j] = (c + 1, s, ins + 1, d)

    for i in range(1, n + 1):
        r_ch = ref_n[i - 1]
        for j in range(1, m + 1):
            c_sub, s_sub, ins_sub, d_sub = dp[i - 1][j - 1]
            if r_ch == hyp_n[j - 1]:
                best = (c_sub, s_sub, ins_sub, d_sub)
            else:
                best = (c_sub + 1, s_sub + 1, ins_sub, d_sub)

            c_del, s_del, ins_del, d_del = dp[i - 1][j]
            cand_del = (c_del + 1, s_del, ins_del, d_del + 1)
            if cand_del[0] < best[0]:
                best = cand_del

            c_ins, s_ins, ins_ins, d_ins = dp[i][j - 1]
            cand_ins = (c_ins + 1, s_ins, ins_ins + 1, d_ins)
            if cand_ins[0] < best[0]:
                best = cand_ins

            dp[i][j] = best

    dist, subs, ins, dels = dp[n][m]
    return {
        "distance": dist,
        "substitutions": subs,
        "insertions": ins,
        "deletions": dels,
        "ref_len": n,
        "cer": dist / n,
    }


def detect_repetition(text: str) -> tuple[bool, str | None]:
    """
    反復暴走（1文字の9回以上連続、または 2〜12文字のN-gramの4回以上連続）を検出。
    戻り値: (is_repetition, matched_snippet)
    """
    compact = re.sub(r"\s+", "", str(text))
    if not compact:
        return False, None

    m = re.search(r"(.)\1{8,}", compact)
    if m:
        return True, m.group(0)[:20]

    max_n = min(12, len(compact) // 4)
    for n in range(2, max_n + 1):
        for i in range(0, len(compact) - n * 4 + 1):
            chunk = compact[i : i + n]
            if chunk * 4 in compact:
                return True, f"{chunk} x4+"

    return False, None


def load_domain_terms(
    terms_path: Path,
    exclude_categories: set[str] | None = None,
) -> tuple[list[str], re.Pattern[str] | None]:
    """
    terms.json からドメイン用語 surface 一覧を読み込み、
    最長一致の単一パス正規表現（部分一致の二重カウント防止）を返す。
    """
    exclude_categories = exclude_categories or set()
    data = json.loads(terms_path.read_text(encoding="utf-8"))
    surfaces: set[str] = set()
    for cat, items in data.items():
        if cat in exclude_categories:
            continue
        for item in items:
            surf = str(item.get("surface", "")).strip()
            if surf:
                surfaces.add(surf)

    ordered = sorted(surfaces, key=len, reverse=True)
    if not ordered:
        return [], None
    pattern = re.compile("|".join(re.escape(s) for s in ordered))
    return ordered, pattern


def extract_terms_in_text(text: str, pattern: re.Pattern[str] | None) -> list[str]:
    """最長一致でテキスト内に出現するドメイン用語を抽出（出現順・重複除去）。"""
    if not text or pattern is None:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for m in pattern.finditer(text):
        t = m.group(0)
        if t not in seen:
            seen.add(t)
            found.append(t)
    return found


# ============================================================
# Dataset / Labels Loading (Read-only)
# ============================================================

def get_audio_duration(path: Path) -> float:
    try:
        info = sf.info(str(path))
        return float(info.duration)
    except Exception:
        import librosa
        return float(librosa.get_duration(path=str(path)))


def _load_labels_map(labels_path: Path) -> dict[str, dict[str, Any] | None]:
    """
    CSV / TSV / JSONL から {key: {"ref": ..., "used_terms": ...}} マップを構築。
    key はファイル名(例: rec_0001.wav)、stem(拡張子なし)、id のいずれでも引けるように登録。
    """
    labels: dict[str, dict[str, Any] | None] = {}

    def _register(entry_keys: list[str], ref: str, used_terms: list[str] | None = None) -> None:
        ref = ref.strip()
        if not ref:
            return
        payload = {"ref": ref, "used_terms": used_terms or []}
        for k in {key.strip() for key in entry_keys}:
            if k:
                labels[k] = payload if k not in labels else None

    suffix = labels_path.suffix.lower()
    if suffix == ".jsonl":
        with labels_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                ref = str(row.get("ref") or row.get("text") or "")
                keys: list[str] = []
                for field in ("id", "filename", "audio", "file"):
                    val = row.get(field)
                    if val:
                        p = Path(str(val))
                        keys.extend([str(val), p.name, p.stem])
                _register(keys, ref, row.get("used_terms"))
    elif suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with labels_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                ref = str(
                    row.get("ref")
                    or row.get("text")
                    or row.get("transcript")
                    or row.get("label")
                    or ""
                )
                keys = []
                for field in ("filename", "file", "audio", "id"):
                    val = row.get(field)
                    if val:
                        p = Path(str(val))
                        keys.extend([str(val), p.name, p.stem])
                raw_terms = row.get("used_terms")
                terms_list: list[str] = []
                if raw_terms:
                    try:
                        parsed = json.loads(raw_terms)
                        if isinstance(parsed, list):
                            terms_list = [str(x) for x in parsed]
                    except Exception:
                        terms_list = [t.strip() for t in raw_terms.split("|") if t.strip()]
                _register(keys, ref, terms_list)
    else:
        raise ValueError(f"Unsupported labels file format: {labels_path} (use .csv/.tsv/.jsonl)")

    return labels


def load_eval_samples(
    recordings_dir: Path | None,
    manifest_path: Path | None,
    audio_root: Path | None,
    labels_file: Path | None,
    max_samples: int | None,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []

    if manifest_path is not None:
        with manifest_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if max_samples is not None and len(samples) >= max_samples > 0:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                raw_audio = Path(str(row["audio"]))
                if raw_audio.is_absolute():
                    audio_path = raw_audio
                elif audio_root is not None:
                    audio_path = audio_root / raw_audio
                else:
                    audio_path = manifest_path.parent / raw_audio
                if not audio_path.is_file():
                    raise FileNotFoundError(f"Missing audio in manifest: {audio_path} (check --audio-root)")
                samples.append({
                    "id": str(row.get("id") or audio_path.stem),
                    "filename": audio_path.name,
                    "audio_path": audio_path,
                    "duration": float(row["duration"]) if row.get("duration") else get_audio_duration(audio_path),
                    "ref": str(row.get("text") or row.get("ref") or "").strip() or None,
                    "used_terms": [str(t) for t in row.get("used_terms", [])],
                })
    else:
        if recordings_dir is None or not recordings_dir.exists():
            raise FileNotFoundError(f"Recordings directory not found: {recordings_dir}")

        # 自動探索: --labels-file 優先、無ければ recordings_dir 内の labels.{jsonl,csv,tsv} / manifest.jsonl
        labels_map: dict[str, dict[str, Any] | None] = {}
        if labels_file is not None:
            if not labels_file.exists():
                raise FileNotFoundError(f"Labels file not found: {labels_file}")
            labels_map = _load_labels_map(labels_file)
            print(f"[labels] loaded {len(labels_map)} key mappings from {labels_file}")
        else:
            for auto_name in ("labels.jsonl", "labels.csv", "labels.tsv", "manifest.jsonl"):
                cand = recordings_dir / auto_name
                if cand.exists():
                    labels_map = _load_labels_map(cand)
                    print(f"[labels] auto-loaded labels from {cand}")
                    break

        audio_files = sorted(
            p for p in recordings_dir.iterdir()
            if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        )
        for audio_path in audio_files:
            ref: str | None = None
            used_terms: list[str] = []

            # 1) labels_map lookup
            hit = None
            for key in (str(audio_path), audio_path.name, audio_path.stem):
                if key in labels_map:
                    hit = labels_map[key]
                    if hit is None:
                        raise ValueError(f"Ambiguous reference key {key!r} for {audio_path}")
                    break
            if hit:
                ref = hit["ref"]
                used_terms = list(hit.get("used_terms", []))
            else:
                # 2) sidecar .txt lookup (e.g. rec_0001.txt)
                sidecar = audio_path.with_suffix(".txt")
                if sidecar.exists():
                    txt = sidecar.read_text(encoding="utf-8").strip()
                    if txt:
                        ref = txt

            samples.append({
                "id": audio_path.stem,
                "filename": audio_path.name,
                "audio_path": audio_path,
                "duration": get_audio_duration(audio_path),
                "ref": ref,
                "used_terms": used_terms,
            })

    if max_samples is not None:
        samples = samples[:max_samples]

    if not samples:
        raise RuntimeError("No audio samples found to evaluate.")

    return samples


# ============================================================
# Sequential faster-whisper Inference (VRAM 8GB friendly)
# ============================================================

def release_gpu_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def resolve_device_and_compute(device: str, compute_type: str) -> tuple[str, str]:
    if device == "auto":
        try:
            import torch
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            resolved_device = "cpu"
    else:
        resolved_device = device

    resolved_compute = compute_type
    if resolved_device == "cpu" and compute_type in {"int8_float16", "float16", "bfloat16"}:
        print(f"[WARN] compute_type={compute_type} is CUDA-only; falling back to 'int8' on CPU.")
        resolved_compute = "int8"

    return resolved_device, resolved_compute


def run_single_model_pass(
    label: str,
    model_path_or_size: str,
    samples: list[dict[str, Any]],
    device: str,
    compute_type: str,
    language: str,
    beam_size: int,
    repetition_penalty: float,
    vad_filter: bool,
    initial_prompt: str | None,
    hotwords: str | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """
    1モデルのみをロード → 全サンプルを推論 → モデル破棄・VRAM解放までを完結させる。
    """
    from faster_whisper import WhisperModel

    print(f"\n=== [{label}] Loading model: {model_path_or_size} ({device}, {compute_type}) ===")
    t_load0 = time.perf_counter()
    model = WhisperModel(
        model_path_or_size,
        device=device,
        compute_type=compute_type,
    )
    load_sec = time.perf_counter() - t_load0
    print(f"[{label}] loaded in {load_sec:.2f}s. Running inference on {len(samples)} files...")

    preds: list[dict[str, Any]] = []
    try:
        for idx, sample in enumerate(samples, start=1):
            t0 = time.perf_counter()
            transcribe_kwargs: dict[str, Any] = {
                "language": language,
                "beam_size": beam_size,
                "repetition_penalty": repetition_penalty,
                "vad_filter": vad_filter,
                "condition_on_previous_text": False,
                "initial_prompt": initial_prompt,
            }
            if hotwords:
                transcribe_kwargs["hotwords"] = hotwords
            segments, info = model.transcribe(
                str(sample["audio_path"]),
                **transcribe_kwargs,
            )
            text = "".join(seg.text for seg in segments).strip()
            elapsed = time.perf_counter() - t0
            preds.append({
                "text": text,
                "elapsed_sec": elapsed,
                "detected_language": info.language,
            })
            if idx % 10 == 0 or idx == len(samples):
                print(f"  [{label}] {idx}/{len(samples)} done (last={elapsed:.2f}s)")
    finally:
        del model
        release_gpu_memory()
        print(f"[{label}] model unloaded and GPU memory released.")

    return preds, load_sec


# ============================================================
# Aggregation & Report Writers
# ============================================================

def evaluate_predictions(
    samples: list[dict[str, Any]],
    base_preds: list[dict[str, Any]],
    lora_preds: list[dict[str, Any]],
    term_pattern: re.Pattern[str] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    total_audio_sec = 0.0
    total_base_sec = 0.0
    total_lora_sec = 0.0

    # CER aggregates (labeled samples only)
    labeled_count = 0
    total_ref_chars = 0
    base_dist_sum = 0
    lora_dist_sum = 0
    base_sub_sum = base_ins_sum = base_del_sum = 0
    lora_sub_sum = lora_ins_sum = lora_del_sum = 0
    base_cer_list: list[float] = []
    lora_cer_list: list[float] = []
    cer_improved = cer_same = cer_worsened = 0

    # Repetition counts
    base_rep_count = 0
    lora_rep_count = 0

    # Term recall (on labeled samples) & term detections (all samples)
    ref_term_total = 0
    base_ref_term_hits = 0
    lora_ref_term_hits = 0
    term_improved = 0
    term_worsened = 0
    base_detected_term_total = 0
    lora_detected_term_total = 0

    diff_count = 0

    for sample, bp, lp in zip(samples, base_preds, lora_preds, strict=True):
        dur = float(sample["duration"])
        total_audio_sec += dur
        total_base_sec += bp["elapsed_sec"]
        total_lora_sec += lp["elapsed_sec"]

        base_text = bp["text"]
        lora_text = lp["text"]
        ref_text = sample["ref"]

        base_rep, base_rep_pat = detect_repetition(base_text)
        lora_rep, lora_rep_pat = detect_repetition(lora_text)
        base_rep_count += int(base_rep)
        lora_rep_count += int(lora_rep)

        base_terms_detected = extract_terms_in_text(base_text, term_pattern)
        lora_terms_detected = extract_terms_in_text(lora_text, term_pattern)
        base_detected_term_total += len(base_terms_detected)
        lora_detected_term_total += len(lora_terms_detected)

        base_edit = None
        lora_edit = None
        delta_cer = None
        ref_terms: list[str] = []
        base_term_hits: list[str] = []
        lora_term_hits: list[str] = []

        if ref_text:
            labeled_count += 1
            base_edit = edit_counts(ref_text, base_text)
            lora_edit = edit_counts(ref_text, lora_text)
            delta_cer = float(lora_edit["cer"]) - float(base_edit["cer"])

            total_ref_chars += int(base_edit["ref_len"])
            base_dist_sum += int(base_edit["distance"])
            lora_dist_sum += int(lora_edit["distance"])
            base_sub_sum += int(base_edit["substitutions"])
            base_ins_sum += int(base_edit["insertions"])
            base_del_sum += int(base_edit["deletions"])
            lora_sub_sum += int(lora_edit["substitutions"])
            lora_ins_sum += int(lora_edit["insertions"])
            lora_del_sum += int(lora_edit["deletions"])

            base_cer_list.append(float(base_edit["cer"]))
            lora_cer_list.append(float(lora_edit["cer"]))
            if lora_edit["cer"] < base_edit["cer"]:
                cer_improved += 1
            elif lora_edit["cer"] > base_edit["cer"]:
                cer_worsened += 1
            else:
                cer_same += 1

            # 正解文中のドメイン用語（manifest の used_terms があれば併用しつつ terms.json で抽出）
            extracted = extract_terms_in_text(ref_text, term_pattern)
            if sample.get("used_terms"):
                merged_terms = list(extracted)
                for ut in sample["used_terms"]:
                    if ut in ref_text and ut not in merged_terms:
                        merged_terms.append(ut)
                ref_terms = merged_terms
            else:
                ref_terms = extracted

            for term in ref_terms:
                ref_term_total += 1
                b_hit = term in base_text
                l_hit = term in lora_text
                if b_hit:
                    base_ref_term_hits += 1
                    base_term_hits.append(term)
                if l_hit:
                    lora_ref_term_hits += 1
                    lora_term_hits.append(term)
                if (not b_hit) and l_hit:
                    term_improved += 1
                elif b_hit and (not l_hit):
                    term_worsened += 1

        is_diff = normalize_for_compare(base_text) != normalize_for_compare(lora_text)
        if is_diff:
            diff_count += 1

        rows.append({
            "id": sample["id"],
            "filename": sample["filename"],
            "audio": str(sample["audio_path"]),
            "duration_sec": round(dur, 3),
            "ref": ref_text,
            "base": base_text,
            "lora": lora_text,
            "is_diff": is_diff,
            "base_cer": round(float(base_edit["cer"]), 4) if base_edit else None,
            "lora_cer": round(float(lora_edit["cer"]), 4) if lora_edit else None,
            "delta_cer": round(delta_cer, 4) if delta_cer is not None else None,
            "base_edit": base_edit,
            "lora_edit": lora_edit,
            "base_repetition": base_rep,
            "base_repetition_pattern": base_rep_pat,
            "lora_repetition": lora_rep,
            "lora_repetition_pattern": lora_rep_pat,
            "ref_terms": ref_terms,
            "base_term_hits": base_term_hits,
            "lora_term_hits": lora_term_hits,
            "base_terms_detected": base_terms_detected,
            "lora_terms_detected": lora_terms_detected,
            "base_sec": round(bp["elapsed_sec"], 3),
            "lora_sec": round(lp["elapsed_sec"], 3),
        })

    base_micro_cer = (base_dist_sum / total_ref_chars) if total_ref_chars > 0 else None
    lora_micro_cer = (lora_dist_sum / total_ref_chars) if total_ref_chars > 0 else None
    base_macro_cer = (sum(base_cer_list) / len(base_cer_list)) if base_cer_list else None
    lora_macro_cer = (sum(lora_cer_list) / len(lora_cer_list)) if lora_cer_list else None

    summary = {
        "total_samples": len(samples),
        "labeled_samples": labeled_count,
        "diff_samples": diff_count,
        "total_audio_sec": round(total_audio_sec, 3),
        "cer": {
            "base_micro_cer": round(base_micro_cer, 4) if base_micro_cer is not None else None,
            "lora_micro_cer": round(lora_micro_cer, 4) if lora_micro_cer is not None else None,
            "delta_micro_cer": (
                round(lora_micro_cer - base_micro_cer, 4)
                if (base_micro_cer is not None and lora_micro_cer is not None)
                else None
            ),
            "base_macro_cer": round(base_macro_cer, 4) if base_macro_cer is not None else None,
            "lora_macro_cer": round(lora_macro_cer, 4) if lora_macro_cer is not None else None,
            "ref_chars": total_ref_chars,
            "base_edits": {"sub": base_sub_sum, "ins": base_ins_sum, "del": base_del_sum},
            "lora_edits": {"sub": lora_sub_sum, "ins": lora_ins_sum, "del": lora_del_sum},
            "rows_improved": cer_improved,
            "rows_same": cer_same,
            "rows_worsened": cer_worsened,
        },
        "repetition": {
            "base_count": base_rep_count,
            "lora_count": lora_rep_count,
        },
        "domain_terms": {
            "ref_term_total": ref_term_total,
            "base_hits": base_ref_term_hits,
            "lora_hits": lora_ref_term_hits,
            "base_recall": round(base_ref_term_hits / ref_term_total, 4) if ref_term_total > 0 else None,
            "lora_recall": round(lora_ref_term_hits / ref_term_total, 4) if ref_term_total > 0 else None,
            "improved": term_improved,
            "worsened": term_worsened,
            "base_detected_total": base_detected_term_total,
            "lora_detected_total": lora_detected_term_total,
        },
        "speed": {
            "base_infer_sec": round(total_base_sec, 3),
            "lora_infer_sec": round(total_lora_sec, 3),
            "base_rtf": round(total_base_sec / total_audio_sec, 4) if total_audio_sec > 0 else None,
            "lora_rtf": round(total_lora_sec / total_audio_sec, 4) if total_audio_sec > 0 else None,
        },
    }
    return rows, summary


def _md_escape(text: str | None) -> str:
    if text is None:
        return "(未設定)"
    return str(text).replace("|", "\\|").replace("\n", " ")


def write_markdown_report(
    path: Path,
    config: dict[str, Any],
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    diff_rows = [r for r in rows if r["is_diff"]]
    cer_info = summary["cer"]
    rep_info = summary["repetition"]
    term_info = summary["domain_terms"]
    spd_info = summary["speed"]

    def _fmt(val: float | None, pct: bool = False) -> str:
        if val is None:
            return "N/A"
        return f"{val * 100:.2f}%" if pct else f"{val:.4f}"

    delta_micro_str = (
        f"{cer_info['delta_micro_cer']:+.4f}"
        if cer_info["delta_micro_cer"] is not None
        else "正解ラベル未設定"
    )

    lines = [
        f"# Base vs CT2 LoRA 比較評価レポート (`{config['run_name']}`)",
        "",
        "## 設定",
        f"- **Base モデル**: `{config['base_model']}`",
        f"- **LoRA CT2 モデル**: `{config['lora_model']}`",
        f"- **Device / Compute Type**: `{config['device']}` / `{config['compute_type']}`",
        f"- **対象サンプル数**: {summary['total_samples']} 件（うち正解ラベルあり: {summary['labeled_samples']} 件 / 総音声長: {summary['total_audio_sec']:.1f} 秒）",
        f"- **出力が異なったサンプル数**: {summary['diff_samples']} / {summary['total_samples']} 件",
        "",
        "## サマリー指標",
        "",
        "| 指標 | Base | LoRA (CT2) | 差分 / 備考 |",
        "| --- | ---: | ---: | --- |",
        f"| 全体 CER (Micro) | {_fmt(cer_info['base_micro_cer'])} | {_fmt(cer_info['lora_micro_cer'])} | {delta_micro_str} |",
        f"| 平均 CER (Macro) | {_fmt(cer_info['base_macro_cer'])} | {_fmt(cer_info['lora_macro_cer'])} | 改善 {cer_info['rows_improved']} / 同等 {cer_info['rows_same']} / 悪化 {cer_info['rows_worsened']} |",
        f"| 反復暴走件数 | {rep_info['base_count']} | {rep_info['lora_count']} | {rep_info['lora_count'] - rep_info['base_count']:+d} 件 |",
        f"| ドメイン用語再現率 (`terms.json`) | {_fmt(term_info['base_recall'], pct=True)} ({term_info['base_hits']}/{term_info['ref_term_total']}) | {_fmt(term_info['lora_recall'], pct=True)} ({term_info['lora_hits']}/{term_info['ref_term_total']}) | 改善 +{term_info['improved']} / 悪化 -{term_info['worsened']} |",
        f"| ドメイン用語検出総数（全件） | {term_info['base_detected_total']} | {term_info['lora_detected_total']} | {term_info['lora_detected_total'] - term_info['base_detected_total']:+d} 語 |",
        f"| 推論時間（合計） | {spd_info['base_infer_sec']:.2f}s | {spd_info['lora_infer_sec']:.2f}s | モデルロード: Base {config['base_load_sec']:.2f}s / LoRA {config['lora_load_sec']:.2f}s |",
        f"| RTF (Real Time Factor) | {_fmt(spd_info['base_rtf'])} | {_fmt(spd_info['lora_rtf'])} | 低いほど高速（<1.0 で実時間超） |",
        "",
        f"## Base と LoRA で出力が異なったサンプル一覧（{len(diff_rows)} 件）",
        "",
    ]

    if not diff_rows:
        lines.append("出力が異なるサンプルはありませんでした。")
    else:
        lines.extend([
            "| ID | 正解文 (Ref) | Base 出力 | LoRA 出力 | CER (Base→LoRA) | 備考 |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for r in diff_rows:
            cer_cell = (
                f"{r['base_cer']:.3f} → {r['lora_cer']:.3f} ({r['delta_cer']:+.3f})"
                if r["base_cer"] is not None
                else "N/A"
            )
            notes: list[str] = []
            if r["base_repetition"]:
                notes.append(f"Base反復({r['base_repetition_pattern']})")
            if r["lora_repetition"]:
                notes.append(f"LoRA反復({r['lora_repetition_pattern']})")
            if r["ref_terms"]:
                gained = sorted(set(r["lora_term_hits"]) - set(r["base_term_hits"]))
                lost = sorted(set(r["base_term_hits"]) - set(r["lora_term_hits"]))
                if gained:
                    notes.append("用語+" + ",".join(gained))
                if lost:
                    notes.append("用語-" + ",".join(lost))
            else:
                gained = sorted(set(r["lora_terms_detected"]) - set(r["base_terms_detected"]))
                lost = sorted(set(r["base_terms_detected"]) - set(r["lora_terms_detected"]))
                if gained:
                    notes.append("検出+" + ",".join(gained))
                if lost:
                    notes.append("検出-" + ",".join(lost))

            lines.append(
                f"| `{r['id']}` | {_md_escape(r['ref'])} | {_md_escape(r['base'])} | "
                f"{_md_escape(r['lora'])} | {cer_cell} | {_md_escape('; '.join(notes))} |"
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_diff_csv(path: Path, rows: list[dict[str, Any]], only_diff: bool = True) -> None:
    target = [r for r in rows if r["is_diff"]] if only_diff else rows
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "filename",
        "duration_sec",
        "ref",
        "base",
        "lora",
        "base_cer",
        "lora_cer",
        "delta_cer",
        "ref_terms",
        "base_term_hits",
        "lora_term_hits",
        "base_terms_detected",
        "lora_terms_detected",
        "base_repetition",
        "lora_repetition",
        "base_sec",
        "lora_sec",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in target:
            writer.writerow({
                "id": r["id"],
                "filename": r["filename"],
                "duration_sec": r["duration_sec"],
                "ref": r["ref"] or "",
                "base": r["base"],
                "lora": r["lora"],
                "base_cer": "" if r["base_cer"] is None else r["base_cer"],
                "lora_cer": "" if r["lora_cer"] is None else r["lora_cer"],
                "delta_cer": "" if r["delta_cer"] is None else r["delta_cer"],
                "ref_terms": "|".join(r["ref_terms"]),
                "base_term_hits": "|".join(r["base_term_hits"]),
                "lora_term_hits": "|".join(r["lora_term_hits"]),
                "base_terms_detected": "|".join(r["base_terms_detected"]),
                "lora_terms_detected": "|".join(r["lora_terms_detected"]),
                "base_repetition": r["base_repetition"],
                "lora_repetition": r["lora_repetition"],
                "base_sec": r["base_sec"],
                "lora_sec": r["lora_sec"],
            })


def write_label_template_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """正解ラベル未付与の録音に対し、ref 列を埋めて --labels-file に渡せるテンプレートを出力。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "ref", "base_preview", "lora_preview"])
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "filename": r["filename"],
                "ref": r["ref"] or "",
                "base_preview": r["base"],
                "lora_preview": r["lora"],
            })


def print_console_summary(config: dict[str, Any], summary: dict[str, Any]) -> None:
    cer = summary["cer"]
    rep = summary["repetition"]
    terms = summary["domain_terms"]
    spd = summary["speed"]

    print("\n" + "=" * 64)
    print(f"EVALUATION SUMMARY ({config['run_name']})")
    print("=" * 64)
    print(f"samples          : {summary['total_samples']} (labeled={summary['labeled_samples']}, diff={summary['diff_samples']})")
    print(f"total audio      : {summary['total_audio_sec']:.2f}s")

    if cer["base_micro_cer"] is not None:
        print(f"Base Micro CER   : {cer['base_micro_cer']:.4f} (Macro: {cer['base_macro_cer']:.4f})")
        print(f"LoRA Micro CER   : {cer['lora_micro_cer']:.4f} (Macro: {cer['lora_macro_cer']:.4f})")
        print(f"Delta Micro CER  : {cer['delta_micro_cer']:+.4f} (improved={cer['rows_improved']}, same={cer['rows_same']}, worsened={cer['rows_worsened']})")
    else:
        print("CER              : N/A (no reference labels provided)")

    print(f"Repetition       : Base={rep['base_count']} / LoRA={rep['lora_count']}")

    if terms["ref_term_total"] > 0:
        print(
            f"Domain Term Hit  : Base={terms['base_hits']}/{terms['ref_term_total']} ({terms['base_recall']:.2%}) "
            f"-> LoRA={terms['lora_hits']}/{terms['ref_term_total']} ({terms['lora_recall']:.2%}) "
            f"[+{terms['improved']} / -{terms['worsened']}]"
        )
    else:
        print(
            f"Domain Terms Det : Base={terms['base_detected_total']} / LoRA={terms['lora_detected_total']} "
            "(no reference labels for recall)"
        )

    def fmt_rtf(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.4f}"

    print(
        f"Inference & RTF  : Base={spd['base_infer_sec']:.2f}s (RTF={fmt_rtf(spd['base_rtf'])}) | "
        f"LoRA={spd['lora_infer_sec']:.2f}s (RTF={fmt_rtf(spd['lora_rtf'])})"
    )
    print("=" * 64)


# ============================================================
# Main
# ============================================================

def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    parser = argparse.ArgumentParser(
        description="Sequential faster-whisper Base vs CT2 LoRA evaluation for 8GB local GPU."
    )
    parser.add_argument(
        "--base-model",
        default="large-v3",
        help="Base model name or local CT2 path for faster-whisper (default: large-v3).",
    )
    parser.add_argument(
        "--lora-model",
        required=True,
        help="Path to CTranslate2-converted LoRA model directory.",
    )
    parser.add_argument(
        "--recordings-dir",
        type=Path,
        default=Path("data/eval_recordings"),
        help="Read-only directory of real recordings (default: data/eval_recordings).",
    )
    parser.add_argument(
        "--labels-file",
        type=Path,
        default=None,
        help="Optional CSV/TSV/JSONL with ground-truth transcripts for recordings-dir.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional ASR manifest JSONL (overrides --recordings-dir).",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=None,
        help="Optional root directory to resolve relative audio paths in --manifest.",
    )
    parser.add_argument(
        "--terms-json",
        type=Path,
        default=Path("examples/terms/example_terms.json"),
        help="Read-only terms.json path for domain term recall (default: examples/terms/example_terms.json).",
    )
    parser.add_argument(
        "--exclude-categories",
        nargs="*",
        default=["student_familyname"],
        help="Term categories in terms.json to exclude from domain-term matching.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/eval_reports"),
        help="Output directory for evaluation reports (default: outputs/eval_reports).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Prefix for report filenames (default: timestamp).",
    )

    # faster-whisper runtime options (VRAM 8GB friendly)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument(
        "--compute-type",
        default="int8_float16",
        help="faster-whisper compute_type (default: int8_float16).",
    )
    parser.add_argument("--language", default="ja")
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--vad-filter", action="store_true", help="Enable faster-whisper Silero VAD filter.")
    parser.add_argument("--initial-prompt", default=None)
    parser.add_argument("--hotwords", default=None, help="Space-separated hotwords passed to faster-whisper.")
    parser.add_argument("--max-samples", type=int, default=None)

    args = parser.parse_args()
    if args.manifest is not None and args.labels_file is not None:
        parser.error("--labels-file cannot be combined with --manifest. "
                     "Put the reference in the manifest 'text', or use eval_labeled_compare.py --labels.")

    # 相対パスフォールバック（プロジェクトルート外から呼ばれた場合でも解決できるように）
    def _resolve_read_path(p: Path | None) -> Path | None:
        if p is None or p.exists():
            return p
        alt = project_root / p
        return alt if alt.exists() else p

    recordings_dir = _resolve_read_path(args.recordings_dir)
    terms_json = _resolve_read_path(args.terms_json)
    manifest_path = _resolve_read_path(args.manifest)
    labels_file = _resolve_read_path(args.labels_file)

    lora_model_path = Path(args.lora_model)
    if not lora_model_path.exists():
        raise FileNotFoundError(f"CT2 LoRA model directory not found: {lora_model_path}")

    if terms_json is None or not terms_json.exists():
        raise FileNotFoundError(f"terms.json not found: {args.terms_json}")

    domain_terms, term_pattern = load_domain_terms(
        terms_json, exclude_categories=set(args.exclude_categories)
    )
    print(f"[terms] loaded {len(domain_terms)} domain terms from {terms_json}")

    samples = load_eval_samples(
        recordings_dir=recordings_dir,
        manifest_path=manifest_path,
        audio_root=args.audio_root,
        labels_file=labels_file,
        max_samples=args.max_samples,
    )
    n_labeled = sum(1 for s in samples if s["ref"])
    print(f"[data] loaded {len(samples)} audio files (with reference labels: {n_labeled})")

    device, compute_type = resolve_device_and_compute(args.device, args.compute_type)

    # 1モデルずつ逐次実行（VRAM 8GB で OOM を防ぐ）
    base_preds, base_load_sec = run_single_model_pass(
        label="BASE",
        model_path_or_size=args.base_model,
        samples=samples,
        device=device,
        compute_type=compute_type,
        language=args.language,
        beam_size=args.beam_size,
        repetition_penalty=args.repetition_penalty,
        vad_filter=args.vad_filter,
        initial_prompt=args.initial_prompt,
        hotwords=args.hotwords,
    )

    lora_preds, lora_load_sec = run_single_model_pass(
        label="LORA_CT2",
        model_path_or_size=str(lora_model_path),
        samples=samples,
        device=device,
        compute_type=compute_type,
        language=args.language,
        beam_size=args.beam_size,
        repetition_penalty=args.repetition_penalty,
        vad_filter=args.vad_filter,
        initial_prompt=args.initial_prompt,
        hotwords=args.hotwords,
    )

    rows, summary = evaluate_predictions(samples, base_preds, lora_preds, term_pattern)

    run_name = args.run_name or time.strftime("eval_%Y%m%d_%H%M%S")
    config = {
        "run_name": run_name,
        "base_model": args.base_model,
        "lora_model": str(lora_model_path),
        "recordings_dir": str(recordings_dir) if manifest_path is None else None,
        "manifest": str(manifest_path) if manifest_path is not None else None,
        "labels_file": str(labels_file) if labels_file is not None else None,
        "terms_json": str(terms_json),
        "device": device,
        "compute_type": compute_type,
        "language": args.language,
        "beam_size": args.beam_size,
        "repetition_penalty": args.repetition_penalty,
        "vad_filter": args.vad_filter,
        "hotwords": args.hotwords,
        "initial_prompt": args.initial_prompt,
        "exclude_categories": args.exclude_categories,
        "max_samples": args.max_samples,
        "base_load_sec": round(base_load_sec, 3),
        "lora_load_sec": round(lora_load_sec, 3),
    }

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_json_path = out_dir / f"{run_name}_summary.json"
    diff_md_path = out_dir / f"{run_name}_diff.md"
    diff_csv_path = out_dir / f"{run_name}_diff.csv"

    summary_json_path.write_text(
        json.dumps({"config": config, "summary": summary, "samples": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_markdown_report(diff_md_path, config, summary, rows)
    write_diff_csv(diff_csv_path, rows, only_diff=True)

    print_console_summary(config, summary)
    print("Saved reports:")
    print(f"  summary JSON : {summary_json_path}")
    print(f"  diff Markdown: {diff_md_path}")
    print(f"  diff CSV     : {diff_csv_path}")

    if summary["labeled_samples"] < summary["total_samples"]:
        tpl_csv_path = out_dir / f"{run_name}_labels_template.csv"
        if tpl_csv_path.exists():
            # 記入済みの正解を空欄で上書きしない。
            print(f"  label template: kept existing {tpl_csv_path}  (use another --run-name for a new one)")
        else:
            write_label_template_csv(tpl_csv_path, rows)
            usage = "eval_labeled_compare.py --labels" if manifest_path else "--labels-file"
            print(f"  label template: {tpl_csv_path}  (fill 'ref' column and use with {usage})")


if __name__ == "__main__":
    main()
