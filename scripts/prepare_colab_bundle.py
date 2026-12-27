#!/usr/bin/env python3
"""
ローカル前処理・Colab転送用バンドル作成スクリプト。

既存の data/tts_dataset/ を読み取り専用・相対パスで参照し、以下を行う:
  1. metadata.jsonl の text から used_emojis（および結合文字）を除去して ASR ラベル化
  2. 絵文字除去後テキストの完全一致重複を除去
  3. 同一テキスト（句読点・空白差を含む正規化キー単位）が train/valid/test を
     またがないよう Group Split (8:1:1) で分割し、リークゼロを検証
  4. 音声を 16kHz モノラル（FLAC または WAV）へ並列変換
  5. 相対パス記載の manifest ({train,valid,test}.jsonl) と音声群を .tar アーカイブ化

Usage (プロジェクトルート から実行):
    python scripts/prepare_colab_bundle.py
    python scripts/prepare_colab_bundle.py --audio-format flac --output work/colab_bundle.tar
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tarfile
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

# ============================================================
# Text cleaning / normalization
# ============================================================

ZWJ_AND_VARIATION_PATTERN = re.compile(r"[\U0000200D\U0000FE0F]+", flags=re.UNICODE)

EMOJI_FALLBACK_PATTERN = re.compile(
    "["
    "\U0001F1E6-\U0001F1FF"
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U00002600-\U000026FF"
    "\U00002B00-\U00002BFF"
    "]+",
    flags=re.UNICODE,
)

GROUP_KEY_STRIP_RE = re.compile(r"[\s、。，．,.!?！？「」『』（）()［］\[\]【】…・ー～~]")


def remove_used_emojis(text: str, used_emojis: list[str] | None) -> str:
    if not text:
        return text
    emojis = sorted((str(e) for e in (used_emojis or []) if e), key=len, reverse=True)
    for emoji in emojis:
        text = text.replace(emoji, "")
    return ZWJ_AND_VARIATION_PATTERN.sub("", text)


def normalize_asr_text(
    text: str,
    used_emojis: list[str] | None = None,
    remove_punct: bool = False,
    remove_all_emoji_fallback: bool = False,
) -> str:
    text = remove_used_emojis(text, used_emojis)
    if remove_all_emoji_fallback:
        text = EMOJI_FALLBACK_PATTERN.sub("", text)
        text = ZWJ_AND_VARIATION_PATTERN.sub("", text)
    if remove_punct:
        text = re.sub(r"[、。，．,.!?！？]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def make_group_key(text: str) -> str:
    """Group Split 用キー。句読点・空白・括弧類の違いだけの近似文も同一グループにまとめる。"""
    key = GROUP_KEY_STRIP_RE.sub("", text)
    return key if key else text


# ============================================================
# Metadata loading, deduplication, and group split
# ============================================================

def load_metadata(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"JSON decode error at {path}:{line_no}: {e}") from e
    return rows


def build_and_dedup_records(
    metadata_rows: list[dict[str, Any]],
    dataset_root: Path,
    audio_format: str,
    remove_punct: bool = False,
    remove_all_emoji_fallback: bool = False,
    skip_missing_audio: bool = True,
    dedup_exact_text: bool = True,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    output_paths: set[Path] = set()
    source_groups: dict[Path, str] = {}
    skipped_missing = 0
    skipped_empty = 0

    for item in metadata_rows:
        item_id = str(item["id"]).strip() if item.get("id") is not None else ""
        audio_file = item.get("audio_file")
        raw_text = item.get("text")
        used_emojis = item.get("used_emojis", [])

        if not item_id or not audio_file or raw_text is None:
            skipped_empty += 1
            continue

        src_audio = dataset_root / str(audio_file)
        if not src_audio.exists():
            if skip_missing_audio:
                skipped_missing += 1
                continue
            raise FileNotFoundError(f"Missing audio file for id={item_id}: {src_audio}")

        asr_text = normalize_asr_text(
            str(raw_text),
            used_emojis=used_emojis,
            remove_punct=remove_punct,
            remove_all_emoji_fallback=remove_all_emoji_fallback,
        )
        if not asr_text:
            skipped_empty += 1
            continue

        # 変換先は全 split 共通で、並列変換も長さの照合も ID が一意である前提。
        if item_id in {".", ".."} or re.search(r"[/\\:\x00]", item_id):
            raise ValueError(f"Invalid audio id: {item_id!r}")
        output_path = Path(f"audio/{item_id}.{audio_format}")
        if output_path in output_paths:
            raise ValueError(f"Duplicate audio id: {item_id!r}")
        output_paths.add(output_path)
        group_key = make_group_key(asr_text)
        if source_groups.setdefault(src_audio.resolve(), group_key) != group_key:
            raise ValueError(f"Same audio with conflicting labels: {src_audio}")

        candidates.append({
            "id": item_id,
            "src_audio": src_audio,
            "audio": output_path.as_posix(),
            "text": asr_text,
            "group_key": group_key,
            "raw_text": raw_text,
            "text_for_tts": item.get("text_for_tts"),
            "emotion": item.get("emotion"),
            "tts_model": item.get("model"),
            "used_terms": item.get("used_terms", []),
            "used_emojis": used_emojis,
            "source": "synthetic_irodori",
        })

    # 完全一致重複除去（再現性のあるシードで候補から1件を採用）
    duplicates_removed = 0
    if dedup_exact_text:
        rng = random.Random(seed)
        by_text: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in candidates:
            by_text[rec["text"]].append(rec)

        deduped: list[dict[str, Any]] = []
        for text_key in sorted(by_text.keys()):
            group = by_text[text_key]
            if len(group) == 1:
                deduped.append(group[0])
            else:
                duplicates_removed += len(group) - 1
                # モデル多様性を偏らせないようシード付きで1件選択
                chosen = group[rng.randrange(len(group))]
                deduped.append(chosen)
        deduped.sort(key=lambda r: r["id"])
        records = deduped
    else:
        records = candidates

    stats = {
        "raw_metadata_rows": len(metadata_rows),
        "valid_candidates": len(candidates),
        "skipped_missing_audio": skipped_missing,
        "skipped_empty_or_invalid": skipped_empty,
        "exact_duplicates_removed": duplicates_removed,
        "after_dedup": len(records),
    }
    return records, stats


def group_split(
    records: list[dict[str, Any]],
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """
    group_key（句読点・空白を除いた正規化テキスト）単位でグループ分割し、
    同一テキストおよび句読点差のみの近似文が split をまたがないことを保証する。
    """
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be in (0, 1)")
    if not (0.0 <= valid_ratio < 1.0):
        raise ValueError("valid_ratio must be in [0, 1)")
    if train_ratio + valid_ratio >= 1.0:
        raise ValueError("train_ratio + valid_ratio must be < 1.0")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[rec["group_key"]].append(rec)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    total_n = len(records)
    target_train = int(round(total_n * train_ratio))
    target_valid = int(round(total_n * valid_ratio))

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}

    for gk in group_keys:
        bucket = groups[gk]
        if len(splits["train"]) < target_train:
            splits["train"].extend(bucket)
        elif len(splits["valid"]) < target_valid:
            splits["valid"].extend(bucket)
        else:
            splits["test"].extend(bucket)

    # 各 split 内をシャッフルして順序バイアスを除去
    for split_name in ("train", "valid", "test"):
        rng.shuffle(splits[split_name])

    # リークゼロ検証
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        texts_a = {r["text"] for r in splits[a]}
        texts_b = {r["text"] for r in splits[b]}
        overlap_text = texts_a & texts_b
        if overlap_text:
            raise AssertionError(f"Text leak detected between {a} and {b}: {len(overlap_text)}")

        keys_a = {r["group_key"] for r in splits[a]}
        keys_b = {r["group_key"] for r in splits[b]}
        overlap_key = keys_a & keys_b
        if overlap_key:
            raise AssertionError(f"Group-key leak detected between {a} and {b}: {len(overlap_key)}")

    return splits


# ============================================================
# Audio conversion (48kHz/any -> 16kHz mono FLAC/WAV)
# ============================================================

def resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return audio.astype(np.float32, copy=False)

    if sr == 48000:
        from scipy.signal import resample_poly
        return resample_poly(audio, up=1, down=3).astype(np.float32)

    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, 16000)
        return resample_poly(audio, up=16000 // g, down=sr // g).astype(np.float32)
    except Exception:
        import librosa
        return librosa.resample(audio, orig_sr=sr, target_sr=16000).astype(np.float32)


def convert_single_audio(
    src_path: Path,
    dst_path: Path,
    audio_format: str,
) -> tuple[float, int]:
    """音声を 16kHz モノラル PCM_16 として書き出し、(duration_sec, file_bytes) を返す。"""
    import soundfile as sf

    audio, sr = sf.read(str(src_path), always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    audio_16k = resample_to_16k(audio, sr)
    audio_16k = np.clip(audio_16k, -1.0, 1.0)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "FLAC" if audio_format == "flac" else "WAV"
    sf.write(str(dst_path), audio_16k, 16000, format=fmt, subtype="PCM_16")

    duration_sec = len(audio_16k) / 16000.0
    file_bytes = dst_path.stat().st_size
    return duration_sec, file_bytes


def strip_internal_fields(rec: dict[str, Any]) -> dict[str, Any]:
    """manifest に書き出すクリーンな辞書を返す（ローカル絶対パスは含めない）。"""
    return {
        "id": rec["id"],
        "audio": rec["audio"],
        "text": rec["text"],
        "duration": rec.get("duration"),
        "emotion": rec.get("emotion"),
        "tts_model": rec.get("tts_model"),
        "used_terms": rec.get("used_terms", []),
        "source": rec.get("source", "synthetic_irodori"),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================
# Main
# ============================================================

def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    default_dataset_root = Path("data/tts_dataset")

    parser = argparse.ArgumentParser(
        description="Prepare deduplicated, group-split 16kHz audio + relative-path manifests as a Colab .tar bundle."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=default_dataset_root,
        help="Read-only TTS dataset directory containing metadata.jsonl and wavs/ (default: data/tts_dataset).",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Path to metadata.jsonl (default: <dataset-root>/metadata.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("work/colab_bundle.tar"),
        help="Output .tar archive path (use .tar.gz with --gzip if desired).",
    )
    parser.add_argument(
        "--audio-format",
        choices=["flac", "wav"],
        default="flac",
        help="Output 16kHz mono audio format inside bundle (default: flac).",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disable exact-match text deduplication (Group Split still prevents cross-split leaks).",
    )
    parser.add_argument(
        "--remove-punct",
        action="store_true",
        help="Remove punctuation from ASR labels.",
    )
    parser.add_argument(
        "--remove-all-emoji-fallback",
        action="store_true",
        help="Also strip residual emoji symbols with broad Unicode regex.",
    )
    parser.add_argument(
        "--error-on-missing-audio",
        action="store_true",
        help="Fail instead of skipping entries with missing audio files.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker threads for 16kHz conversion.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on metadata rows for quick smoke testing.",
    )
    parser.add_argument(
        "--gzip",
        action="store_true",
        help="Compress tar archive with gzip (.tar.gz). Usually unnecessary for FLAC.",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root
    if not dataset_root.exists():
        # スクリプト外のディレクトリから呼ばれた場合の相対フォールバック
        alt = project_root / args.dataset_root
        if alt.exists():
            dataset_root = alt
        else:
            raise FileNotFoundError(
                f"Dataset root not found: {args.dataset_root} (also checked {alt})"
            )

    metadata_path = args.metadata or (dataset_root / "metadata.jsonl")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    print("=== [1/4] Loading metadata (read-only) ===")
    print(f"dataset_root : {dataset_root}")
    print(f"metadata     : {metadata_path}")
    metadata_rows = load_metadata(metadata_path)
    if args.limit is not None:
        metadata_rows = metadata_rows[: args.limit]
        print(f"limit        : {len(metadata_rows)} rows (smoke test mode)")

    print("\n=== [2/4] Cleaning labels & deduplicating ===")
    records, dedup_stats = build_and_dedup_records(
        metadata_rows=metadata_rows,
        dataset_root=dataset_root,
        audio_format=args.audio_format,
        remove_punct=args.remove_punct,
        remove_all_emoji_fallback=args.remove_all_emoji_fallback,
        skip_missing_audio=not args.error_on_missing_audio,
        dedup_exact_text=not args.no_dedup,
        seed=args.seed,
    )
    if not records:
        raise RuntimeError("No valid records remained after filtering.")

    for k, v in dedup_stats.items():
        print(f"  {k:28s}: {v}")

    splits = group_split(
        records,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        seed=args.seed,
    )
    print("\n=== [3/4] Converting audio to 16kHz mono ===")
    for s_name in ("train", "valid", "test"):
        print(f"  split[{s_name:5s}] : {len(splits[s_name])} samples")

    all_records = splits["train"] + splits["valid"] + splits["test"]
    out_tar = args.output
    out_tar.parent.mkdir(parents=True, exist_ok=True)

    total_duration_sec = 0.0
    total_audio_bytes = 0

    with tempfile.TemporaryDirectory(prefix="ba_asr_bundle_") as tmp_str:
        staging_dir = Path(tmp_str)

        def _task(rec: dict[str, Any]) -> tuple[str, float, int]:
            dst = staging_dir / rec["audio"]
            dur, nbytes = convert_single_audio(rec["src_audio"], dst, args.audio_format)
            return rec["id"], dur, nbytes

        durations_by_id: dict[str, float] = {}
        done = 0
        total = len(all_records)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(_task, rec) for rec in all_records]
            for fut in as_completed(futures):
                rec_id, dur, nbytes = fut.result()
                durations_by_id[rec_id] = round(dur, 4)
                total_duration_sec += dur
                total_audio_bytes += nbytes
                done += 1
                if done % 1000 == 0 or done == total:
                    print(f"  converted {done}/{total} ({total_duration_sec / 3600:.2f}h, {total_audio_bytes / 1e6:.1f} MB)")

        for rec in all_records:
            rec["duration"] = durations_by_id[rec["id"]]

        # Manifest 書き出し（すべてバンドルルート基準の相対パス）
        manifests_dir = staging_dir / "manifests"
        for split_name in ("train", "valid", "test"):
            clean_rows = [strip_internal_fields(r) for r in splits[split_name]]
            write_jsonl(manifests_dir / f"{split_name}.jsonl", clean_rows)

        # 統計情報の保存
        split_summary = {}
        for split_name in ("train", "valid", "test"):
            rows = splits[split_name]
            terms_c = Counter(t for r in rows for t in r.get("used_terms", []))
            split_summary[split_name] = {
                "samples": len(rows),
                "unique_texts": len({r["text"] for r in rows}),
                "unique_group_keys": len({r["group_key"] for r in rows}),
                "unique_terms": len(terms_c),
                "duration_hours": round(sum(r["duration"] for r in rows) / 3600.0, 4),
                "tts_models": dict(Counter(str(r.get("tts_model")) for r in rows)),
            }

        bundle_stats = {
            "audio_format": args.audio_format,
            "sample_rate": 16000,
            "channels": 1,
            "seed": args.seed,
            "dedup_exact_text": not args.no_dedup,
            "dedup_stats": dedup_stats,
            "total_duration_hours": round(total_duration_sec / 3600.0, 4),
            "total_audio_mb": round(total_audio_bytes / 1e6, 2),
            "splits": split_summary,
        }
        (manifests_dir / "bundle_stats.json").write_text(
            json.dumps(bundle_stats, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        print(f"\n=== [4/4] Packing archive -> {out_tar} ===")
        tar_mode = "w:gz" if (args.gzip or str(out_tar).endswith(".gz")) else "w"
        with tarfile.open(out_tar, tar_mode) as tf:
            tf.add(manifests_dir, arcname="manifests")
            tf.add(staging_dir / "audio", arcname="audio")

    tar_mb = out_tar.stat().st_size / 1e6
    print("\n=== Done ===")
    print(f"archive        : {out_tar} ({tar_mb:.2f} MB)")
    print(f"sha256         : {sha256_file(out_tar)}")
    print(f"total duration : {total_duration_sec / 3600:.2f} hours")
    print("cross-split leak check: PASSED (0 exact-text & 0 normalized-key overlaps)")


if __name__ == "__main__":
    main()
