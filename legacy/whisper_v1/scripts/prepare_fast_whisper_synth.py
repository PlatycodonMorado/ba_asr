#!/usr/bin/env python3
"""
Irodori-TTS を使って早口（⏩ / ⏩⏩）・囁き（👂）の追加学習データを
1,500〜2,500 件生成するための計画作成＆品質フィルタ付き合成ラッパー。

特徴:
  - 既存の data/tts_dataset/ と Irodori-TTS/ は読み取り専用で参照。
  - バンドル（work/colab_bundle.tar）の train.jsonl に含まれる ID からのみ抽出するため、
    同じデータの valid / test の ID を選ばない。バンドルがなければ停止する。
  - ASR 教師ラベル (text) には絵文字を入れず、TTS 入力 (text_for_tts) にのみ ⏩ / ⏩⏩ / 👂 を付与。
  - --plan-only（デフォルト）: 合成計画 JSONL のみ作成（GPU不要・数秒で完了）。
  - --synthesize: Irodori-TTS で合成し、元音声との長さ比（dur_ratio）および音量チェックで
    無音や許容範囲外のサンプルを除外し、16kHz mono FLAC で保存。

Usage (プロジェクトルート から実行):
  # 1) 計画 JSONL のみ作成（2,000 件）
  python3 scripts/prepare_fast_whisper_synth.py --count 2000 --plan-only

  # 2) 数件だけ試走合成（ローカル GPU / Irodori-TTS 環境を使用）
  Irodori-TTS/.venv/bin/python scripts/prepare_fast_whisper_synth.py \
    --count 2000 --synthesize --limit 5 --resume

  # 3) 本番合成（途中再開対応）
  Irodori-TTS/.venv/bin/python scripts/prepare_fast_whisper_synth.py \
    --count 2000 --synthesize --resume
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tarfile
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, TextIO

import numpy as np

STYLE_SPECS = {
    "fast": {
        "emoji": "⏩",
        "manners": [
            "早口で一気にまくしたてるように話す",
            "興奮して勢いよく早口で話す",
            "急いでテンポよく話す",
        ],
        "dur_ratio_min": 0.30,
        "dur_ratio_max": 1.15,
    },
    "double_fast": {
        "emoji": "⏩⏩",
        "manners": [
            "かなり早口で息継ぎ少なくまくしたてるように話す",
            "焦った様子で一気に早口で話す",
        ],
        "dur_ratio_min": 0.25,
        "dur_ratio_max": 1.05,
    },
    "whisper": {
        "emoji": "👂",
        "manners": [
            "ささやくような小さい声で話す",
            "自信なさげにぼそぼそと小声で話す",
            "独り言のように控えめな小声で話す",
        ],
        "dur_ratio_min": 0.45,
        "dur_ratio_max": 2.00,
    },
}

ZWJ_AND_VARIATION_PATTERN = re.compile(r"[\U0000200D\U0000FE0F]+", flags=re.UNICODE)


def strip_emojis(text: str, used_emojis: list[str] | None) -> str:
    emojis = sorted((str(e) for e in (used_emojis or []) if e), key=len, reverse=True)
    for e in emojis:
        text = text.replace(e, "")
    return ZWJ_AND_VARIATION_PATTERN.sub("", text).strip()


def load_train_texts_from_bundle(bundle_tar: Path) -> dict[str, str]:
    """過去のバンドルに同一 ID が混入していないか確認し、学習用の ID と文を返す。"""
    texts: dict[str, str] = {}
    with tarfile.open(bundle_tar, "r:*") as tf:
        for split in ("train", "valid", "test"):
            name = f"manifests/{split}.jsonl"
            if split != "train" and name not in tf.getnames():
                continue
            with tf.extractfile(name) as member:
                for line in member:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    key = str(row["id"])
                    if key in texts:
                        raise ValueError(f"Duplicate training id={key} in {name}")
                    if split == "train":
                        texts[key] = row["text"]
    return texts


def select_balanced_candidates(
    metadata_rows: list[dict[str, Any]],
    allowed_ids: set[str],
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """
    train 所属レコードから、用語カバレッジが偏らないよう最小出現優先＋ランダムで count 件を選定。
    """
    pool = [r for r in metadata_rows if str(r.get("id")) in allowed_ids]
    if not pool:
        raise RuntimeError("No candidate records found after filtering by train IDs.")

    rng = random.Random(seed)
    rng.shuffle(pool)

    # 用語出現回数が少ない候補を優先しつつ選択
    term_usage: Counter[str] = Counter()
    selected: list[dict[str, Any]] = []
    remaining = list(pool)

    target = min(count, len(remaining))
    while len(selected) < target and remaining:
        # ランダム小バッチから最小用語使用回数のレコードを選ぶ（高速かつ均等）
        sample_k = min(32, len(remaining))
        idxs = rng.sample(range(len(remaining)), sample_k)
        best_idx = min(
            idxs,
            key=lambda i: (
                min((term_usage[t] for t in remaining[i].get("used_terms", [])), default=9999),
                -len(remaining[i].get("used_terms", [])),
            ),
        )
        rec = remaining.pop(best_idx)
        for t in rec.get("used_terms", []):
            term_usage[t] += 1
        selected.append(rec)

    return selected


def build_plan(
    metadata_path: Path,
    dataset_root: Path,
    bundle_tar: Path,
    voices_path: Path,
    count: int,
    fast_ratio: float,
    double_fast_ratio: float,
    whisper_ratio: float,
    seed: int,
) -> list[dict[str, Any]]:
    ratio_sum = fast_ratio + double_fast_ratio + whisper_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Style ratios must sum to 1.0, got {ratio_sum:.4f}")

    if not bundle_tar or not bundle_tar.is_file():
        raise FileNotFoundError(f"Training split required: {bundle_tar}")
    train_texts = load_train_texts_from_bundle(bundle_tar)
    with metadata_path.open(encoding="utf-8") as f:
        metadata_rows = [json.loads(line) for line in f if line.strip()]
    voices = json.loads(voices_path.read_text(encoding="utf-8"))["voices"]

    candidates = select_balanced_candidates(metadata_rows, set(train_texts), count=count, seed=seed)
    rng = random.Random(seed)

    n_fast = int(round(len(candidates) * fast_ratio))
    n_dfast = int(round(len(candidates) * double_fast_ratio))
    styles = (
        ["fast"] * n_fast
        + ["double_fast"] * n_dfast
        + ["whisper"] * max(0, len(candidates) - n_fast - n_dfast)
    )
    rng.shuffle(styles)

    # ID は生成ごとに振り直されるため、同じ ID の別の文を追加学習しない。
    # バンドル作成時に選べる句読点・絵文字除去の違いだけは許容する。
    if __package__:
        from .prepare_colab_bundle import normalize_asr_text
    else:
        from prepare_colab_bundle import normalize_asr_text

    plan: list[dict[str, Any]] = []
    for idx, (rec, style) in enumerate(zip(candidates, styles)):
        spec = STYLE_SPECS[style]
        if not any(
            train_texts[str(rec["id"])] == normalize_asr_text(str(rec["text"]), rec.get("used_emojis"), punct, emoji)
            for punct in (False, True) for emoji in (False, True)
        ):
            raise ValueError(f"Training label mismatch for id={rec['id']}. Check the bundle and dataset.")
        clean_label = train_texts[str(rec["id"])]
        clean_tts_base = strip_emojis(str(rec.get("text_for_tts") or clean_label), rec.get("used_emojis"))

        emoji = spec["emoji"]
        voice = rng.choice(voices)
        manner = rng.choice(spec["manners"])
        caption = f"{voice}で、{manner}。"

        # 既存元音声の長さ取得（長さ比フィルタの基準値）
        orig_audio = dataset_root / str(rec["audio_file"])
        orig_dur = None
        if orig_audio.exists():
            try:
                import soundfile as sf
                orig_dur = round(float(sf.info(str(orig_audio)).duration), 4)
            except Exception:
                orig_dur = None

        plan.append({
            "id": f"fq_{style[:1]}_{idx:05d}",
            "orig_id": str(rec["id"]),
            "style": style,
            "emoji": emoji,
            "text": clean_label,
            "text_for_tts": f"{emoji}{clean_tts_base}",
            "caption": caption,
            "orig_duration": orig_dur,
            "used_terms": rec.get("used_terms", []),
            "source": f"synthetic_irodori_{style}",
        })

    return plan


def evaluate_audio_quality(
    audio_16k: np.ndarray,
    style: str,
    orig_duration: float | None,
) -> tuple[bool, dict[str, Any]]:
    """
    合成音声の長さ・RMS・元音声との長さ比チェック。
    長さ比は元音声が 0.3 秒超のときのみ検査する。早口でも少し長くなることは許容する。
    """
    dur = len(audio_16k) / 16000.0
    if not audio_16k.size or not np.isfinite(audio_16k).all():
        return False, {
            "duration": round(dur, 4), "rms_db": None, "dur_ratio": None,
            "reject_reasons": ["non_finite_audio" if audio_16k.size else "empty_audio"],
        }
    rms = float(np.sqrt(np.mean(audio_16k ** 2))) + 1e-12
    rms_db = 20.0 * float(np.log10(rms))
    spec = STYLE_SPECS[style]

    reasons: list[str] = []
    if dur < 0.5:
        reasons.append(f"too_short({dur:.2f}s)")
    if dur > 25.0:
        reasons.append(f"too_long({dur:.2f}s)")
    if rms_db < -50.0:
        reasons.append(f"near_silence({rms_db:.1f}dBFS)")

    dur_ratio = None
    if orig_duration and orig_duration > 0.3:
        dur_ratio = dur / orig_duration
        if dur_ratio < spec["dur_ratio_min"]:
            reasons.append(f"ratio_too_low({dur_ratio:.2f}<{spec['dur_ratio_min']})")
        elif dur_ratio > spec["dur_ratio_max"]:
            reasons.append(f"ratio_too_high({dur_ratio:.2f}>{spec['dur_ratio_max']})")

    metrics = {
        "duration": round(dur, 4),
        "rms_db": round(rms_db, 2),
        "dur_ratio": round(dur_ratio, 3) if dur_ratio is not None else None,
        "reject_reasons": reasons,
    }
    return (len(reasons) == 0), metrics


def resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return audio.astype(np.float32, copy=False)
    if sr == 48000:
        from scipy.signal import resample_poly
        return resample_poly(audio, up=1, down=3).astype(np.float32)
    import librosa
    return librosa.resample(audio, orig_sr=sr, target_sr=16000).astype(np.float32)


def load_done_ids(targets: list[dict[str, Any]], out_dir: Path) -> set[str]:
    """採択・棄却の記録を今回の計画と照合し、処理済みの ID を返す。"""
    planned = {r["id"]: r for r in targets}
    done_ids: set[str] = set()
    for p in (out_dir / "manifest_accepted.jsonl", out_dir / "manifest_rejected.jsonl"):
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    old = json.loads(line)
                    key = old["id"]
                    rec = planned.get(key)
                    if key in done_ids or rec is None or any(old.get(k) != v for k, v in rec.items()):
                        raise ValueError(f"Inconsistent resume data for id={key} in {p}. Use a new output directory.")
                    if p.name == "manifest_accepted.jsonl" and not (out_dir / old["audio"]).is_file():
                        raise FileNotFoundError(f"Missing accepted audio for id={key}")
                    done_ids.add(key)
    return done_ids


def open_records(path: Path, resume: bool) -> TextIO:
    """追記用に開く。末尾の改行だけが欠けた記録に、次の行をつなげない。"""
    unterminated = resume and path.exists() and path.read_bytes()[-1:] not in (b"", b"\n")
    f = path.open("a" if resume else "w", encoding="utf-8")
    if unterminated:
        f.write("\n")
    return f


def run_synthesis(
    plan: list[dict[str, Any]],
    out_dir: Path,
    irodori_dir: Path,
    vd_repo: str,
    model_device: str,
    model_precision: str,
    num_steps: int,
    cfg_scale_text: float,
    cfg_scale_caption: float,
    limit: int | None,
    resume: bool,
    seed_base: int,
) -> None:
    import soundfile as sf

    if irodori_dir.is_dir() and str(irodori_dir) not in sys.path:
        sys.path.insert(0, str(irodori_dir))

    from huggingface_hub import hf_hub_download
    from irodori_tts.inference_runtime import RuntimeKey, SamplingRequest, get_cached_runtime

    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    acc_path = out_dir / "manifest_accepted.jsonl"
    rej_path = out_dir / "manifest_rejected.jsonl"

    targets = plan[:limit] if limit is not None else plan
    done_ids: set[str] = set()
    if resume:
        done_ids = load_done_ids(targets, out_dir)
        print(f"[resume] {len(done_ids)} already processed")

    pending = [r for r in targets if r["id"] not in done_ids]
    print(f"[synth] pending={len(pending)} (total plan={len(targets)})")
    if not pending:
        return

    ckpt = hf_hub_download(repo_id=vd_repo, filename="model.safetensors")
    key = RuntimeKey(
        checkpoint=ckpt,
        model_device=model_device,
        codec_repo="Aratako/Semantic-DACVAE-Japanese-32dim",
        model_precision=model_precision,
        codec_device=model_device,
        codec_precision="fp32",
        codec_deterministic_encode=True,
        codec_deterministic_decode=True,
        compile_model=False,
        compile_dynamic=False,
    )
    runtime, _ = get_cached_runtime(key)

    rng = random.Random(seed_base)
    n_acc = n_rej = n_err = 0

    with open_records(acc_path, resume) as facc, open_records(rej_path, resume) as frej:
        for rec in targets:
            seed = rng.randint(0, 2**31 - 1)
            if rec["id"] in done_ids:
                continue
            try:
                req = SamplingRequest(
                    text=rec["text_for_tts"],
                    caption=rec["caption"],
                    num_steps=num_steps,
                    cfg_scale_text=cfg_scale_text,
                    cfg_scale_caption=cfg_scale_caption,
                    seed=seed,
                    trim_tail=True,
                )
                result = runtime.synthesize(req, log_fn=None)
                wav = np.asarray(result.audio, dtype=np.float32)
                if wav.ndim == 2:
                    wav = wav.mean(axis=0 if wav.shape[0] <= 2 else 1)
                wav_16k = resample_to_16k(wav, int(result.sample_rate))
                # inf をクリップで ±1 に変換すると品質チェックで異常を検出できない。
                if np.isfinite(wav_16k).all():
                    wav_16k = np.clip(wav_16k, -1.0, 1.0)

                ok, qm = evaluate_audio_quality(wav_16k, rec["style"], rec["orig_duration"])
                out_row = {
                    **rec,
                    "audio": f"audio/{rec['id']}.flac",
                    "seed": result.used_seed,
                    **qm,
                }
                if ok:
                    sf.write(str(audio_dir / f"{rec['id']}.flac"), wav_16k, 16000, format="FLAC", subtype="PCM_16")
                    facc.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                    facc.flush()
                    n_acc += 1
                    print(f"[{rec['id']}] ACCEPT ({rec['style']}, dur={qm['duration']}s, ratio={qm['dur_ratio']}, rms={qm['rms_db']}dB)")
                else:
                    frej.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                    frej.flush()
                    n_rej += 1
                    print(f"[{rec['id']}] REJECT ({rec['style']}): {qm['reject_reasons']}")
            except Exception as e:
                n_err += 1
                print(f"[{rec['id']}] ERROR: {e}")
                traceback.print_exc()

    print(f"\n[done] accepted={n_acc}, rejected={n_rej}, errors={n_err}")
    if n_err:
        raise SystemExit(1)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    parser = argparse.ArgumentParser(
        description="Plan & synthesize Irodori-TTS ⏩ (fast) / 👂 (whisper) extra training samples with quality filtering."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("data/tts_dataset"))
    parser.add_argument("--voices", type=Path, default=Path("data/prompts/voice_styles.json"))
    parser.add_argument(
        "--bundle-tar",
        type=Path,
        default=Path("work/colab_bundle.tar"),
        help="Used to restrict candidates strictly to train.jsonl IDs (prevents valid/test leak).",
    )
    parser.add_argument("--irodori-dir", type=Path, default=Path("Irodori-TTS"))
    parser.add_argument("--output-dir", type=Path, default=Path("work/fast_whisper_synth"))

    parser.add_argument("--count", type=int, default=2000, help="Target number of extra samples (recommended: 1500-2500).")
    parser.add_argument("--fast-ratio", type=float, default=0.50)
    parser.add_argument("--double-fast-ratio", type=float, default=0.15)
    parser.add_argument("--whisper-ratio", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=100)

    # Execution mode
    parser.add_argument("--plan-only", action="store_true", help="Only write plan.jsonl without running GPU synthesis.")
    parser.add_argument("--synthesize", action="store_true", help="Run Irodori-TTS synthesis with duration-ratio quality filter.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples to synthesize (for smoke tests).")
    parser.add_argument("--resume", action="store_true")

    # Irodori-TTS params
    parser.add_argument("--vd-repo", default="Aratako/Irodori-TTS-500M-v2-VoiceDesign")
    parser.add_argument("--model-device", default="cuda")
    parser.add_argument("--model-precision", default="bf16", choices=["fp32", "bf16"])
    parser.add_argument("--num-steps", type=int, default=40)
    parser.add_argument("--cfg-scale-text", type=float, default=4.0)
    parser.add_argument("--cfg-scale-caption", type=float, default=4.0)

    args = parser.parse_args()

    def _res(p: Path) -> Path:
        return p if p.exists() else (project_root / p)

    dataset_root = _res(args.dataset_root)
    metadata_path = dataset_root / "metadata.jsonl"
    voices_path = _res(args.voices)
    bundle_tar = _res(args.bundle_tar)
    irodori_dir = _res(args.irodori_dir)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "plan.jsonl"

    plan = build_plan(
        metadata_path=metadata_path,
        dataset_root=dataset_root,
        bundle_tar=bundle_tar,
        voices_path=voices_path,
        count=args.count,
        fast_ratio=args.fast_ratio,
        double_fast_ratio=args.double_fast_ratio,
        whisper_ratio=args.whisper_ratio,
        seed=args.seed,
    )

    if args.resume and args.synthesize and not args.plan_only:
        # 再開できない場合に、以前の計画を書き換えない。
        load_done_ids(plan[:args.limit], out_dir)
    with plan_path.open("w", encoding="utf-8") as f:
        for r in plan:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    style_c = Counter(r["style"] for r in plan)
    terms_covered = len({t for r in plan for t in r.get("used_terms", [])})
    print("=== Fast / Whisper Extra Synthesis Plan ===")
    print(f"plan_path     : {plan_path} ({len(plan)} samples)")
    print(f"styles        : {dict(style_c)}")
    print(f"unique terms  : {terms_covered}")
    print("leak guard    : train.jsonl IDs only")

    if args.synthesize and not args.plan_only:
        run_synthesis(
            plan=plan,
            out_dir=out_dir,
            irodori_dir=irodori_dir,
            vd_repo=args.vd_repo,
            model_device=args.model_device,
            model_precision=args.model_precision,
            num_steps=args.num_steps,
            cfg_scale_text=args.cfg_scale_text,
            cfg_scale_caption=args.cfg_scale_caption,
            limit=args.limit,
            resume=args.resume,
            seed_base=args.seed,
        )
    else:
        print("(plan-only mode; pass --synthesize to run Irodori-TTS)")


if __name__ == "__main__":
    main()
