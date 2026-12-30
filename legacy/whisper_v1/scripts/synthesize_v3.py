# Portions of this file are derived from Irodori-TTS
# https://github.com/Aratako/Irodori-TTS
# Copyright (c) Aratako (Chihiro Arata)
# Licensed under the MIT License
"""
sentences_with_kana.jsonl から音声を合成。

【中間方針】声質(voice_styles.json)と感情(emotion_styles.json)を分離し、
文ごとに「{声質}で、{文のemotionに応じた読み方}」というキャプションを
合成時に組み立てて VoiceDesign に渡す。これにより
「明るい声質の子が悲しく話す」のような声質×感情の直交した多様性を出す。

- VoiceDesign(vd_v2): 組み立てたキャプションでスタイル制御
- v3_base: no_ref。スタイル指定不可なので emotion=neutral 寄りに使う
- emotion が neutral 以外(=スタイルを効かせたい文)は VoiceDesign に寄せる

Usage:
    cd Irodori-TTS
    uv run python ../scripts/synthesize_v3.py --limit 20  # 試走
    uv run python ../scripts/synthesize_v3.py             # 本番
    uv run python ../scripts/synthesize_v3.py --resume    # 再開
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent
IRODORI = HERE.parent / "Irodori-TTS"
if IRODORI.is_dir() and str(IRODORI) not in sys.path:
    sys.path.insert(0, str(IRODORI))

from huggingface_hub import hf_hub_download  # noqa: E402

from irodori_tts.inference_runtime import (  # noqa: E402
    RuntimeKey,
    SamplingRequest,
    get_cached_runtime,
    save_wav,
)


def resolve_checkpoint(repo_id: str) -> str:
    return hf_hub_download(repo_id=repo_id, filename="model.safetensors")


def build_runtime_key(checkpoint_path: str, args) -> RuntimeKey:
    return RuntimeKey(
        checkpoint=checkpoint_path,
        model_device=args.model_device,
        codec_repo="Aratako/Semantic-DACVAE-Japanese-32dim",
        model_precision=args.model_precision,
        codec_device=args.model_device,
        codec_precision="fp32",
        codec_deterministic_encode=True,
        codec_deterministic_decode=True,
        compile_model=False,
        compile_dynamic=False,
    )


# ------------------------------------------------------------------
# キャプション組み立て: 声質 × 感情
# ------------------------------------------------------------------
def load_styles(voice_path, emotion_path):
    with open(voice_path, encoding="utf-8") as f:
        voices = json.load(f)["voices"]
    with open(emotion_path, encoding="utf-8") as f:
        emotion_styles = json.load(f)["styles"]
    return voices, emotion_styles


def build_caption(emotion, voices, emotion_styles, rng):
    """文の emotion に応じて「{声質}で、{読み方}。」を組み立てる。

    emotion が styles に無ければ neutral にフォールバック。
    """
    voice = rng.choice(voices)
    phrases = emotion_styles.get(emotion) or emotion_styles.get("neutral")
    manner = rng.choice(phrases)
    return f"{voice}で、{manner}。"


def assign_model(sentence, rng, args):
    """モデル振り分け。emotion=neutral 以外はスタイルを効かせたいので
    VoiceDesign に寄せる。emoji 付きも従来どおり VoiceDesign 優先。"""
    has_emoji = sentence.get("has_emoji", False)
    emotion = sentence.get("emotion", "neutral")
    wants_style = has_emoji or (emotion != "neutral")
    if wants_style:
        use_v3 = rng.random() < args.style_v3_prob   # スタイル文を v3 に回す確率は低め
    else:
        use_v3 = rng.random() < args.v3_ratio
    return "v3_base" if use_v3 else "vd_v2"


def sample_settings(s, model_name, voices, emotion_styles, rng):
    seed = rng.randint(0, 2**31 - 1)
    caption = None
    if model_name != "v3_base":
        caption = build_caption(s.get("emotion", "neutral"), voices, emotion_styles, rng)
    return seed, caption


def synthesize_one(s, model_name, runtime, voices, emotion_styles, rng, args):
    seed, used_caption = sample_settings(s, model_name, voices, emotion_styles, rng)
    if model_name == "v3_base":
        request = SamplingRequest(
            text=s["text_for_tts"],
            caption=None,
            no_ref=True,
            num_steps=args.num_steps,
            cfg_scale_text=args.cfg_scale_text,
            seed=seed,
            trim_tail=True,
        )
    else:
        request = SamplingRequest(
            text=s["text_for_tts"],
            caption=used_caption,
            num_steps=args.num_steps,
            cfg_scale_text=args.cfg_scale_text,
            cfg_scale_caption=args.cfg_scale_caption,
            seed=seed,
            trim_tail=True,
        )

    return runtime.synthesize(request, log_fn=None), used_caption


def sort_metadata(metadata_path: pathlib.Path) -> None:
    if not metadata_path.exists():
        return
    with open(metadata_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    records.sort(key=lambda r: r.get("id", ""))
    with open(metadata_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[sort] sorted {len(records)} records by id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="../data/intermediate/sentences_with_kana.jsonl")
    ap.add_argument("--voices", default="../data/prompts/voice_styles.json")
    ap.add_argument("--emotion-styles", default="../data/prompts/emotion_styles.json")
    ap.add_argument("--output-dir", default="../data/tts_dataset")
    ap.add_argument("--v3-repo", default="Aratako/Irodori-TTS-500M-v3")
    ap.add_argument("--vd-repo", default="Aratako/Irodori-TTS-500M-v2-VoiceDesign")
    ap.add_argument("--v3-ratio", type=float, default=0.5,
                    help="neutral 文を v3_base に回す確率")
    ap.add_argument("--style-v3-prob", type=float, default=0.15,
                    help="スタイル文(emoji付き/emotion≠neutral)を v3 に回す確率(低めに)")
    ap.add_argument("--num-steps", type=int, default=40)
    ap.add_argument("--cfg-scale-text", type=float, default=3.0)
    ap.add_argument("--cfg-scale-caption", type=float, default=3.0)
    ap.add_argument("--model-device", default="cuda")
    ap.add_argument("--model-precision", default="bf16", choices=["fp32", "bf16"])
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--order", choices=["v3_first", "vd_first"], default="v3_first")
    args = ap.parse_args()

    rng = random.Random(args.seed_base)

    voices, emotion_styles = load_styles(args.voices, args.emotion_styles)
    print(f"[init] {len(voices)} voices x {len(emotion_styles)} emotion styles")

    out_dir = pathlib.Path(args.output_dir)
    (out_dir / "wavs").mkdir(parents=True, exist_ok=True)
    metadata_path = out_dir / "metadata.jsonl"

    sentences = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            sentences.append(json.loads(line))
    if args.limit is not None:
        sentences = sentences[:args.limit]
        print(f"[limit] processing first {len(sentences)} sentences")

    if not sentences:
        raise ValueError("No input sentences")
    by_id = {}
    output_paths = set()
    for s in sentences:
        key = s["id"]
        if (not isinstance(key, str) or not key or key != key.strip()
                or key in {".", ".."} or re.search(r"[/\\:\x00]", key)):
            raise ValueError(f"Invalid audio id: {key!r}")
        path = pathlib.Path(f"{key}.wav")
        if path in output_paths:
            raise ValueError(f"Duplicate audio id: {key!r}")
        output_paths.add(path)
        by_id[key] = s

    existing = set()
    separator = ""
    if args.resume and metadata_path.exists():
        with open(metadata_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                old = json.loads(line)
                key = old["id"]
                s = by_id.get(key)
                if (key in existing or s is None
                        or any(old.get(k) != s.get(k) for k in ("text", "text_for_tts", "emotion"))
                        or any(old.get(k, []) != s.get(k, []) for k in ("used_terms", "used_emojis"))):
                    raise ValueError(f"Inconsistent resume data for id={key}. Use a new output directory.")
                if not (out_dir / old["audio_file"]).is_file():
                    raise FileNotFoundError(f"Missing audio for id={key}. Use a new output directory.")
                existing.add(key)
                # 末尾の改行だけが欠けた記録に、次の行をつなげない。
                separator = "" if line.endswith("\n") else "\n"
        print(f"[resume] {len(existing)} entries already done")

    print(f"[plan] {len(sentences) - len(existing)} sentences to process")
    if len(sentences) == len(existing):
        sort_metadata(metadata_path)
        return

    # 再開時も全件を同じ順序で抽選し、完了済みの文だけ合成を省く。
    assignments = {s["id"]: assign_model(s, rng, args) for s in sentences}
    v3_group = [s for s in sentences if assignments[s["id"]] == "v3_base"]
    vd_group = [s for s in sentences if assignments[s["id"]] == "vd_v2"]
    print(f"[plan] v3_base: {len(v3_group)}, vd_v2: {len(vd_group)}")

    groups = [("v3_base", args.v3_repo, v3_group), ("vd_v2", args.vd_repo, vd_group)]
    if args.order == "vd_first":
        groups.reverse()
    keys = {
        model_name: build_runtime_key(resolve_checkpoint(repo), args)
        for model_name, repo, group in groups if any(s["id"] not in existing for s in group)
    }

    mode = "a" if args.resume and metadata_path.exists() else "w"
    n_done = 0
    n_fail = 0

    with open(metadata_path, mode, encoding="utf-8") as fout:
        fout.write(separator)
        for model_name, _, group in groups:
            if model_name in keys:
                print(f"\n[load] switching to {model_name}")
                runtime, _ = get_cached_runtime(keys[model_name])
            for s in group:
                if s["id"] in existing:
                    sample_settings(s, model_name, voices, emotion_styles, rng)
                    continue
                wav_path = out_dir / "wavs" / f"{s['id']}.wav"
                try:
                    result, used_caption = synthesize_one(
                        s, model_name, runtime, voices, emotion_styles, rng, args
                    )
                    save_wav(str(wav_path), result.audio, result.sample_rate)

                    record = {
                        "id": s["id"],
                        "audio_file": f"wavs/{s['id']}.wav",
                        "text": s["text"],
                        "text_for_tts": s["text_for_tts"],
                        "caption": used_caption,
                        "emotion": s.get("emotion"),
                        "model": model_name,
                        "used_terms": s.get("used_terms", []),
                        "used_emojis": s.get("used_emojis", []),
                        "seed": result.used_seed,
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fout.flush()
                    n_done += 1
                    cap_summary = "" if used_caption is None else f" | {used_caption[:24]}..."
                    print(f"[{s['id']}] OK ({model_name}{cap_summary})")
                except Exception as e:
                    n_fail += 1
                    print(f"[{s['id']}] FAIL ({model_name}): {e}")
                    traceback.print_exc()
                    continue

    sort_metadata(metadata_path)
    print(f"\n[done] generated={n_done} failed={n_fail}")
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
