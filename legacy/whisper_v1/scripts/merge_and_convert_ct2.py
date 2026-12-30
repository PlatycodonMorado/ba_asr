#!/usr/bin/env python3
"""
学習済み Whisper LoRA アダプターをベースモデルへマージし、
CTranslate2（faster-whisper 用）形式へ変換＆スモークテストを行うスクリプト。

処理フロー:
  1. ベースモデル + LoRA アダプターをロードし merge_and_unload() で統合
  2. 統合モデルと processor (tokenizer.json / preprocessor_config.json) を一時/指定ディレクトリへ保存
  3. ct2-transformers-converter で CTranslate2 形式へ変換（デフォルト: int8_float16）
  4. faster-whisper で変換済みモデルをロードし、簡易スモークテストを実行

Usage (Colab 例):
    python scripts/merge_and_convert_ct2.py \
      --base-model openai/whisper-large-v3 \
      --adapter-dir /content/drive/MyDrive/ba_asr/runs/run_01 \
      --output-dir /content/ct2_model \
      --quantization int8_float16 \
      --smoke-test-manifest /content/dataset/manifests/test.jsonl \
      --audio-root /content/dataset \
      --smoke-test-samples 3
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor


DTYPE_MAP = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def merge_lora_to_dir(
    base_model_name: str,
    adapter_dir: Path,
    merged_dir: Path,
    merge_dtype: str,
    language: str,
    task: str,
) -> list[str]:
    dtype = DTYPE_MAP[merge_dtype]
    print("=== [1/3] Merging LoRA adapter into base model ===")
    print(f"base_model  : {base_model_name}")
    print(f"adapter_dir : {adapter_dir}")
    print(f"merge_dtype : {dtype}")
    print(f"merged_dir  : {merged_dir}")

    t0 = time.perf_counter()
    base_model = WhisperForConditionalGeneration.from_pretrained(
        base_model_name,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()

    # 推論時のキャッシュ有効化と基本 generation_config の整備
    merged_model.config.use_cache = True
    merged_model.config.apply_spec_augment = False
    merged_model.generation_config.language = language
    merged_model.generation_config.task = task

    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_dir), safe_serialization=True)

    # tokenizer.json / preprocessor_config.json を確実に揃えるためベースまたはアダプタから保存
    processor_source = (
        str(adapter_dir)
        if (adapter_dir / "tokenizer.json").exists()
        and (adapter_dir / "preprocessor_config.json").exists()
        else base_model_name
    )
    processor = WhisperProcessor.from_pretrained(
        processor_source,
        language=language,
        task=task,
    )
    processor.save_pretrained(str(merged_dir))

    # 変換前にメモリ解放（Colab RAM 圧迫を防ぐ）
    del peft_model, base_model, merged_model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    print(f"merged model saved in {elapsed:.1f}s")

    present_files = [p.name for p in sorted(merged_dir.iterdir()) if p.is_file()]
    return present_files


def run_ct2_converter(
    merged_dir: Path,
    output_dir: Path,
    quantization: str,
    copy_files: list[str],
) -> None:
    print("\n=== [2/3] Converting merged model to CTranslate2 ===")
    if output_dir.exists():
        raise FileExistsError(f"Choose a new CT2 output directory: {output_dir}")
    converter_bin = shutil.which("ct2-transformers-converter")
    if converter_bin is None:
        # 同じ Python 環境の bin/ 配下も探す
        cand = Path(sys.executable).parent / "ct2-transformers-converter"
        if not cand.is_file():
            cand = cand.with_suffix(".exe")
        if cand.is_file():
            converter_bin = str(cand)
        else:
            raise FileNotFoundError(
                "ct2-transformers-converter not found in PATH. "
                "Install ctranslate2 via `pip install ctranslate2`."
            )

    for fname in copy_files:
        if not (merged_dir / fname).is_file():
            raise FileNotFoundError(f"Requested copy file missing: {merged_dir / fname}")

    cmd = [
        converter_bin,
        "--model", str(merged_dir),
        "--output_dir", str(output_dir),
        "--quantization", quantization,
    ]
    if copy_files:
        cmd.extend(["--copy_files", *copy_files])

    print("running:", " ".join(cmd))
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    elapsed = time.perf_counter() - t0
    print(f"CTranslate2 conversion completed in {elapsed:.1f}s -> {output_dir}")

    # 重要ファイルの存在確認
    for required in ("model.bin", "config.json"):
        if not (output_dir / required).exists():
            raise RuntimeError(f"Expected CT2 artifact missing: {output_dir / required}")
    for fname in copy_files:
        if not (output_dir / fname).exists():
            raise RuntimeError(f"Copied file missing in CT2 output: {output_dir / fname}")


def _resolve_smoke_device_and_compute(
    requested_device: str,
    requested_compute: str | None,
    quantization: str,
) -> tuple[str, str]:
    if requested_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = requested_device

    if requested_compute:
        compute_type = requested_compute
    elif device == "cuda":
        compute_type = quantization
    else:
        # CPU では int8_float16 / float16 が非対応なため int8 へフォールバック
        compute_type = "int8" if "int8" in quantization else "float32"

    return device, compute_type


def run_faster_whisper_smoke_test(
    ct2_dir: Path,
    quantization: str,
    device: str = "auto",
    compute_type: str | None = None,
    language_code: str = "ja",
    smoke_audio: Path | None = None,
    smoke_manifest: Path | None = None,
    audio_root: Path | None = None,
    smoke_samples: int = 3,
    beam_size: int = 3,
) -> dict[str, Any]:
    print("\n=== [3/3] Running faster-whisper smoke test ===")
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise ImportError(
            "faster-whisper is required for smoke testing. "
            "Install via `pip install faster-whisper` or pass --skip-smoke-test."
        ) from e

    resolved_device, resolved_compute = _resolve_smoke_device_and_compute(
        device, compute_type, quantization
    )
    print(f"model_dir    : {ct2_dir}")
    print(f"device       : {resolved_device}")
    print(f"compute_type : {resolved_compute}")

    t_load0 = time.perf_counter()
    model = WhisperModel(
        str(ct2_dir),
        device=resolved_device,
        compute_type=resolved_compute,
    )
    load_sec = time.perf_counter() - t_load0
    print(f"loaded faster-whisper model in {load_sec:.2f}s")

    test_items: list[tuple[str, Path, str | None]] = []
    temp_dir_ctx = None

    if smoke_audio is not None:
        if not smoke_audio.exists():
            raise FileNotFoundError(f"Smoke test audio not found: {smoke_audio}")
        test_items.append((smoke_audio.name, smoke_audio, None))
    elif smoke_manifest is not None:
        if not smoke_manifest.exists():
            raise FileNotFoundError(f"Smoke test manifest not found: {smoke_manifest}")
        with smoke_manifest.open("r", encoding="utf-8") as f:
            for line in f:
                if len(test_items) >= smoke_samples:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                raw_audio = Path(row["audio"])
                resolved = (
                    raw_audio
                    if (raw_audio.is_absolute() or audio_root is None)
                    else (audio_root / raw_audio)
                )
                if resolved.exists():
                    test_items.append((str(row.get("id", resolved.name)), resolved, row.get("text")))
        if not test_items:
            raise RuntimeError(
                f"No existing audio files resolved from {smoke_manifest} (audio_root={audio_root})"
            )
    else:
        # テスト音声未指定時は 1.5 秒のダミー 16kHz 音声でロード＆推論経路を検証
        temp_dir_ctx = tempfile.TemporaryDirectory(prefix="ct2_smoke_")
        dummy_wav = Path(temp_dir_ctx.name) / "dummy_silence.wav"
        dummy = np.zeros(int(16000 * 1.5), dtype=np.float32)
        sf.write(str(dummy_wav), dummy, 16000, format="WAV", subtype="PCM_16")
        test_items.append(("dummy_silence", dummy_wav, None))

    outputs: list[dict[str, Any]] = []
    try:
        for item_id, wav_path, ref_text in test_items:
            t0 = time.perf_counter()
            segments, info = model.transcribe(
                str(wav_path),
                language=language_code,
                beam_size=beam_size,
                condition_on_previous_text=False,
            )
            hyp = "".join(seg.text for seg in segments).strip()
            elapsed = time.perf_counter() - t0
            print(f"  [{item_id}] ({elapsed:.2f}s, lang={info.language})")
            if ref_text is not None:
                print(f"    REF: {ref_text}")
            print(f"    HYP: {hyp}")
            outputs.append({
                "id": item_id,
                "audio": str(wav_path),
                "ref": ref_text,
                "hyp": hyp,
                "elapsed_sec": round(elapsed, 3),
                "detected_language": info.language,
            })
    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()

    print("smoke test PASSED.")
    return {
        "device": resolved_device,
        "compute_type": resolved_compute,
        "load_sec": round(load_sec, 3),
        "samples": outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge Whisper LoRA adapter, convert to CTranslate2, and smoke test with faster-whisper."
    )
    parser.add_argument("--base-model", default="openai/whisper-large-v3")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--merged-dir",
        type=Path,
        default=None,
        help="Optional directory to keep merged HF model. If omitted, uses a temp dir and cleans up.",
    )
    parser.add_argument(
        "--merge-dtype",
        choices=["float16", "fp16", "bfloat16", "bf16", "float32", "fp32"],
        default="float16",
        help="Precision used when loading/merging base + LoRA (default: float16).",
    )
    parser.add_argument(
        "--quantization",
        choices=["int8_float16", "float16", "int8", "int8_bfloat16", "bfloat16", "float32"],
        default="int8_float16",
        help="CTranslate2 quantization mode (default: int8_float16 for 8GB local GPU).",
    )
    parser.add_argument(
        "--copy-files",
        nargs="+",
        default=["tokenizer.json", "preprocessor_config.json"],
        help="Files copied from merged HF dir into CT2 output dir.",
    )
    parser.add_argument("--language", default="Japanese")
    parser.add_argument("--language-code", default="ja")
    parser.add_argument("--task", default="transcribe")
    # Kept for older invocations. CT2 --force recursively deletes the output directory.
    parser.add_argument("--no-force", action="store_true", help=argparse.SUPPRESS)

    # Smoke test options
    parser.add_argument("--skip-smoke-test", action="store_true")
    parser.add_argument("--smoke-test-audio", type=Path, default=None)
    parser.add_argument("--smoke-test-manifest", type=Path, default=None)
    parser.add_argument("--audio-root", type=Path, default=None)
    parser.add_argument("--smoke-test-samples", type=int, default=3)
    parser.add_argument("--smoke-test-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--smoke-test-compute-type", default=None)
    parser.add_argument("--beam-size", type=int, default=3)

    args = parser.parse_args()

    if not args.adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter_dir}")
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new CT2 output directory: {args.output_dir}")
    if args.merged_dir is not None:
        merged_path, output_path = args.merged_dir.resolve(), args.output_dir.resolve()
        if output_path == merged_path or output_path in merged_path.parents:
            parser.error("--merged-dir must be outside --output-dir")
        if args.merged_dir.exists() and any(args.merged_dir.iterdir()):
            raise FileExistsError(f"Choose an empty merged model directory: {args.merged_dir}")

    temp_merged_ctx = None
    if args.merged_dir is None:
        temp_merged_ctx = tempfile.TemporaryDirectory(prefix="whisper_merged_")
        merged_dir = Path(temp_merged_ctx.name)
    else:
        merged_dir = args.merged_dir

    try:
        merge_lora_to_dir(
            base_model_name=args.base_model,
            adapter_dir=args.adapter_dir,
            merged_dir=merged_dir,
            merge_dtype=args.merge_dtype,
            language=args.language,
            task=args.task,
        )

        run_ct2_converter(
            merged_dir=merged_dir,
            output_dir=args.output_dir,
            quantization=args.quantization,
            copy_files=args.copy_files,
        )
    finally:
        if temp_merged_ctx is not None:
            temp_merged_ctx.cleanup()

    smoke_summary = None
    if not args.skip_smoke_test:
        smoke_summary = run_faster_whisper_smoke_test(
            ct2_dir=args.output_dir,
            quantization=args.quantization,
            device=args.smoke_test_device,
            compute_type=args.smoke_test_compute_type,
            language_code=args.language_code,
            smoke_audio=args.smoke_test_audio,
            smoke_manifest=args.smoke_test_manifest,
            audio_root=args.audio_root,
            smoke_samples=args.smoke_test_samples,
            beam_size=args.beam_size,
        )

    info = {
        "base_model": args.base_model,
        "adapter_dir": str(args.adapter_dir),
        "output_dir": str(args.output_dir),
        "merge_dtype": args.merge_dtype,
        "quantization": args.quantization,
        "copy_files": args.copy_files,
        "smoke_test": smoke_summary,
    }
    (args.output_dir / "conversion_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    total_mb = sum(p.stat().st_size for p in args.output_dir.rglob("*") if p.is_file()) / 1e6
    print(f"\n=== Export Complete ===\nCT2 model dir: {args.output_dir} ({total_mb:.1f} MB)")


if __name__ == "__main__":
    main()
