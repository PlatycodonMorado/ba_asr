"""2 / 6　文の行順を保ち、話者と参照音声を割り当てて合成する。
numpy、scipy、soundfile と Irodori-TTS の inference_runtime が必要。
vd は v2 VoiceDesign、v3 は v3 base の重み。音声コーデックも事前に用意する。
sentences は sentences.py の出力。--reference には切り出し済みの合成音声を指定。
voices は UTF-8 の JSON。次の項目を用意する。
  voices は声質の説明30件。emotions は感情名から指示文配列への対応。
  tags は感情名から付加記号への対応。scales は fast と double_fast の長さ倍率。
  whisper_prefix と reference_prefix は囁き用の接頭記号。
  cues は感情名と正規表現の組の配列。choices は発話の役割別の感情名配列。
  opposition と angry は反対を表す役割名と、その場合に使う正規表現。
  forced は行番号文字列から感情名への対応。include と exclude は参照を
  強制または禁止する囁きの行番号配列。個別の指定がなければ省略できる。
新規の output に音声と audio.jsonl を保存する。次は quality.py を使う。
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import median
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.signal import resample_poly
from scipy.sparse import coo_matrix, csc_matrix
import soundfile as sf

from train import check


def h(*args):
    return int(hashlib.sha256('|'.join((str(i) for i in args)).encode()).hexdigest()[:12], 16)

def seed(row):
    return 1 + h('N-B-1', row) % 2000000000


def manner(row, config):
    n, purpose, text = row["row"], row["purpose"], row["text"]
    for start, end in reversed(row["text_spans"]):
        text = text[:start] + "〇" + text[end:]
    if len(text) < 7:
        return "neutral"
    forced = config.get("forced", {})
    if str(n) in forced:
        return forced[str(n)]
    for emotion, pattern in config.get("cues", []):
        if re.search(pattern, text) and h(n, "cues") % 4:
            return emotion
    if re.search("[？?]", text) and h(n, "question") % 100 < 46:
        return "wondering"
    if purpose == config.get("opposition") and re.search(config["angry"], text) and h(n, "opp") % 8 == 0:
        return "angry"
    options = config.get("choices", {}).get(purpose, ["neutral"])
    return options[h("attitude", n) % len(options)]


# 通常話法の各語を15〜16回ずつ選び、同じ声質の重複を避ける。
def models(labels, config):
    normal = [j for j, b in enumerate(labels) if b['style'] == 'normal']
    assert len(normal) == 7057
    count = round(4673 * len(normal) / 7003)
    em = [manner(labels[j], config) for j in normal]
    cols = []
    rows = []
    lb = []
    ub = []

    def cons(seq, l, u):
        vs = list(seq)
        cols.extend(vs)
        rows.extend([len(lb)] * len(vs))
        lb.append(l)
        ub.append(u)
    idx = defaultdict(list)
    groups = defaultdict(list)
    for z, j in enumerate(normal):
        for w in labels[j]['term_ids']:
            idx[w].append(z)
        groups[em[z]].append(z)
    cons(range(len(normal)), count, count)
    for w in range(1, 514):
        cons(idx[w], 15, 16)
    for m, sub in groups.items():
        if m == 'neutral':
            continue
        target = round(len(sub) * 0.845)
        cons(sub, target, target)
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(lb), len(normal))).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected.*')
        result = milp(np.zeros(len(normal)), integrality=1,
                   bounds=Bounds(0, 1), constraints=LinearConstraint(A, lb, ub),
                   options={'threads': 1, 'random_seed': 11, 'time_limit': 20})
    if result.x is None:
        raise RuntimeError(result.message)
    vd = [normal[z] for z, x in enumerate(result.x) if x > 0.5]
    assert len(vd) == count == 4709
    return (vd, dict(zip(normal, em)))

def color(vd, labels):
    rng = random.Random(38180)

    def terms(j):
        return labels[j]['term_ids']
    used = defaultdict(set)
    freq = Counter()
    colorids = {}
    rng.shuffle(vd)
    for j in sorted(vd, key=lambda i: -len(terms(i))):
        choices = [c for c in range(1, 31) if all((c not in used[w] for w in terms(j)))]
        if not choices:
            raise ValueError('声質の候補不足')
        c = min(choices, key=lambda c: (freq[c], rng.random()))
        colorids[j] = c
        freq[c] += 1
        for w in terms(j):
            used[w].add(c)
    for _ in range(2000):
        a = max(freq, key=freq.get)
        b = min(freq, key=freq.get)
        if freq[a] - freq[b] <= 1:
            break
        edit = next((j for j in vd if colorids[j] == a and all((b not in used[w] for w in terms(j)))))
        for w in terms(edit):
            used[w].remove(a)
            used[w].add(b)
        colorids[edit] = b
        freq[a] -= 1
        freq[b] += 1
    assert min(freq.values()) == 156 and max(freq.values()) == 157
    assert all((15 <= len(used[w]) <= 16 for w in range(1, 514)))
    return colorids


def references(data, choose, skip):
    subset = [r for r in data if r['style'] == 'whisper']
    assert len(subset) == 1058
    terms = sorted({k for r in subset for k in r['term_ids']})
    assert len(terms) == 513
    by_term = {t: i for i, t in enumerate(terms)}
    A = np.zeros((513, len(subset)))
    lo = []
    hi = []
    weights = []
    for i, r in enumerate(subset):
        for t in r['term_ids']:
            A[by_term[t], i] = 1
        lo.append(int(r['row'] in choose))
        hi.append(int(r['row'] in choose or (r['row'] not in skip and len(r['unmarked']) > 10)))
        weights.append(-1000000 * len(r['term_ids']) - h('r0', r['row']) % 500)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options.*')
        result = milp(weights, integrality=np.ones(len(subset)),
                   bounds=Bounds(lo, hi), constraints=LinearConstraint(csc_matrix(A), 0, 1),
                   options={'threads': 1, 'mip_rel_gap': 0.0})
    assert result.success, result.message
    flags = np.rint(result.x).astype(int)
    occ = (A @ flags).astype(int)
    assert max(occ) == 1
    return {r['row'] for r, flag in zip(subset, flags) if flag}


def prepare(data, config):
    check(__debug__ and len(data) == 10082, "通常モードで全件を指定してください")
    vd, emotions = models(data, config)
    voices = color(vd, data)
    for row in data:
        row["unmarked"] = row["tts"]
    refs = references(data, set(config.get("include", [])), set(config.get("exclude", [])))
    for i, row in enumerate(data):
        n = row["row"]
        check(i + 1 == n and row["id"] == f"nb_{n:05d}", "行番号の不一致")
        style = row["style"]
        voice = voices.get(i, 0)
        emotion = emotions.get(i)
        row.update(model="vd" if voice else "v3", caption=None, seed=seed(n), scale=1.,
                   voice=voice, emotion=emotion)
        if voice:
            options = config["emotions"][emotion]
            row["caption"] = config["voices"][voice-1] + "で、" + options[h("manner", n) % len(options)] + "。"
        elif style == "normal":
            if emotion != "neutral":
                row["tts"] += config["tags"][emotion]
        elif n in refs:
            row["reference"] = True
            row["tts"] = config["reference_prefix"] + row["tts"]
        elif style == "whisper":
            row["tts"] = config["whisper_prefix"] + row["tts"]
            row["scale"] = .8
        else:
            row["scale"] = config["scales"][style]


def generate(runtime, row, used, target, reference=None, seconds=None):
    from irodori_tts.inference_runtime import SamplingRequest

    params = dict(text=row["tts"], caption=row["caption"], num_steps=40,
                  cfg_scale_text=3., seed=used, trim_tail=True, duration_scale=row["scale"])
    if row["model"] == "vd":
        params["cfg_scale_caption"] = 3.
    elif row.get("reference"):
        check(reference is not None and reference.is_file(), "合成した参照音声が必要です")
        params["ref_wav"] = str(reference)
    else:
        params["no_ref"] = True
    if seconds is not None:
        params["seconds"] = seconds
    result = runtime.synthesize(SamplingRequest(**params), log_fn=None)
    audio = result.audio
    x = np.asarray(audio.detach().float().cpu() if hasattr(audio, "cpu") else audio, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=0 if x.shape[0] <= 2 else 1)
    sr = int(result.sample_rate)
    g = math.gcd(sr, 16000)
    if not x.size:
        return None
    x = resample_poly(x, 16000//g, sr//g).astype(np.float32)
    if not np.isfinite(x).all() or not .4 <= len(x)/16000 <= 25:
        return None
    x = np.clip(x, -1, 1)
    rms = 20 * math.log10(max(float(np.sqrt(np.mean(x*x, dtype=np.float64))), 1e-8))
    if rms <= -50:
        return None
    sf.write(target, x, 16000, format="FLAC", subtype="PCM_16")
    check(sf.info(target).frames == len(x), "保存した音声の長さが不正です")
    return dict(duration=len(x)/16000, used_seed=used, seconds_requested=seconds)


def render(data, args, retry=False):
    from irodori_tts.inference_runtime import RuntimeKey, get_cached_runtime, clear_cached_runtime

    complete = []
    for model, checkpoint in (("vd", args.vd), ("v3", args.v3)):
        subset = [r for r in data if r["model"] == model]
        if not subset:
            continue
        runtime, _ = get_cached_runtime(RuntimeKey(
            checkpoint=str(checkpoint), model_device="cuda",
            codec_repo="Aratako/Semantic-DACVAE-Japanese-32dim",
            model_precision="bf16", codec_device="cuda", codec_precision="fp32",
            codec_deterministic_encode=True, codec_deterministic_decode=True,
            compile_model=False, compile_dynamic=False))
        for row in subset:
            target = args.output / f"{row['row']:05d}.flac"
            attempts = 1 if retry else (6 if model == "vd" else 3)
            for attempt in range(attempts):
                seconds = row.get("seconds_requested")
                if attempt >= 3 and len(row["tts"]) <= 10:
                    peers = [r["duration"] for r in complete if r["model"] == model
                             and r["root"] == row["root"] and abs(len(r["tts"])-len(row["tts"])) <= 2
                             and .8 <= r["duration"] <= 4. and not r.get("seconds_requested")]
                    if len(peers) >= 3:
                        seconds = round(median(peers), 3)
                used = row["seed"] + attempt * 1000003
                result = generate(runtime, row, used, target, args.reference, seconds)
                if result:
                    row.update(result, audio=target.name)
                    complete.append(row)
                    break
            else:
                check(retry, f"合成不成立 {row['row']}")
                row["audio"] = None
        del runtime
        clear_cached_runtime()


def save(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("sentences", "voices", "vd", "v3", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    rows = [json.loads(s) for s in args.sentences.read_text("utf-8-sig").splitlines()]
    prepare(rows, json.loads(args.voices.read_bytes()))
    if any(row.get("reference") for row in rows):
        check(args.reference and args.reference.is_file(), "合成した参照音声を指定してください")
    args.output.mkdir(parents=True, exist_ok=False)
    render(rows, args)
    save(args.output / "audio.jsonl", rows)


if __name__ == "__main__":
    main()
