"""3 / 6　音素の挿入・脱落と高音を検査し、合格した再合成分だけを差し替える。
manifest は synthesize.py の audio.jsonl。ctc は vocab.json を含む
prj-beatrice/japanese-hubert-base-phoneme-ctc のローカルディレクトリ。
numpy、scipy、soundfile、torch、transformers、pyopenjtalk と辞書を使う。
--readings は id からカナへの訂正表を持つ JSON。省略時は制御記号のない合成文から読む。
--remake 指定時は合成環境と --vd、--v3 が必要。参照または秒数指定付きの候補は対象外。
挿入・脱落には3回まで再合成し、残れば秒数指定でさらに3回、高音だけなら1回行う。
新規の output に inspection.jsonl、attempts.jsonl、selected.jsonl を保存する。
未解決時は元音声を残す。selected.jsonl の flags を確認してから train.py に渡す。
音声は目録からの相対パスで参照するため、元の音声と再合成先の両方を保持する。
"""
import argparse
from difflib import SequenceMatcher
import gc
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import unicodedata

import numpy as np
from scipy.fft import irfft, rfft

from train import check, manifest, wave
from synthesize import render, save


# 高い周期音の持続と、末尾の変化を調べる。
def longest(mask):
    d = np.diff(np.r_[False, mask, False].astype('i1'))
    return max(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)), key=lambda p: p[1] - p[0], default=(0, 0))

def span(mask):
    l, r = longest(mask)
    return int((r - l) * 20)

def q(a, p):
    return np.percentile(a, p)
win = np.hanning(640).astype('f')

def measure(x):
    f = np.lib.stride_tricks.sliding_window_view(x, 640)[::320]
    f = f - f.mean(axis=1, keepdims=True)
    db = 10 * np.log10(np.mean(f * f, axis=1) + 1e-12)
    peak = q(db, 95)
    active = db > max(peak - 32, -69)
    check(active.any(), '有音窓なし')
    live = np.flatnonzero(active)
    end = live[-1] + 1
    median = np.median(db[active])
    strong = db > max(peak - 16, median - 6)
    g = np.abs(rfft(f * win, axis=1, workers=1)) ** 2
    g /= np.sum(g, axis=1, keepdims=True) + 1e-15
    lo = g[:, :18].sum(axis=1)
    ac = irfft(np.abs(rfft(f, n=1280, axis=1, workers=1)) ** 2, axis=1, workers=1)[:, :232]
    ac /= ac[:, :1] + 1e-12
    local = ac[:, 1:-1]
    local = np.where((local >= ac[:, :-2]) & (local > ac[:, 2:]), local, 0)
    local[:, :12] = 0
    height = local.max(axis=1)
    lag = (local >= np.maximum(0.56, 0.9 * height[:, None])).argmax(axis=1) + 1
    pitch = np.where((lag > 1) & active & (height > 0.56), 16000.0 / lag, 0.0)
    voiced = (pitch > 0) & strong
    values = pitch[voiced]
    mid = float(np.median(values)) if len(values) > 0 else 0.0
    gaps = np.diff(live)
    cuts = np.flatnonzero((gaps >= 11) & (live[1:] >= end * 0.48) & (live[1:] <= end - 7))
    if len(cuts):
        cut = cuts[-1]
        gap = (gaps[cut] - 1) * 20
    else:
        gap = 0
    border = max(1, max(end - 62, int(end * 0.55)))
    region = slice(border, end)
    prior = pitch[:border][voiced[:border]]
    anchor = float(np.median(prior)) if len(prior) > 5 else mid
    high = voiced & (pitch >= max(490, anchor * 1.62)) & (lo < 0.22)

    def roll(z, n):
        n = min(n, len(z))
        return np.convolve(z, np.full(n, 1.0 / n), 'valid')

    hiav = roll(np.where(high, pitch, 0), 10)
    lt = max(0, border - 4)
    k = lt + int(hiav[lt:].argmax()) if lt < len(hiav) else int(hiav.argmax())
    edge_db = 10 * np.log10(np.mean(x[-80:] ** 2) + 1e-12)
    edge = bool(abs(x[-1]) > 0.01 and edge_db > 10 * np.log10(np.mean(x * x) + 1e-12) - 10)

    def continuous(z):
        return span(roll(z, 6) >= 0.82)
    return dict(gap_ms=int(gap), cut=int(edge), high_tail=round(float(hiav[k]), 1),
                high_ms=continuous(high[region]), high_any_ms=continuous(high))


def high(f):
    return (f["high_ms"] >= 300 or
            (f["high_tail"] >= 520 and f["high_ms"] >= 100 and (f["cut"] or f["gap_ms"] >= 300)) or
            (f["high_any_ms"] >= 380 and f["cut"]))


# カナを音素モデルの記号列に変換する。
K = {}

def row(s, c, vs='a i u e o'.split()):
    for k, v in zip(s, vs):
        K[k] = c + [v] if c else [v]
row('アイウエオ', [])
row('カキクケコ', ['k'])
row('ガギグゲゴ', ['g'])
row('サ_スセソ', ['s'])
row('ザ_ズゼゾ', ['z'])
row('タ__テト', ['t'])
row('ダ__デド', ['d'])
row('ナニヌネノ', ['n'])
row('ハヒ_ヘホ', ['h'])
row('バビブベボ', ['b'])
row('パピプペポ', ['p'])
row('マミムメモ', ['m'])
row('ラリルレロ', ['r'])
K.update({'シ': ['sh', 'i'], 'ジ': ['j', 'i'], 'ヂ': ['j', 'i'], 'ヅ': ['z', 'u'], 'チ': ['ch', 'i'], 'ツ': ['ts', 'u'], 'フ': ['f', 'u'], 'ヤ': ['y', 'a'], 'ユ': ['y', 'u'], 'ヨ': ['y', 'o'], 'ワ': ['w', 'a'], 'ヲ': ['o'], 'ン': ['N'], 'ッ': ['cl'], 'ヴ': ['v', 'u'], '_': ['pau']})
K.pop('_')
K['_'] = ['pau']
Y = {'キ': 'ky', 'ギ': 'gy', 'シ': 'sh', 'ジ': 'j', 'チ': 'ch', 'ニ': 'ny', 'ヒ': 'hy', 'ビ': 'by', 'ピ': 'py', 'ミ': 'my', 'リ': 'ry', 'デ': 'dy', 'フ': 'f', 'ツ': 'ts', 'ウ': 'w', 'ヴ': 'v', 'テ': 't', 'ト': 't', 'ド': 'd'}
S = {'ャ': 'a', 'ュ': 'u', 'ョ': 'o', 'ァ': 'a', 'ィ': 'i', 'ゥ': 'u', 'ェ': 'e', 'ォ': 'o'}

def ph(k):
    o = []
    i = 0
    while i < len(k):
        c = k[i]
        if i + 1 < len(k) and k[i + 1] in S and (c in Y):
            o += [Y[c], S[k[i + 1]]]
            i += 2
            continue
        if c == 'ー' and o:
            o.append(o[-1])
        elif c in S:
            o.append(S[c])
        elif c in K:
            p = K[c]
            if c == 'ウ' and o and (o[-1] == 'o'):
                p = ['o']
            if c == 'イ' and o and (o[-1] == 'e'):
                p = ['e']
            o += p
        i += 1
    return o


# 語と語の間に余分な音を置ける状態を設けて対応を取る。
ALPHA = 1.5

def emis(x, m, V):
    import torch
    x = torch.tensor(np.concatenate([np.zeros(8000), x, np.zeros(8000)]), dtype=torch.float32)[None].cuda()
    with torch.inference_mode():
        L = m(x).logits[0].float().log_softmax(-1)
    L = L.clone()
    for p, q in (('I', 'i'), ('U', 'u')):
        L[:, V[q]] = torch.logaddexp(L[:, V[q]], L[:, V[p]])
        L[:, V[p]] = -30
    for p in ('pau', 'sil'):
        L[:, 0] = torch.logaddexp(L[:, 0], L[:, V[p]])
        L[:, V[p]] = -30
    return L.cpu().numpy()

def align(L, y):
    """音素の間に「原稿に無い声」も入れる状態を置き、動的計画法で全体を対応させる"""
    s = np.zeros(2 * len(y) + 1, int)
    s[1::2] = y
    E = L[:, s].copy()
    star = np.maximum(L[:, 0], L[:, 1:].max(1) - ALPHA)
    E[:, 0::2] = star[:, None]
    n = len(s)
    T = len(E)
    P = np.full(n, -1000000000.0)
    P[:2] = E[0, :2]
    B = np.zeros((T, n), np.int8)
    skip = np.zeros(n, bool)
    skip[3::2] = s[3::2] != s[1:-2:2]
    for t in range(1, T):
        c = np.full((3, n), -1000000000.0)
        c[0] = P
        c[1, 1:] = P[:-1]
        c[2, 2:] = np.where(skip[2:], P[:-2], -1000000000.0)
        k = c.argmax(0)
        B[t] = k
        P = c[k, np.arange(n)] + E[t]
    j = n - 1 if P[-1] > P[-2] else n - 2
    S = np.zeros(T, int)
    for t in range(T - 1, -1, -1):
        S[t] = j
        j -= int(B[t, j])
    return S

def scores(L, kana, V):
    y = [V[p] for p in ph(kana)]
    S = align(L, y)
    g = L.argmax(1)
    best = L.max(1)
    gop = np.array([(best[S == 2 * i + 1] - L[S == 2 * i + 1, y[i]]).min() if (S == 2 * i + 1).any() else 12.0 for i in range(len(y))]).clip(0, 12)
    w = min(5, len(gop))
    miss = float(np.convolve(gop, np.ones(w) / w, 'valid').max())
    run = mx = 0
    prev = 0
    for t in range(len(g)):
        if S[t] % 2 == 0:
            if g[t] and g[t] != prev:
                run += 1
                mx = max(mx, run)
        else:
            run = 0
        prev = g[t]
    return (miss, mx)

def drop(L, kana, inv):
    y = ph(kana)
    g = L.argmax(1)
    h = [inv[t] for k, t in enumerate(g) if t and (k == 0 or t != g[k - 1])]
    best = (0, '')
    for op, p, q, c, e in SequenceMatcher(None, y, h, autojunk=False).get_opcodes():
        n = q - p if op == 'delete' else q - p - (e - c) if op == 'replace' and q - p - (e - c) >= 3 else 0
        if n > best[0]:
            best = (n, ' '.join(y[p:q]))
    return best


def seed(i, k):
    return int(hashlib.sha256(f'{i}:{k}'.encode('ascii')).hexdigest()[:8], 16) & 2147483647

def flags(m):
    return [name for name, hit in (('挿入', m['extra'] >= 5), ('脱落', m['miss'] > 2.5 and m['drop'] >= 5), ('強く高い周期音', m['high'])) if hit]


def examine(rows, folder, readings):
    import torch
    from transformers import HubertForCTC

    vocab = json.loads((folder / "vocab.json").read_bytes())
    inverse = {v: k for k, v in vocab.items()}
    model = HubertForCTC.from_pretrained(folder, local_files_only=True).eval().cuda()
    for row in rows:
        if not row["audio"]:
            row["flags"] = ["合成不成立"]
            continue
        x = wave(row)
        kana = readings[row["id"]]
        logits = emis(x, model, vocab)
        check(np.isfinite(logits).all(), "音素スコアが非有限です")
        miss, extra = scores(logits, kana, vocab)
        count, _ = drop(logits, kana, inverse)
        metrics = dict(miss=round(miss, 3), extra=int(extra), drop=int(count), high=bool(high(measure(x))))
        row.update(metrics=metrics, flags=flags(metrics))
    del model
    gc.collect()
    torch.cuda.empty_cache()


def duration(row, original, targets):
    peers = [r["duration"] for r in original if r["id"] not in targets
             and r["model"] == row["model"] and r["style"] == row["style"]
             and abs(len(r["tts"])-len(row["tts"])) <= 2 and .8 <= r["duration"] <= 4.
             and r.get("seconds_requested") is None]
    check(len(peers) >= 3, "秒数を決める比較対象が3本未満です")
    return median(peers)


def expected(rows, overrides):
    import pyopenjtalk

    result = {}
    for row in rows:
        key = row["id"]
        text = unicodedata.normalize("NFKC", row["unmarked"])
        kana = overrides.get(key) or re.sub(r"[^ァ-ヺー]", "", pyopenjtalk.g2p(text, kana=True))
        check(ph(kana), "想定音素が空です")
        result[key] = kana
    check(overrides.keys() <= result.keys(), "読みの訂正に未知の id があります")
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("manifest", "ctc", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--readings", type=Path)
    parser.add_argument("--remake", action="store_true")
    for name in ("vd", "v3"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    original = manifest(args.manifest)
    check([row["row"] for row in original] == list(range(1, len(original)+1)), "行順または行番号が不正です")
    overrides = json.loads(args.readings.read_bytes()) if args.readings else {}
    readings = expected(original, overrides)
    args.output.mkdir(parents=True, exist_ok=False)
    examine(original, args.ctc, readings)
    targets = {r["id"] for r in original if r["flags"]}
    active = [r for r in original if r["flags"]]
    primary = {r["id"] for r in active if flags(dict(r["metrics"], high=False))}
    chosen = {r["id"]: r for r in original}
    history = []

    save(args.output / "inspection.jsonl", (
        dict(id=r["id"], metrics=r["metrics"], flags=r["flags"]) for r in original))
    if args.remake:
        check(args.vd and args.v3, "再合成用のモデルを両方とも指定してください")
        check(not any(r.get("reference") or r.get("seconds_requested") for r in active),
              "参照音声または秒数指定のある候補は元の作り直し条件の対象外です")
        for attempt in range(1, 7):
            if attempt == 2:
                active = [r for r in active if r["id"] in primary]
            if not active:
                break
            folder = args.output / f"round-{attempt}"
            folder.mkdir()
            candidates = []
            for row in active:
                seconds = duration(row, original, targets) if attempt >= 4 else None
                candidate = dict(row, seed=seed(row["id"], attempt), seconds_requested=seconds)
                candidate.pop("metrics")
                candidates.append(candidate)
            options = argparse.Namespace(vd=args.vd, v3=args.v3, reference=None, output=folder)
            render(candidates, options, retry=True)
            for candidate in candidates:
                if candidate["audio"]:
                    candidate["file"] = folder / candidate["audio"]
                    candidate["frames"] = round(candidate["duration"] * 16000)
            examine(candidates, args.ctc, readings)
            failed = []
            for row, candidate in zip(active, candidates, strict=True):
                history.append(dict(id=row["id"], attempt=attempt, flags=candidate["flags"],
                                    metrics=candidate.get("metrics"), seed=candidate["seed"]))
                if candidate["flags"]:
                    failed.append(row)
                else:
                    chosen[row["id"]] = candidate
            active = failed

    final = []
    for key, row in chosen.items():
        final.append(dict(id=key, text=row["text"], audio=os.path.relpath(row["file"], args.output),
                          flags=row["flags"], metrics=row["metrics"], used_seed=row["used_seed"],
                          replaced=key in targets and not row["flags"]))
    save(args.output / "attempts.jsonl", history)
    save(args.output / "selected.jsonl", final)
    print("候補", len(targets), "交換", sum(r["replaced"] for r in final),
          "残存", sum(bool(r["flags"]) for r in final))


if __name__ == "__main__":
    main()
