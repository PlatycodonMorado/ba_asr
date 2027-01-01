"""1 / 6　文と話法を割り当てる。Python 3.11、numpy、scipy.optimize.milp を使用。
入力は UTF-8 の JSON。用語や型は配布物に含めない。

lexicon の terms は順序付き配列。各要素に surface（表記）、reading（資料の読み）、
kana（合成と採点に使う読み）、group（分類一文字）を指定する。異表記を同一の
対象とみなすときは同じ owner を付ける。score が false の語は認識の加点専用。
学習・採点対象は513語。認識と採点の追加項目は各コマンドの --help を参照。

templates は採用済みの候補に絞った次の設定を受け取る。
  group_order は分類を処理する順序、large_groups は交換法を使う分類の配列。
  old_count は展開後の先頭に並べた既存候補数。既存原型を最低2011種使用する。
  templates は root（原型番号）、purpose（発話の役割）、form（型）、
  groups（枠順に分類を連結した文字列の配列）を持つオブジェクトの配列。
  枠は {数字}、分岐は角括弧内を | で区切る。枠は左から1個か2個。
  branch は枝の開始番号で既定は1。skip は採用しない枝番号の配列。
  label_changes は表記用の置換前後の文字列を組にした配列。指定順に適用する。
  excluded_shapes、excluded_text、excluded_kana は検証用の除外配列。
  表記と型は NFKC 後に記号と下線を除き、型の枠は〇に統一。読みはさらにカナ化。
出力は1行1件の JSON で10082件。次に synthesize.py へ渡す。
候補不足や重複があれば停止する。最適化オプション -O は使用しない。
"""
import argparse
from collections import Counter, defaultdict, namedtuple
import json
from pathlib import Path
import random
import re
import unicodedata
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from train import check


def norm(s):
    return re.sub('[\\W_]', '', unicodedata.normalize('NFKC', s))
slot = re.compile('\\{(\\w+)\\}')

def branches(s):
    m = re.search('\\[([^\\[\\]]*)\\]', s)
    if not m:
        yield s
        return
    for opt in m[1].split('|'):
        yield from branches(s[:m.start()] + opt + s[m.end():])
Template = namedtuple('Template', 'i b kind act tail shape local pos')

def pair_ok(a, b):
    return a != b and who[a] != who[b] and (reads[a] != reads[b]) and (labels[a] not in labels[b]) and (labels[b] not in labels[a])

def short(t, limit):
    return len(t.kind) == 1 and 2 <= len(t.shape) <= limit + 1


# 原型、語尾、各枠の前後二文字を同一の伏せ字表現で比較する。
def catalog(spec):
    global pool_by_group, groupsize, labels, reads, sounds, who, old_count
    global group_order, large_groups
    items = [t for t in spec["terms"] if t.get("score", True)]
    labels = [t["surface"] for t in items]
    check(len(labels) == len(set(labels)) == 513 and all(labels), "学習対象は異なる513語です")
    reads = [kana(t["reading"]) for t in items]
    sounds = [kana(norm(t["kana"])) for t in items]
    check(all(re.fullmatch("[ァ-ヿー]+", sound) for sound in sounds), "用語の読みを確認してください")
    who = [t.get("owner", t["surface"]) for t in items]
    pool_by_group = defaultdict(list)
    for i, item in enumerate(items):
        pool_by_group[item["group"]].append(i)
    groupsize = {g: len(v) for g, v in pool_by_group.items()}
    group_order = spec["group_order"]
    large_groups = spec["large_groups"]
    check(Counter(group_order) == Counter(list(groupsize)) and all(len(g) == 1 for g in groupsize),
          "分類の順序が不正です")
    old_count = spec["old_count"]
    templates, raw = [], []
    blocked = set(spec.get("excluded_shapes", []))
    literal = re.compile("|".join(map(re.escape, labels)))
    for entry in spec["templates"]:
        for branch, form in enumerate(branches(entry["form"]), entry.get("branch", 1)):
            if branch in entry.get("skip", []):
                continue
            shape = norm(label(slot.sub("〇", form), spec))
            offsets = [i for i, c in enumerate(shape) if c == "〇"]
            check(len(offsets) == len(slot.findall(form)) in (1, 2), "型の枠数が不正です")
            check(shape not in blocked and not literal.search(shape), "除外対象または用語を含む型です")
            local = tuple(shape[max(0, i-2):i+3] for i in offsets)
            pos = tuple("頭" if i == 0 else "末" if i == len(shape)-1 else "中" for i in offsets)
            for kind in entry["groups"]:
                check(len(kind) == len(offsets) and set(kind) <= groupsize.keys(), "枠と分類の不一致")
                templates.append(Template(entry["root"], branch, kind, entry["purpose"],
                                          shape[-4:], shape, local, pos))
                raw.append(form)
    check(0 <= old_count <= len(raw), "旧候補数が不正です")
    check(len({(t.i, t.b, t.kind) for t in templates}) == len(raw), "型の重複")
    return templates, raw, items


def kana(s):
    return unicodedata.normalize("NFKC", s).translate(
        str.maketrans({chr(i): chr(i+96) for i in range(0x3041, 0x3097)}))


def label(text, spec):
    for a, b in spec.get("label_changes", []):
        text = text.replace(a, b)
    return text


# 分類ごとに型の利用回数を決め、小分類は整数計画、大分類は枠の交換で割り付ける。
def after(t, b):
    p = t.shape.split('〇')[1 + b]
    return p[:1] or ('次枠' if b + 1 < len(t.kind) else '末')

def plan(T, limit, end, problem='max', N=10082, legacy=2011, force=None):
    iv = []
    low = []
    high = []
    cost = []
    rr = []
    cc = []
    vv = []
    lb = []
    ub = []

    def var(l, h, c=0, integer=0):
        low.append(l)
        high.append(h)
        cost.append(c)
        iv.append(integer)
        return len(iv) - 1

    def cons(d, l=-np.inf, h=np.inf):
        assert d or l <= 0 <= h, (l, h)
        rr.extend([len(lb)] * len(d))
        cc.extend(d)
        vv.extend(d.values())
        lb.append(l)
        ub.append(h)

    def ones(I):
        return dict.fromkeys(I, 1)
    groups = defaultdict(list)
    roots = defaultdict(list)
    tails = defaultdict(list)
    size = groupsize
    for j, t in enumerate(T):
        groups[''.join(sorted(t.kind))].append(j)
        roots[t.i].append(j)
        tails[t.tail].append(j)
        sz = [size[g] for g in t.kind]
        U = sz[0] if len(sz) == 1 else min(2 * min(sz), sz[0] * sz[1])
        var(0, min(23, U), integer=1)
    cons(ones(range(len(T))), N, N)
    for g, num in size.items():
        cons({j: t.kind.count(g) for j, t in enumerate(T) if g in t.kind}, 32 * num, 32 * num)
        cons(ones(groups[g]), 3 * num)
        cons(ones((j for j in groups[g] if short(T[j], 3))), num, num)
        cons(ones((j for j, t in enumerate(T) if t.kind[0] == g and t.pos[0] == '頭')), num)
        h = ones((j for j, t in enumerate(T) if t.kind[-1] == g and t.pos[-1] == '末'))
        e = end if isinstance(end, int) else end[g]
        cons(h, e * num)
    for gh, ids in groups.items():
        if len(gh) == 1:
            continue
        g, h = gh
        cap = sum((pair_ok(u, v) and (g != h or u < v) for u in pool_by_group[g] for v in pool_by_group[h]))
        if sum((high[j] for j in ids)) > cap:
            cons(ones(ids), h=cap)
    for tail, ids in tails.items():
        if sum((high[j] for j in ids)) > 23:
            cons(ones(ids), h=23)
    sources = []
    types = []
    for i, ids in roots.items():
        if sum((high[j] for j in ids)) > 23:
            cons(ones(ids), h=23)
        used = var(0, 1, -1 if problem == 'max' else 0, integer=1)
        types.append(used)
        cons({**ones(ids), used: -1}, 0)
        old = [j for j in ids if j < old_count]
        if old:
            if old == ids:
                sources.append(used)
            else:
                f = var(0, 1, integer=1)
                cons({**ones(old), f: -1}, 0)
                sources.append(f)
        for g in sorted(set(''.join((T[j].kind for j in ids)))):
            cap = limit[g] if isinstance(limit, dict) else limit
            d = {j: T[j].kind.count(g) for j in ids if g in T[j].kind}
            U = min(23 * max(d.values()), sum((high[j] * k for j, k in d.items())))
            if U > cap * size[g]:
                cons(d, h=cap * size[g])
    cons(ones(sources), legacy)
    if force:
        cons(ones(types), force)
    if problem == 'near':
        for g, num in size.items():
            cons(ones((j for j in groups[g] if short(T[j], 8))), h=num * 4)
        v = var(0, 32, 1, 1)
        weight = defaultdict(Counter)
        for j, t in enumerate(T):
            for b, g in enumerate(t.kind):
                weight[g, after(t, b)][j] += 1
        for (g, ch), d in weight.items():
            if sum((high[j] * n for j, n in d.items())) > size[g] * 3:
                cons({**d, v: -size[g]}, h=0)
    matrix = coo_matrix((vv, (rr, cc)), shape=(len(lb), len(iv))).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected.*')
        res = milp(cost, integrality=iv,
                   bounds=Bounds(low, high), constraints=LinearConstraint(matrix, lb, ub),
                   options=dict(threads=1, random_seed=11, mip_rel_gap=0.0, time_limit=50))
    if res.status == 2:
        return (None, None)
    if res.status != 0:
        raise RuntimeError(res.message)
    x = np.rint(res.x[:len(T)]).astype(int)
    assert np.max(abs(x - res.x[:len(T)])) < 1e-05
    value = round(res.fun * (-1 if problem == 'max' else 1))
    assert abs(abs(res.fun) - value) < 0.0001
    return (x.tolist(), value)

def assign_small(g, T, slots, Y, rng, cap, ends, peak):
    pool = pool_by_group[g]
    packets = defaultdict(list)
    for p in slots:
        row, b = divmod(p, 2)
        j = J[row]
        t = T[j]
        q = Y[p ^ 1] if len(t.kind) == 2 else -1
        shared = t.kind[1 - b] if len(t.kind) == 2 else ''
        same = j if len(t.kind) == 1 and cap != 1 else -1
        packets[t.i, t.pos[b], short(t, 3), shared, q, same, after(t, b) if peak else '', short(t, 8)].append(p)
    lo = []
    hi = []
    integral = []
    rr = []
    cc = []
    vv = []
    lb = []
    ub = []
    rules = defaultdict(dict)

    def cons(d, l=-np.inf, h=np.inf):
        if not d and l <= 0 <= h:
            return
        rr.extend([len(lb)] * len(d))
        cc.extend(d)
        vv.extend(d.values())
        lb.append(l)
        ub.append(h)

    def new(top, integer=1):
        lo.append(0)
        hi.append(top)
        integral.append(integer)
        return len(hi) - 1
    record = []
    for (i, pos, sh, other, q, same, nxt, short8), P in packets.items():
        tmp = {}
        order = list(pool)
        rng.shuffle(order)
        for w in order:
            if q != -1 and (not pair_ok(w, q)):
                continue
            j = new(1 if same >= 0 or q != -1 else min(len(P), cap))
            tmp[j] = 1
            record.append((j, w, P))
            rules['all', w][j] = 1
            rules[pos, w][j] = 1
            rules['root', w, i][j] = 1
            if short8:
                rules['other8', w][j] = 1
            if peak:
                rules['after', w, nxt][j] = 1
            if sh:
                rules['short', w][j] = 1
            if not other:
                rules['solo', w][j] = 1
            elif q != -1:
                rules['pair', w, q][j] = 1
            else:
                rules['next', w, other][j] = 1
        cons(tmp, len(P), len(P))
    for w in pool:
        for k, v in [('all', 32), ('short', 1)]:
            cons(rules[k, w], v, v)
        for k, v in [('solo', 3), ('頭', 1)]:
            cons(rules[k, w], v)
        cons(rules['末', w], max(1, ends), 2 if not ends else np.inf)
    if cap > 1:
        extras = defaultdict(dict)
    for (cat, w, *rest), d in rules.items():
        if cat == 'root':
            cons(d, h=cap)
            if cap > 1:
                u = new(cap - 1, integer=1)
                extras[w][u] = 1
                cons({**d, u: -1}, h=1)
        elif cat == 'other8':
            cons(d, h=4)
        elif cat == 'after':
            cons(d, h=peak)
        elif cat == 'pair':
            cons(d, h=1)
        elif cat == 'next':
            n = sum((pair_ok(w, v) for v in pool_by_group[rest[0]]))
            if sum((hi[j] for j in d)) > n:
                cons(d, h=n)
    if cap > 1:
        for d in extras.values():
            cons(d, h=13)
    A = coo_matrix((vv, (rr, cc)), shape=(len(lb), len(hi))).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected.*')
        res = milp([0.0] * len(hi), integrality=integral,
                   bounds=Bounds(lo, hi), constraints=LinearConstraint(A, lb, ub),
                   options=dict(threads=1, random_seed=11, time_limit=7))
    if res.x is None:
        return (g, '小分類の割当', res.status)
    for j, w, P in record:
        for _ in range(round(res.x[j])):
            Y[P.pop()] = w
    assert not any(packets.values())
    return None

def allocate(T, x, cap, ends, seed, peak=0, show=False):
    global J
    J = [j for j, c in enumerate(x) for _ in range(c)]
    slots = defaultdict(list)
    Y = [-1] * (2 * len(J))
    for i, j in enumerate(J):
        for b, g in enumerate(T[j].kind):
            slots[g].append(i * 2 + b)
    rng = random.Random(seed)
    order = group_order
    for g in order:
        e = ends[g] if isinstance(ends, dict) else ends
        k = cap[g] if isinstance(cap, dict) else cap
        fn = assign_large if g in large_groups else assign_small
        r = fn(g, T, slots[g], Y, rng, k, e, peak)
        if r:
            return (None, r)
        if show:
            print(g, 'ok', flush=True)
    return ([(j, tuple(Y[2 * i:2 * i + len(T[j].kind)])) for i, j in enumerate(J)], None)

def assign_large(g, T, slots, Y, rng, cap, ends, peak):
    pool = pool_by_group[g]
    other8 = {}
    c8 = Counter()
    nxt = {}
    frequency = {w: Counter() for w in pool}
    sh = {}
    ft = {}
    rt = {}
    ctx = {}
    peer = {}
    for p in slots:
        i, b = divmod(p, 2)
        j = J[i]
        t = T[j]
        other8[p] = int(short(t, 8))
        nxt[p] = after(t, b)
        sh[p] = short(t, 3)
        ft[p] = (int(t.pos[b] == '末'), int(len(t.kind) == 1), int(t.pos[b] == '頭'))
        rt[p] = t.i
        ctx[p] = (t.local[b], t.tail)
        peer[p] = len(t.kind) > 1
    goals = {w: [max(1, ends), 3, 1] for w in pool}
    if not ends:
        for w in rng.sample(pool, sum((ft[p][0] for p in slots)) - len(pool)):
            goals[w][0] = 2
    cnt = {w: [0, 0, 0] for w in pool}
    rem = dict.fromkeys(pool, 32)

    def put(p, w):
        Y[p] = w
        rem[w] -= 1
        for k in range(3):
            cnt[w][k] += ft[p][k]
    S = [p for p in slots if sh[p]]
    assert len(S) == len(pool)
    rng.shuffle(S)
    for p, w in zip(S, pool):
        put(p, w)
    for k in range(3):
        P = [p for p in slots if Y[p] < 0 and ft[p][k]]
        rng.shuffle(P)
        required = [w for w in pool for _ in range(goals[w][k] - cnt[w][k])]
        rng.shuffle(required)
        if len(required) > len(P):
            return (g, '不足', k, len(required), len(P))
        for p, w in zip(P, required):
            put(p, w)
    residual = [w for w in pool for _ in range(rem[w])]
    rng.shuffle(residual)
    for p in slots:
        if Y[p] == -1:
            put(p, residual.pop())
    assert not residual
    roots = {w: Counter() for w in pool}
    around = {w: Counter() for w in pool}
    tails = {w: Counter() for w in pool}
    pairs = Counter()
    keys = Counter()

    def pack(p, w):
        q = Y[p ^ 1] if peer[p] else -1
        key = (J[p // 2], sounds[w], None) if q < 0 else (J[p // 2], sounds[q], sounds[w]) if p % 2 else (J[p // 2], sounds[w], sounds[q])
        return ((min(w, q), max(w, q)) if q >= 0 else None, key)

    def up(p, w, d):
        c8[w] += other8[p] * d
        frequency[w][nxt[p]] += d
        roots[w][rt[p]] += d
        around[w][ctx[p][0]] += d
        tails[w][ctx[p][1]] += d
        pair, k = pack(p, w)
        if pair and (p % 2 == 0 or Y[p ^ 1] not in poolset):
            pairs[pair] += d
        if p % 2 == 0 or Y[p ^ 1] not in poolset:
            keys[k] += d
    poolset = set(pool)
    for p in slots:
        up(p, Y[p], 1)

    def bad(p):
        w = Y[p]
        pair, k = pack(p, w)
        return ((other8[p] and c8[w] > 4) or (peak and frequency[w][nxt[p]] > peak)
                or roots[w][rt[p]] > cap or keys[k] > 1
                or (pair and (not pair_ok(*pair) or pairs[pair] > 1)))

    def adjust(p, w, d):
        c8[w] += other8[p] * d
        frequency[w][nxt[p]] += d
        roots[w][rt[p]] += d
        around[w][ctx[p][0]] += d
        tails[w][ctx[p][1]] += d
        pair, k = pack(p, w)
        if pair:
            pairs[pair] += d
        keys[k] += d
        for i in range(3):
            cnt[w][i] += ft[p][i] * d

    def gain(p, q):
        u = Y[p]
        v = Y[q]
        if p // 2 == q // 2 or u == v:
            return None
        for i in range(3):
            d = ft[p][i] - ft[q][i]
            if d > 0 and cnt[u][i] <= goals[u][i] or (d < 0 and cnt[v][i] <= goals[v][i]):
                return None
        if other8[p] != other8[q] and (c8[v if other8[p] else u] >= 4):
            return None
        if peak and nxt[p] != nxt[q] and (frequency[u][nxt[q]] >= peak or frequency[v][nxt[p]] >= peak):
            return None
        if rt[p] != rt[q] and (roots[u][rt[q]] >= cap or roots[v][rt[p]] >= cap):
            return None
        p1, k1 = pack(p, v)
        p2, k2 = pack(q, u)
        if p1 and (not pair_ok(*p1) or pairs[p1]) or (p2 and (not pair_ok(*p2) or pairs[p2])):
            return None
        if p1 and p1 == p2 or k1 == k2:
            return None
        if keys[k1] or keys[k2]:
            return None
        val = 0
        if peak and nxt[p] != nxt[q]:
            val += frequency[u][nxt[q]] + frequency[v][nxt[p]] - frequency[u][nxt[p]] - frequency[v][nxt[q]] + 2
        for D, h, j in [(roots, rt[p], rt[q]), (around, ctx[p][0], ctx[q][0]), (tails, ctx[p][1], ctx[q][1])]:
            if h != j:
                val += D[u][j] + D[v][h] - D[u][h] - D[v][j] + 2
        return val

    def exchange(p, q):
        u = Y[p]
        v = Y[q]
        adjust(p, u, -1)
        adjust(q, v, -1)
        Y[p], Y[q] = (v, u)
        adjust(p, v, 1)
        adjust(q, u, 1)
    blocks = defaultdict(list)
    byshape = defaultdict(list)
    for p in slots:
        blocks[sh[p]].append(p)
        byshape[sh[p], ft[p]].append(p)
    for _ in range(7):
        pending = [p for p in slots if bad(p)]
        if not pending:
            break
        rng.shuffle(pending)
        for p in pending:
            if not bad(p):
                continue
            sample = blocks[sh[p]]
            pool0 = byshape[sh[p], ft[p]]
            for opts in (rng.sample(pool0, min(28, len(pool0))), rng.sample(sample, min(120, len(sample))), sample):
                best = None
                for q in opts:
                    d = gain(p, q)
                    if d is not None and (best is None or d < best[0]):
                        best = (d, q)
                    if best and best[0] <= -2:
                        break
                if best:
                    exchange(p, best[1])
                    break
    left = [p for p in slots if bad(p)]
    if left:
        return (g, '交換後の違反', len(left))
    for _ in range(3):
        rng.shuffle(slots)
        for p in slots:
            w = Y[p]
            if around[w][ctx[p][0]] < 2 and tails[w][ctx[p][1]] < 2 and (roots[w][rt[p]] < 2):
                continue
            best = (0, None)
            for _ in range(28):
                q = rng.choice(blocks[sh[p]])
                d = gain(p, q)
                if d is not None and d < best[0]:
                    best = (d, q)
            if best[1] != None:
                exchange(p, best[1])
    assert not any((bad(p) for p in slots))
    return None


# 早口と囁きは追加分を別に割り当ててから統合する。
Q = (3, 1, 2, 2, 1)
NUM = (1000, 300, 700, 667, 358)

def optimize(data, adj, last, head, end, short, tiny):
    R = range(len(data))
    W = range(513)
    rows = []
    cols = []
    lb = []
    ub = []

    def cons(where, l, h):
        v = list(where)
        rows.extend([len(lb)] * len(v))
        cols.extend(v)
        lb.append(l)
        ub.append(h)

    def j(k, i):
        return k * len(data) + i
    for i in R:
        cons((j(k, i) for k in range(5)), 0, 1)
    for w in W:
        cons((j(k, i) for i in last[w] for k in range(5)), 0, len(last[w]) - 1)
    for k, (q, n) in enumerate(zip(Q, NUM)):
        cons((j(k, i) for i in R), n, n)
        for u in W:
            cons((j(k, i) for i in adj[u]), q, q)
        for cat in (head, end, short, tiny):
            c = len(cat) * n / len(data)
            cons((j(k, i) for i in cat), int(c), int(c) + 1)
    size = 5 * len(data)
    A = coo_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(lb), size)).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected.*')
        r = milp(np.zeros(size), integrality=1,
                   bounds=Bounds(0, 1), constraints=LinearConstraint(A, lb, ub),
                   options={'threads': 1, 'time_limit': 22, 'random_seed': 11})
    print(r.message, flush=True)
    if r.x is None:
        raise RuntimeError(r.status)
    X = r.x.round().reshape(5, len(data)).astype(int)
    assert max(abs(r.x - X.ravel())) < 1e-05 and np.all(X.sum(axis=0) <= 1)
    return (np.arange(1, 6) @ X).tolist()


def stop(e):
    return e if e[-1] in '?？。…!！' else e + '。'

def emit(e, words):
    pieces = slot.split(e)
    assert len(words) == len(pieces) // 2
    ranges = []
    t = pieces[0]
    for j, w in enumerate(words):
        ranges.append([len(t), len(t) + len(w)])
        t += w + pieces[j * 2 + 2]
    for (b, f), w in zip(ranges, words):
        assert t[b:f] == w
    return (t, ranges)


def render(spec):
    templates, raw, items = catalog(spec)
    counts, maximum = plan(templates, 1, 2)
    check(counts is not None, "型の配分が成立しません")
    counts, peak = plan(templates, 1, 2, "near", force=maximum-1)
    check(counts is not None, "直後の反復を抑える配分が成立しません")
    for seed in (1729, 2718, 42, 25):
        pairs, reason = allocate(templates, counts, 1, 2, seed, peak)
        if pairs is not None:
            break
    else:
        raise ValueError(reason)

    adj, last = defaultdict(list), defaultdict(list)
    head, end, small, tiny = [], [], [], []
    rows = []
    seen = set(spec.get("excluded_text", []))
    heard = set(spec.get("excluded_kana", []))
    for i, (j, ids) in enumerate(pairs):
        tpl = templates[j]
        for u in ids:
            adj[u].append(i)
        if tpl.pos[0] == "頭":
            head.append(i)
        if tpl.pos[-1] == "末":
            end.append(i)
            last[ids[-1]].append(i)
        if short(tpl, 8):
            small.append(i)
        if short(tpl, 3):
            tiny.append(i)
        form = stop(raw[j])
        text, spans = emit(label(form, spec), [labels[u] for u in ids])
        tts, _ = emit(form, [items[u]["kana"] for u in ids])
        check(text == label(emit(form, [labels[u] for u in ids])[0], spec), "表記変換が用語に干渉")
        check(not re.search(r"[{}[\]|]", text+tts), "未展開の記号")
        check(re.fullmatch("[一-鿿ぁ-んァ-ヿ！？!?,。…、ー々]+", tts), "合成文に対象外の文字があります")
        key = kana(norm(tts))
        check(norm(text) not in seen and key not in heard, "文または読みが重複しました")
        seen.add(norm(text))
        heard.add(key)
        rows.append(dict(id=f"nb_{i+1:05d}", row=i+1, root=tpl.i, branch=tpl.b, purpose=tpl.act,
                         term_ids=[u+1 for u in ids], text=text, tts=tts, text_spans=spans))
    check(len(rows) == 10082 and all(len({rows[i]["root"] for i in adj[u]}) == 32
          and len(last[u]) >= 2 for u in range(513)), "用語配分が不正です")
    result = optimize(rows, adj, last, head, end, small, tiny)
    names = ("normal", "fast", "double_fast", "whisper", "fast", "whisper")
    for row, value in zip(rows, result, strict=True):
        row["style"] = names[value]
    for ids in adj.values():
        check(Counter(rows[i]["style"] for i in ids) ==
              dict(normal=23, fast=5, double_fast=1, whisper=3), "話法別の回数が不正です")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lexicon", type=Path)
    parser.add_argument("templates", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check(__debug__, "最適化オプションを外してください")
    spec = json.loads(args.templates.read_bytes())
    spec["terms"] = json.loads(args.lexicon.read_bytes())["terms"]
    data = render(spec)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in data:
            print(json.dumps(row, ensure_ascii=False), file=stream)
