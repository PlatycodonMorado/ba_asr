"""6 / 6　文字誤り率、読みの再現率・適合率、表記一致と誤検出を主条件で集計する。
参照環境は Python 3.11.14、numpy、pyopenjtalk 0.4.1 と辞書 open_jtalk_dic_utf_8-1.11。
reference と prediction は各行に id と text を持つ UTF-8 の JSON。全 id の一致が必要。
lexicon は terms の各要素に surface、reading、kana を持つ JSON。score が false の語を除く。
以下の項目は辞書に応じて指定する。辞書、規則、形態素解析の環境が変わると結果も変わる。
  replacements は from と to を持つ置換規則の配列。文字誤り率の正規化に順次適用。
  aliases は from（正規化済み別表記）、to（登録語）、written（表記一致扱い）の配列。
  ordinary は内部の部分一致を数えない正規化済み一般語の配列。
  special は記号を含む別表記から登録語、spoken は読みの別形から登録語への対応。
出力は全件の合計と百分率。検出がないときの適合率は null。
"""
import argparse
import json
import unicodedata
import re
from pathlib import Path
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

from train import check

MODES = ("主条件",)
SURFACE = {}
PREPARED = {}
LATIN = re.compile("[a-z0-9]")
KATA = re.compile("[ァ-ヺー]")
PHONES = re.compile("[ァ-ヺー]+")


def base(t):
    return unicodedata.normalize("NFKC", t).lower()

def symbol(c):
    return unicodedata.category(c)[0] in "PSZC"

def flat(s):
    return "".join(c for c in base(s) if not symbol(c))

def kata(s):
    return "".join(chr(ord(c)+96) if "ぁ" <= c <= "ゖ" else c for c in s)

def overlap(x, y):
    return x[0] < x[1] and y[0] < y[1] and x[0] < y[1] and y[0] < x[1]

def positions(t, s):
    if not s:
        return
    i = t.find(s)
    while i >= 0:
        yield i, i+len(s)
        i = t.find(s, i+1)

class Span(NamedTuple):
    a: int
    b: int
    k: str
    written: bool = True
    ask: bool = False


LONG = re.compile("[エェケゲセゼテデネヘベペメレヱヶ]イ|"
                  "[オォコゴソゾトドノホボポモヨョロヲウゥクグスズツヅヌフブプムユュルヴ]ウ")

def canonical(y):
    # 長さは保存。オウ・ウウが重なるときは左の組だけを変換する。
    return LONG.sub(lambda m: m[0][0]+"ー",y)

def variants(y):
    forms = [""]
    for c,n in zip(y,canonical(y)):
        forms = [p+v for p in forms for v in ((c,n) if c!=n else (c,))]
    return forms


def configure(spec):
    global SPECIAL, ORD, replacements
    replacements = spec.get("replacements", [])
    ORD = spec.get("ordinary", [])
    SPECIAL = {}
    SURFACE.clear()
    PREPARED.clear()
    items = {}
    for item in spec["terms"]:
        if not item.get("score", True):
            continue
        surface = item["surface"]
        key = norm(surface)
        check(key and key not in items, "正規化後の用語が重複または空です")
        items[key] = item
        SURFACE[flat(surface)] = (key, True)
        if any(map(symbol, base(surface))):
            SPECIAL[base(surface)] = key
        y = kata(flat(item["kana"]))
        check(PHONES.fullmatch(y), "カナの指定が不正です")
        PREPARED[key] = y
    check(items, "採点対象が空です")
    for k in items:
        SURFACE.setdefault(k, (k, True))
    for rule in spec.get("aliases", []):
        a, b = rule["from"], rule["to"]
        check(a and norm(b) in items, "別表記の対応が不正です")
        SURFACE[a] = (norm(b), rule.get("written", False))
        tail = 0
        while tail < min(len(a), len(b)) and a[-tail-1] == b[-tail-1]:
            tail += 1
        if tail and re.fullmatch("[ァ-ヶ]+", a[:-tail]):
            prefix = "".join(chr(ord(c)-96) for c in a[:-tail])
            SURFACE.setdefault(prefix+a[-tail:], (norm(b), False))
    for key, item in items.items():
        SURFACE.setdefault(flat(item["reading"]), (key, False))
    for a, b in spec.get("special", {}).items():
        check(norm(b) in items and flat(a), "記号付き表記の指定が不正です")
        SPECIAL[base(a)] = norm(b)
    for a, b in spec.get("spoken", {}).items():
        check(norm(b) in items and flat(a), "読みの別形が不正です")
        SURFACE[flat(a)] = (norm(b), False)
    for key, y in PREPARED.items():
        for spelling in variants(y):
            SURFACE.setdefault(spelling, (key, False))


def norm(text):
    text = flat(text)
    for rule in replacements:
        text = text.replace(rule["from"], rule["to"])
    return text


def edits(ref, hyp):
    """Levenshtein。最小経路が同点なら末尾から一致/置換、脱落、挿入の順。"""
    prev = list(range(len(hyp)+1))
    path = [None]
    for i, a in enumerate(ref, 1):
        cur = [i]
        moves = bytearray(len(prev))
        for j, b in enumerate(hyp, 1):
            diag, delete, insert = prev[j-1]+(a != b), prev[j]+1, cur[-1]+1
            best = min(diag, delete, insert)
            cur.append(best)
            moves[j] = 0 if best == diag else (1 if best == delete else 2)
        prev = cur
        path.append(moves)
    i, j = len(ref), len(hyp)
    s = ins = d = 0
    while i and j:
        move = path[i][j]
        if move == 0:
            s += ref[i-1] != hyp[j-1]
            i -= 1
            j -= 1
        elif move == 1:
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return s, ins+j, d+i


def longest(items):
    chosen = []
    for s in sorted(items, key=lambda z: (z.a-z.b, not z.written, z.a, z.k)):
        if not any(overlap(s, x) for x in chosen):
            chosen.append(s)
    return sorted(chosen)

@dataclass
class Text:
    raw: str

    def __post_init__(self):
        u = base(self.raw)
        self.cer = norm(u)
        self.t = flat(u)
        self.cut = set()
        self.special = {}
        j = 0
        for i, c in enumerate(u):
            if symbol(c):
                self.cut.add(j)
                continue
            for name, k in SPECIAL.items():
                if u.startswith(name, i):
                    self.special[j, j+len(flat(name))] = k
            j += 1
        self.kt = kata(self.t)
        self.ordinary = [z for w in ORD for z in positions(self.t, w) if not self.cross(z)]
        self.spans = self.extract()

    def cross(self, z):
        return any(z[0] < p < z[1] for p in self.cut)

    def blocked(self, z):
        a,b = z[:2]
        t = self.t
        return (any(l <= a and b <= r for l,r in self.ordinary)
                or (a > 0 and a not in self.cut and LATIN.fullmatch(t[a-1]) and LATIN.fullmatch(t[a]))
                or (b < len(t) and b not in self.cut and LATIN.fullmatch(t[b-1]) and LATIN.fullmatch(t[b])))


def align(x, y):
    """edits と同じ同点時の順序。脱落には認識側の文字を割り当てない。"""
    prev = list(range(len(y)+1))
    moves = []
    for i,c in enumerate(x,1):
        row = [i]
        move = bytearray(len(y)+1)
        for j,d in enumerate(y,1):
            diag, delete, ins = prev[j-1]+(c != d), prev[j]+1, row[-1]+1
            best = min(diag, delete, ins)
            row.append(best)
            move[j] = 0 if best == diag else 1 if best == delete else 2
        prev = row
        moves.append(move)
    i,j = len(x),len(y)
    at = [None]*i
    while i:
        m = moves[i-1][j] if j else 1
        if m != 1:
            j -= 1
        if m != 2:
            i -= 1
            at[i] = (j,j+(m == 0))
    return at, prev[-1]


def greedy(x,words):
    # 版2の検索。区切りで不採用になってもカーソルは進んでいる。
    cursor = 0
    out = []
    for word in words:
        a = x.t.find(word,cursor)
        if a < 0:
            out.append(None)
        else:
            cursor = a+len(word)
            out.append((a,cursor))
    return out

def optimal(x,words):
    """各形態素を丸ごと一致させるか、見送る。文字数最大、次に開始位置のずれの和最小。"""
    quick = greedy(x,words)
    if all(z is not None and not x.cross(z) for z in quick):
        return quick
    # dp[j] は原文[:j]と処理済みの形態素での最良値と、選んだ組の逆順リスト。
    dp = [(0,0,None)]*(len(x.t)+1)
    expected = 0
    for i,w in enumerate(words):
        row = dp.copy()
        for a,b in positions(x.t,w):
            if x.cross((a,b)):
                continue
            size,offset,link = dp[a]
            score = (size+len(w),offset-abs(a-expected))
            if score>row[b][:2]:
                row[b] = (*score,(i,(a,b),link))
        for b in range(1,len(row)):
            if row[b-1][:2]>=row[b][:2]:
                row[b] = row[b-1]
        dp = row
        expected += len(w)
    out = [None]*len(words)
    link = dp[-1][2]
    while link is not None:
        i,z,link = link
        out[i] = z
    return out


class Sentence(Text):
    forms = SURFACE
    def extract(self):
        hits = [Span(*z,k) for z,k in self.special.items() if not self.blocked(z)]
        for s,(key,written) in self.forms.items():
            if s in self.t:
                for z in positions(self.t,s):
                    if not self.cross(z) and not self.blocked(z):
                        hits.append(Span(*z,key,written))
        return longest(hits)


def connected(x,z):
    return [i for i in z[:2] if 0<i<len(x.t) and i not in x.cut
            and KATA.fullmatch(x.t[i-1]) and KATA.fullmatch(x.t[i])]

def segment(x,engine):
    """NJDの表記を文全体で元の位置に戻す。数字の展開等で対応不能な部分は推定しない。"""
    edges = {}
    lost = 0
    bounds = {0,len(x.t)} | x.cut
    if not x.t or (sum(s.b-s.a for s in x.spans)==len(x.t)
                   and not any(connected(x,s) for s in x.spans)):
        return edges,bounds,lost
    nodes = [(w,node) for node in engine.run_frontend(x.raw) if (w:=flat(node["string"]))]
    places = optimal(x,[w for w,node in nodes])
    for (_,node),z in zip(nodes,places,strict=True):
        if z is None:
            lost += 1
            continue
        a,b = z
        bounds.update((a,b))
        if any(overlap((a,b),t) for t in x.spans):
            continue  # 語境界だけを使う。登録用語の発音を上書きしない。
        sound = node.get("pron","")
        if PHONES.fullmatch(sound):
            edges[a] = b,sound
    return edges,bounds,lost

class Analyzer:
    def __init__(self,engine):
        self.engine = engine
        self.lex = PREPARED

    @lru_cache(maxsize=16384)
    def parse(self,raw):
        x = Sentence(raw)
        nodes, bounds, lost = segment(x,self.engine)
        spans = {s.a:s for s in x.spans}
        eligible = {}
        for mode in MODES:
            def allowed(s):
                if s.b<len(x.t) and s.b not in x.cut and x.t[s.b]=="ー":
                    return False
                joins = connected(x,s)
                return all(i in bounds for i in joins)
            eligible[mode] = tuple(s for s in x.spans if allowed(s))
        # 読みの各区間に元の文字範囲を付ける。形態素の途中で用語が
        # 始まるときは、その形態素を無理に一つの読みへ展開しない。
        i,j = 0,0
        fallback = 0
        sound = []
        forward,back = {0:0},{0:0}
        while i<len(x.t):
            if i in spans:
                s = spans[i]
                end,y = s.b,self.lex[s.k]
            elif i in nodes:
                end,y = nodes[i]
            else:
                end,y = i+1,kata(x.t[i])
                fallback += 1
            sound.append(y)
            i,j = end,j+len(y)
            forward[i],back[j] = j,i
        # 一般語は形態素や代用文字をまたぐセ＋イも統一する。
        # 用語境界・句読点を越えて隣の発音は変えない。
        text = "".join(sound)
        stops = {0,j} | {forward[p] for p in x.cut if p in forward}
        for t in x.spans:
            stops.update((forward[t.a],forward[t.b]))
        cuts = sorted(stops)
        text = "".join(canonical(text[a:b]) for a,b in zip(cuts,cuts[1:]))
        return Parsed(x,text,bounds,forward,back,eligible,lost,fallback)

@dataclass
class Parsed:
    x: Sentence
    sound: str
    bounds: set
    forward: dict
    back: dict
    eligible: dict
    lost: int
    fallback: int

class Outcome(NamedTuple):
    hits: dict   # 正解の用語範囲 -> (認識範囲, 表記一致)
    extras: tuple
    counts: Counter

def locate(at, ref, hyp, s):
    i,j = ref.forward[s.a],ref.forward[s.b]
    a = at[i][0]
    b = a+j-i
    if a not in hyp.back or b not in hyp.back or ref.sound[i:j]!=hyp.sound[a:b]:
        return None
    if any(at[p]!=(a+p-i,a+p-i+1) for p in range(i,j)):
        return None
    return hyp.back[a],hyp.back[b]

def admit(hyp,r,z,terms,mode):
    """None は不一致、False は読みのみ、True は書き方も一致。経路と採点で共用。"""
    if z is None or hyp.x.blocked(z):
        return None
    b = z[1]
    if b<len(hyp.x.t) and b not in hyp.x.cut and hyp.x.t[b]=="ー":
        return None
    s = terms.get(z)
    if s is not None:
        return s.written and s.k==r.k
    if any(overlap(z,t) for t in hyp.x.spans):
        return None
    if hyp.x.cross(z) or not set(z)<=hyp.bounds:
        return None
    return False

def term_alignment(ref,hyp,refs,at=None):
    """最小編集距離、読み一致数最大、書き方一致数最大の順。"""
    x,y = ref.sound,hyp.sound
    if at is None:
        at,_ = align(x,y)
    terms = {t[:2]:t for t in hyp.eligible[MODES[0]]}
    radix = len(refs)+1
    blocks = {}
    retry = False
    for s in refs:
        a,b = ref.forward[s.a],ref.forward[s.b]
        current = admit(hyp,s,locate(at,ref,hyp,s),terms,MODES[0])
        for i,j in positions(y,x[a:b]):
            if i not in hyp.back or j not in hyp.back:
                continue
            z = hyp.back[i],hyp.back[j]
            w = admit(hyp,s,z,terms,MODES[0])
            if w is None:
                continue
            blocks[b,j] = b-a,radix+int(w)
            if current is None or (w and not current):
                retry = True
    if not retry:
        return at
    at = at.copy()
    # 各用語は高々一度。全報酬の和は radix**2 未満。
    scale = radix**2
    d = [[j*scale for j in range(len(y)+1)]]
    for i,c in enumerate(x,1):
        p,row = d[-1],[scale*i]
        for j,t in enumerate(y,1):
            v = min(p[j-1]+scale*(c!=t),p[j]+scale,row[-1]+scale)
            size,reward = blocks.get((i,j),(0,0))
            row.append(min(v,d[i-size][j-size]-reward) if size else v)
        d.append(row)
    i,j = len(x),len(y)
    while i:
        size,reward = blocks.get((i,j),(0,0))
        if size and d[i][j]==d[i-size][j-size]-reward:
            for _ in range(size):
                i,j = i-1,j-1
                at[i] = j,j+1
        elif j and d[i][j]==d[i-1][j-1]+scale*(x[i-1]!=y[j-1]):
            i,j = i-1,j-1
            at[i] = j,j+1
        elif d[i][j]==d[i-1][j]+scale:
            i -= 1
            at[i] = j,j
        else:
            j -= 1
    return at

def evaluate(ref,hyp,modes=MODES):
    refs = ref.eligible[MODES[0]]
    sub,ins,delete = edits(ref.x.cer,hyp.x.cer)
    common = Counter(総数=len(refs),文字=len(ref.x.cer),置換=sub,挿入=ins,脱落=delete,誤り=sub+ins+delete)
    common.update(正解位置不明=ref.lost,認識位置不明=hyp.lost,
                  正解代用文字=ref.fallback,認識代用文字=hyp.fallback)
    plain = align(ref.sound,hyp.sound)[0] if refs else []
    at = term_alignment(ref,hyp,refs,plain) if refs else []
    pairs = [(r,locate(at,ref,hyp,r)) for r in refs]
    results = {}
    for mode in modes:
        terms = {s[:2]:s for s in hyp.eligible[mode]}
        hits = {}
        prev = 0
        for r,z in pairs:
            written = admit(hyp,r,z,terms,mode)
            if written is None:
                continue
            check(prev<=z[0]<z[1],"用語の対応が逆順または重複")
            prev = z[1]
            hits[r] = (z,written)
        used = {z for z,_ in hits.values()}
        extras = tuple(s for z,s in terms.items() if z not in used)
        c = common.copy()
        c.update(読み=len(hits),書き方=sum(ok for _,ok in hits.values()),
                 誤検出=len(extras),検出漏れ=len(refs)-len(hits))
        results[mode] = Outcome(hits,extras,c)
    return results


def texts(path):
    values = {}
    for line in path.read_text("utf-8-sig").splitlines():
        row = json.loads(line)
        key = row["id"]
        check(isinstance(key, str) and key and key not in values, "id が空または重複")
        check(isinstance(row["text"], str), "本文が文字列ではありません")
        values[key] = row["text"]
    return values


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("lexicon", "reference", "prediction"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    configure(json.loads(args.lexicon.read_bytes()))
    refs, hyps = texts(args.reference), texts(args.prediction)
    check(refs and refs.keys() == hyps.keys(), "正解と認識の id 集合が一致しません")
    import os
    import pyopenjtalk
    folder = Path(os.fsdecode(pyopenjtalk.OPEN_JTALK_DICT_DIR))
    check(all((folder / name).is_file() for name in ("sys.dic", "unk.dic", "matrix.bin", "char.bin")),
          "Open JTalk 辞書を先に用意してください")

    analyzer = Analyzer(pyopenjtalk)
    c = Counter()
    for key in refs:
        ref, hyp = analyzer.parse(refs[key]), analyzer.parse(hyps[key])
        c.update(evaluate(ref, hyp)[MODES[0]].counts)
    check(c["文字"] and c["総数"], "正解に文字または用語がありません")
    check(c["総数"] == c["読み"] + c["検出漏れ"], "件数が一致しません")
    found = c["読み"] + c["誤検出"]
    c["文字誤り率(%)"] = 100 * c["誤り"] / c["文字"]
    c["再現率(%)"] = 100 * c["読み"] / c["総数"]
    c["適合率(%)"] = 100 * c["読み"] / found if found else None
    print(json.dumps(c, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
