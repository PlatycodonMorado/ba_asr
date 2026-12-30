"""5 / 6　ビーム幅3、強さ5で日本語音声を認識する。環境と base は train.py と共通。
checkpoint は学習済みの step-600.pt。manifest は各行に id と audio を持つ
UTF-8 の JSON。audio は目録からの相対パス。16 kHz、モノラル、30秒以内。
lexicon の terms の各要素に surface と kana を指定する。加点には全語を使う。
common_readings は一般語と重なる読みの配列。別途決めた一般語の読みと開発用の
非用語形態素の読みを含める。評価対象の正解文からは作らない。
入力順を復元して新規の output に id、text、limit_without_eos を1行ずつ保存。
最後の項目が true なら終端記号が出る前に長さの上限に達した。次は score.py を使う。
"""
import argparse
import json
from pathlib import Path
import unicodedata
from collections import defaultdict, OrderedDict
from functools import lru_cache

import train
from train import check
from score import canonical


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def kana(text):
    return "".join(chr(ord(c)+96) if "ぁ" <= c <= "ゖ" else c for c in normalized(text))


def factors(spec):
    common = {canonical(kana(s)) for s in spec["common_readings"]}
    result = {}
    for entry in spec["terms"]:
        word = entry["surface"]
        sound = canonical(kana(entry["kana"]))
        check(sound and normalized(word) and word not in result, "空または重複した用語")
        short = min(len(normalized(word)), len(sound)) <= 2
        result[word] = (0.25 if short else 1.) * (0.5 if sound in common else 1.)
    check(result, "加点用の用語が空です")
    return result


class Trie:
    """左から最長一致。確定報酬 + 未確定部分の見込みの差を返す。"""
    def __init__(self, weights):
        self.children = defaultdict(set)
        self.ends = {}
        self.partial = defaultdict(float)
        for word, weight in weights.items():
            raw = word.encode()
            if not raw or weight <= 0:
                raise ValueError("空語または重みが不正")
            self.ends[raw] = weight
            length = 0
            for i, c in enumerate(raw):
                prefix = raw[:i]
                self.children[prefix].add(c)
                if i and c & 192 != 128:
                    length += 1
                # 未完成のUTF-8文字だけでは一切加点しない
                self.partial[prefix] = max(self.partial[prefix], weight * length / len(word))

    @lru_cache(32768)
    def _consume(self, raw, flush):
        paid = 0.
        while raw:
            if not flush and raw in self.children:
                break
            # 完成済みの最長語があればその分を確定。残りは再び先頭から。
            n = len(raw)
            while n and raw[:n] not in self.ends:
                n -= 1
            if n:
                paid += self.ends[raw[:n]]
            raw = raw[n or 1:]
        return raw, paid

    def closing(self, state):
        return self._consume(state, True)[1]

    def potential(self, state):
        return max(self.closing(state), self.partial.get(state, 0.))

    def step(self, state, piece, last=False):
        # None は EOS を含む制御トークン。仮点は文末に残さない。
        if piece == b"" and not last:
            return state, 0.
        nxt, paid = self._consume(state + (piece or b""), piece is None or last)
        return nxt, paid + self.potential(nxt) - self.potential(state)

    def relevant(self, state):
        # これ以外の先頭バイトなら、保留分を精算した後は root 行と同じ。
        return set().union(*(self.children.get(state[i:], ()) for i in range(len(state))))


class Rows:
    """到達した状態だけをキャッシュ。語数×語彙数のGPU常駐を避ける。"""
    def __init__(self, trie, pieces):
        self.trie, self.pieces = trie, pieces
        self.groups = defaultdict(list)
        self.empty = []
        for i, b in enumerate(pieces):
            if b:
                self.groups[b[0]].append(i)
            elif b == b"":
                self.empty.append(i)
        self.root = {end: [trie.step(b"", b, end)[1] for b in pieces] for end in (False, True)}
        self.cache = OrderedDict()

    def changes(self, state, end):
        offset = self.trie.closing(state) - self.trie.potential(state)
        ids, values = [], []
        # 空文字には先頭バイトがない。通常の不一致用の一律精算を打ち消す。
        if not end:
            ids.extend(self.empty)
            values.extend([0.] * len(self.empty))
        for c in self.trie.relevant(state):
            for i in self.groups[c]:
                ids.append(i)
                values.append(self.trie.step(state, self.pieces[i], end)[1])
        return offset, ids, values

    def tensor(self, state, end, scores):
        import torch
        key = state, end, scores.device, scores.dtype
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if state:
            offset, ids, values = self.changes(state, end)
            row = self.tensor(b"", end, scores) + offset
            if ids:
                row[torch.tensor(ids, device=row.device)] = scores.new_tensor(values)
        else:
            row = scores.new_tensor(self.root[end])
        self.cache[key] = row
        if len(self.cache) > 256:
            self.cache.popitem(last=False)
        return row


class Bias:
    def __init__(self, rows, strength, limit):
        self.rows, self.strength, self.limit = rows, strength, limit
        self.previous = {}
        self.start = None
        self.steps = 0

    def states(self, sequences):
        # 並び替えと枝分かれの後も、行番号でなく親のID列で参照する。
        current = {}
        result = []
        for seq in sequences:
            key = tuple(seq)
            if key[:-1] in self.previous:
                state, start = self.previous[key[:-1]], len(key)-1
            else:
                state, start = b"", 0
            for token in key[start:]:
                state, _ = self.rows.trie.step(state, self.rows.pieces[token])
            result.append(state)
            current[key] = state
        self.previous = current
        return result

    def __call__(self, input_ids, scores):
        import torch
        self.steps += 1
        if not self.strength:
            return scores
        if self.start is None:
            self.start = input_ids.shape[1]
        end = input_ids.shape[1] - self.start + 1 >= self.limit
        states = self.states(input_ids[:, self.start:].tolist())
        bonus = torch.stack([self.rows.tensor(s, end, scores) for s in states])
        return scores + bonus * self.strength


def bias_rows(tok, weights):

    special = {t.content for t in tok.added_tokens_decoder.values()}
    out = []
    for t in tok.convert_ids_to_tokens(list(range(len(tok)))):
        if t in special:
            out.append(None)
        elif len(t) == 6 and t.startswith("<0x"):
            out.append(bytes([int(t[3:5], 16)]))
        else:
            out.append(t.replace("\u2581", " ").encode())
    check(all(p is None or p for p in out), "トークンの表が想定と違います")
    for w in weights:
        ids = tok.encode(w, add_special_tokens=False)
        check(b"".join(out[i] for i in ids).decode() in (w, " " + w), "用語をトークンに分けられません")
    return Rows(Trie(weights), out)


class Biased:

    def __init__(self, model, rows, strength):
        self.model, self.rows, self.strength = model, rows, strength

    def __getattr__(self, name):
        return getattr(self.model, name)

    def generate(self, **kw):
        check(kw.get("num_beams") == 3 and "logits_processor" not in kw, "認識の設定が想定と違います")
        b = Bias(self.rows, self.strength, 512)

        def add(ids, scores):
            check(scores.shape[1] == len(self.rows.pieces), "語彙の数が違います")
            if b.start is None:
                b.start = ids.shape[1]
                b.limit = 512 - b.start
            return b(ids, scores)
        out = self.model.generate(**kw, logits_processor=[add])
        check(b.steps > 0, "contextual biasing が動いていません")
        return out


def limit_without_eos(tokens, prompt_width, config):
    # generate returns the prompt and continuation per chunk, padded to a common width.
    if tokens.shape[-1] < config.max_length:
        return False
    eos = config.eos_token_id
    ends = {eos} if isinstance(eos, int) else set(eos)
    return any(ends.isdisjoint(seq[prompt_width:]) for seq in tokens.tolist())


def transcribe(processor, model, wav, mode, beam):
    inputs = processor.apply_transcription_request(
        wav, language="ja", transcript_mode=mode
    ).to(model.device, dtype=model.dtype)
    options = {} if beam == 1 else {"num_beams": beam}
    tokens = model.generate(**inputs, **options)
    limited = limit_without_eos(tokens, inputs["decoder_input_ids"].shape[-1], model.generation_config)
    results = processor.decode(tokens, skip_special_tokens=True,
                               audio_chunk_index=inputs["audio_chunk_index"])
    check(len(results) == 1 and isinstance(results[0], str), "認識出力の形が不正")
    return results[0], limited


def decode_batch(p,model,audios,mode):
    if len(audios)==1:
        return [transcribe(p,model,audios[0],mode,3)]
    x=p.apply_transcription_request(audios,language="ja",transcript_mode=mode).to(model.device,dtype=model.dtype)
    idx=x["audio_chunk_index"]
    check(list(map(tuple,idx))==[(i,None) for i in range(len(audios))],"複数本の区分違い")
    y=model.generate(**x,num_beams=3)
    text=p.decode(y,skip_special_tokens=True,audio_chunk_index=idx)
    check(len(text)==len(audios)==len(y) and all(isinstance(v,str) for v in text),"認識件数違い")
    return [(s,limit_without_eos(y[i:i+1],x["decoder_input_ids"].shape[-1],model.generation_config))
            for i,s in enumerate(text)]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "checkpoint", "lexicon", "manifest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    clips = train.manifest(args.manifest)
    p = train.processor(args.base)
    weights = factors(json.loads(args.lexicon.read_bytes()))
    rows = bias_rows(p.tokenizer, weights)
    model = train.load_base(args.base)
    params = train.inject(model)
    model.requires_grad_(False).eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    train.adapt(state["params"], params)
    del state
    config = model.generation_config
    check(config.max_length == 512 and config.max_new_tokens is None
          and not config.do_sample and config.eos_token_id in (3, [3]), "生成条件を確認してください")
    decoder = Biased(model, rows, 5.)
    order = sorted(range(len(clips)), key=lambda i: clips[i]["frames"])
    results = [None] * len(order)
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            ids = order[start:start + 16]
            audio = [train.wave(clips[i]) for i in ids]
            batch = decode_batch(p, decoder, audio, "verbatim")
            for i, (text, limited) in zip(ids, batch, strict=True):
                results[i] = dict(id=clips[i]["id"], text=text, limit_without_eos=limited)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in results:
            print(json.dumps(row, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
