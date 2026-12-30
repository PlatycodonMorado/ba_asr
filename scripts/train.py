"""4 / 6　Cohere Transcribe 2（2B）の追加学習。base はローカルのモデルディレクトリ。
条件10は合成と FLEURS を混合、条件19は合成で両側、FLEURS でエンコーダーだけを更新。
synthetic は quality.py の selected.jsonl（10082件）、fleurs は FLEURS 日本語 train
の目録（1589件）。各行に id（重複しない文字列）、audio（目録からの相対パス）、
text（正解文）を持つ UTF-8 の JSON。音声は16 kHz、モノラル、30秒以内。
入力順は乱数による並べ替え前の順に揃える。16本ずつ、最長が14秒を超える場合は
8本ずつに分け、正解トークン数で重み付けする。学習率は各側の総更新数から決める。
新規の output に50更新ごとと最終時点のアダプタを保存。認識には step-600.pt を使う。
学習・認識の参照環境は Python 3.11.14、torch と torchaudio 2.11.0（CUDA 13.0）、
transformers 5.27.1、peft 0.19.1、accelerate 1.16.0、numpy 2.4.6、
soundfile 0.14.0、soxr 1.2.0、tokenizers 0.23.3、safetensors 0.8.0。
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import unicodedata

import numpy as np

SIDES = ("encoder", "decoder")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def manifest(path, training=False):
    import soundfile as sf

    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"]
            check(isinstance(key, str) and key and key not in seen, "id が空または重複")
            seen.add(key)
            row["file"] = path.parent / row["audio"]
            info = sf.info(row["file"])
            check(info.samplerate == 16000 and info.channels == 1
                  and 0 < info.frames <= 480000, "音声は16 kHz・モノラル・30秒以内")
            row["frames"] = info.frames
            if training:
                check(row["text"].strip(), "学習文が空です")
            rows.append(row)
    check(rows, "入力が空です")
    return rows


def wave(row):
    import soundfile as sf

    data, rate = sf.read(row["file"], dtype="float32")
    check(rate == 16000 and data.shape == (row["frames"],), "音声の形式が不正です")
    return data


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def processor(base):
    from transformers import AutoProcessor
    p = AutoProcessor.from_pretrained(str(base), local_files_only=True)
    if hasattr(p.feature_extractor, "dither"):
        p.feature_extractor.dither = 0.0
    return p


def roundtrip_text(text):
    # U+FF5E has combining class 0. Only normalize the spans around it.
    return "\uff5e".join(unicodedata.normalize("NFKC",s) for s in text.split("\uff5e"))


def labels(p, prompt, ids, y, text):
    eos, pad = p.tokenizer.eos_token_id, p.tokenizer.pad_token_id
    start = len(prompt)-1
    check(ids[:len(prompt)] == prompt and y[:start] == [-100]*start and
          y.count(eos) == 1, "指示またはEOS違い")
    end = y.index(eos)+1
    tokens = y[start:end]
    check(len(tokens)>1 and min(tokens)>=0 and end<=448 and all(v==-100 for v in y[end:])
          and ids[len(prompt):end] == tokens[:-1] and
          ids[end:] == ([eos]+[pad]*len(ids))[:len(ids)-end], "正解列の位置・長さ違い")
    decoded = p.tokenizer.decode(tokens, skip_special_tokens=True,
                                 clean_up_tokenization_spaces=False)
    check(decoded == roundtrip_text(text), "正解の往復不一致")
    return (end, len(tokens), digest(tokens))


def audit(p, train, valid):
    import numpy as np
    dummy = np.zeros(4000, dtype="float32")
    prompt = p.apply_transcription_request(dummy, language="ja",
                                            transcript_mode="verbatim")["decoder_input_ids"][0].tolist()
    for split in (train,valid):
        for i in range(0,len(split),32):
            batch(p,prompt,split[i:i+32],dummy)
    return prompt


def spread(counts):
    total = sum(counts.values())
    used = dict.fromkeys(counts,0)
    for pos in range(1,total+1):
        k = max((k for k in counts if used[k]<counts[k]),
                key=lambda k:pos*counts[k]-used[k]*total)
        used[k]+=1
        yield k


def mixed(counts,pools):
    # Round the tail first. Full batches differ by at most one per source.
    queues = {}
    for k in sorted(counts):
        data = list(pools[k])
        if k!="synthetic":
            random.Random(42).shuffle(data)
        queues[k] = data[:counts[k]]
    total = sum(counts.values())
    full,tail = divmod(total,16)
    last = {k:counts[k]*tail//total for k in queues}
    for k in sorted(queues,key=lambda k:-(counts[k]*tail%total))[:tail-sum(last.values())]:
        last[k]+=1
    batches = []
    streams = {k:iter(v) for k,v in queues.items()}
    if full:
        base = {k:(counts[k]-last[k])//full for k in queues}
        extra = {k:(counts[k]-last[k])%full for k in queues}
        slots = 16-sum(base.values())
        # With three pools two extras mean a single omitted pool each time.
        omit = slots==2
        which = spread({k:full-v for k,v in extra.items()} if omit else extra)
        for _ in range(full):
            chosen = next(which,None)
            alloc = {k:v+int((chosen==k)!=omit) for k,v in base.items()}
            batches.append([next(streams[k]) for k in spread(alloc)])
    if tail:
        batches.append([next(streams[k]) for k in spread(last)])
    check(sum(map(len,batches))==total and all(len(b)==16 for b in batches[:full]),"混合件数違い")
    return batches


def routes(cfg):
    """Each step has one batch source and one or two active optimizers."""
    sizes = {s:(sum(cfg[s].values())+15)//16 for s in SIDES if cfg[s]}
    if cfg["mode"]=="joint":
        return [("encoder",SIDES)]*sizes["encoder"]
    return [(s,SIDES if cfg.get("joint_on")==s else (s,)) for s in spread(sizes)]


def schedule(cfg,pools):
    steps = routes(cfg)
    streams = {s:iter(mixed(cfg[s],pools)) for s in dict.fromkeys(s for s,_ in steps)}
    return [(active,next(streams[s])) for s,active in steps]


def batch(p, prompt, rows, dummy=None):
    from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import make_audio_chat_template_content
    chats = [[dict(role="user", content=[
        make_audio_chat_template_content(wave(r) if dummy is None else dummy),
        dict(type="text", language="ja", transcript_mode="verbatim")]),
        dict(role="assistant", content=r["text"])] for r in rows]
    b = p.apply_chat_template(chats, tokenize=True, return_dict=True,
                              processor_kwargs={"output_labels":True})
    check(list(map(tuple,b["audio_chunk_index"])) == [(i,None) for i in range(len(rows))],
          "音声の分割または件数違い")
    for r, ids, y in zip(rows, b["decoder_input_ids"].tolist(), b["labels"].tolist(), strict=True):
        result = labels(p, prompt, ids, y, r["text"])
        if dummy is None:
            check(r["audit"] == result, "実音声処理時の正解列違い")
        else:
            r["audit"] = result
    return {k:b[k] for k in ("input_features","attention_mask","decoder_input_ids","labels")}


def plan(condition, synthetic, fleurs):
    # 合成音声は読み込み直後、公開音声は mixed 内で並べ替える。
    synthetic = list(synthetic)
    random.Random(42).shuffle(synthetic)
    pools = dict(synthetic=synthetic, fleurs=fleurs)
    counts = {k: len(v) for k, v in pools.items()}
    if condition == 10:
        cfg = dict(mode="joint", encoder=counts, decoder=counts)
    else:
        check(condition == 19, "条件は10または19")
        cfg = dict(mode="alternate", joint_on="decoder",
                   encoder={"fleurs": len(fleurs)}, decoder={"synthetic": len(synthetic)})
    return schedule(cfg, pools)


M0, M1, W0, W1 = 0xD2511F53, 0xCD9E8D57, 0x9E3779B9, 0xBB67AE85
MASK = np.uint64(0xFFFFFFFF)


def philox(seed, thread, count):
    """cuRAND's Philox4_32-10: 4 words for (subsequence=thread, block counter=count)."""
    c = [count.astype(np.uint64), np.zeros_like(thread, np.uint64), thread.astype(np.uint64),
         np.zeros_like(thread, np.uint64)]
    k0, k1 = seed & 0xFFFFFFFF, seed >> 32
    for _ in range(10):
        a, b = c[0] * np.uint64(M0), c[2] * np.uint64(M1)
        c = [(b >> np.uint64(32)) ^ c[1] ^ np.uint64(k0), b & MASK,
             (a >> np.uint64(32)) ^ c[3] ^ np.uint64(k1), a & MASK]
        k0, k1 = (k0 + W0) & 0xFFFFFFFF, (k1 + W1) & 0xFFFFFFFF
    return np.stack(c)


def uniform(seed, n, limit):
    threads = min((n + 255) // 256 * 256, limit)
    i = np.arange(n)
    thread, draw = i % threads, i // threads
    words = philox(seed, thread, draw // 4)[draw % 4, i].astype(np.uint32)
    return words.astype(np.float32) * np.float32(2.3283064e-10) + np.float32(2.3283064e-10 / 2)


A100 = 8 * 256 * 108


def kaiming(seed, shape, limit):
    """kaiming_uniform_(a=sqrt(5)) for a [rank, features] matrix."""
    bound = math.sqrt(3.0) * math.sqrt(2.0 / 6.0) / math.sqrt(shape[1])
    u = uniform(seed, shape[0] * shape[1], limit)
    return (u * np.float32(2 * bound) + np.float32(-bound)).reshape(shape)


def targets():
    names = []
    for section, count in (("encoder",48), ("decoder",8)):
        for i in range(count):
            prefix = f"model.{section}.layers.{i}."
            blocks = (["self_attn", "feed_forward1", "feed_forward2"] if section == "encoder"
                      else ["self_attn", "encoder_attn", "mlp"])
            for block in blocks:
                for proj in ("q k v o" if block.endswith("attn") else "gate up down").split():
                    names.append(prefix+block+"."+proj+"_proj")
    return names


def seed():
    import torch
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def lr(step,total):
    warm = math.ceil(total*.05)
    # Reach zero *after* the final optimizer step, so neither endpoint is dropped.
    scale = step/warm if step <= warm else .5*(1+math.cos(math.pi*(step-warm)/(total+1-warm)))
    return 1e-4*scale


def verify_base(m):
    import torch
    check(all(p.is_cuda and p.dtype == (torch.float32 if k.startswith("alignment_head.")
              else torch.bfloat16) for k,p in m.named_parameters()),"本体精度・配置違い")


def load_base(base):
    import torch
    from transformers import CohereAsrV2ForConditionalGeneration
    m = CohereAsrV2ForConditionalGeneration.from_pretrained(
        str(base), dtype=torch.bfloat16, device_map={"":0}, local_files_only=True)
    verify_base(m)
    return m.requires_grad_(False).eval()


def inject(model):
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    names = targets()
    cfg = LoraConfig(r=32, lora_alpha=16, lora_dropout=0., bias="none", target_modules=names)
    inject_adapter_in_model(cfg,model)
    params = {k:v for k,v in model.named_parameters() if v.requires_grad}
    check(set(params) == {n+".lora_"+ab+".default.weight" for n in names for ab in "AB"}
          and sum(v.numel() for v in params.values()) == 69992448, "学習対象違い")
    with torch.no_grad():
        for name,p in params.items():
            p.data = p.data.float()
            if ".lora_A." in name:
                key = int(digest([42, name])[:15], 16)
                generator = torch.Generator(device=p.device).manual_seed(key)
                torch.nn.init.kaiming_uniform_(p, a=math.sqrt(5), generator=generator)
                if p.numel() > 6 * 256 * 36:
                    p.copy_(torch.from_numpy(kaiming(key, tuple(p.shape), A100)))
            else:
                p.zero_()
    return params


def adapt(weights, params):
    import torch
    check(weights.keys()==params.keys(), "LoRAキー不一致")
    with torch.no_grad():
        for k,v in weights.items():
            check(v.dtype == torch.float32 and v.shape == params[k].shape, "LoRA形式違い")
            params[k].copy_(v)


def train(args):
    import torch

    torch.set_num_threads(4)
    synthetic = manifest(args.synthetic, True)
    fleurs = manifest(args.fleurs, True)
    check((len(synthetic), len(fleurs)) == (10082, 1589), "合成10082本と公開1589本が必要です")
    jobs = plan(args.condition, synthetic, fleurs)
    totals = {s: sum(s in active for active, _ in jobs) for s in SIDES}
    expected = (730, 730) if args.condition == 10 else (731, 631)
    check(tuple(totals[s] for s in SIDES) == expected, "部分別の更新回数が不正です")
    print("updates", totals)
    args.output.mkdir(parents=True, exist_ok=False)
    p = processor(args.base)
    prompt = audit(p, synthetic, fleurs)
    seed()
    model = load_base(args.base)
    params = inject(model)
    model.config.use_cache = model.config.decoder_config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    groups = {s: [v for k, v in params.items() if k.startswith(f"model.{s}.")] for s in SIDES}
    opts = {s: torch.optim.AdamW(group, lr=1e-4, weight_decay=0., foreach=False)
            for s, group in groups.items()}
    counters = dict.fromkeys(SIDES, 0)
    seed()
    for step, (active, rows) in enumerate(jobs, 1):
        for side in SIDES:
            getattr(model.model, side).train(side in active)
            for param in groups[side]:
                param.requires_grad_(side in active)
        for layer in model.model.encoder.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()

        total = sum(r["audit"][1] for r in rows)
        micro = 8 if max(r["frames"] for r in rows) > 14 * 16000 else 16
        for start in range(0, len(rows), micro):
            chunk = rows[start:start + micro]
            inputs = {k: v.to("cuda", dtype=torch.bfloat16 if k == "input_features" else v.dtype)
                      for k, v in batch(p, prompt, chunk).items()}
            loss = model(**inputs, use_cache=False).loss
            (loss * (sum(r["audit"][1] for r in chunk) / total)).backward()
            del loss, inputs

        current = [v for s in active for v in groups[s]]
        check(all(v.grad is not None for v in current), "勾配未到達")
        torch.nn.utils.clip_grad_norm_(current, 1., error_if_nonfinite=True)
        for side in active:
            counters[side] += 1
            opt = opts[side]
            opt.param_groups[0]["lr"] = lr(counters[side], totals[side])
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == len(jobs):
            state = dict(step=step, condition=args.condition, params=params)
            torch.save(state, args.output / f"step-{step}.pt")
            print(step, counters, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path)
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("fleurs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--condition", type=int, choices=[10, 19], required=True)
    train(parser.parse_args())
