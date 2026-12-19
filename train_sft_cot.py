#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_sft_cot.py —— 独立 SFT 训练器（v3.1 根治，能力内化进权重）

核心修正（针对 v3.0 病根）：
  v3.0 训练用 `out = model(idx, idx)`：输入=目标、全序列算 loss → 模型学「续写」而非「回答」。
  本脚本用 loss mask：问题段 label=-100 屏蔽，只在「思路+步骤+验算+答案」上算 loss
  → 模型学到「看到问题 → 给出带思维链的精确回答」。

严格不碰训练主链路：
  - 不改 train_v3.py / model_v3.py / optim.py / ci_v3.yml
  - 从最新真实 checkpoint 初始化，输出到独立 checkpoints/v3.1_sft.pt
  - 原 v3.0 链继续跑，互不干扰

行业依据：DeepSeek-R1-Distill / Qwen3 / s1 / LIMO —— 高质量 CoT + SFT（只算回答 loss）
          即可把推理蒸进小模型，不必 RL；数据质量 ≫ 数量。
"""
import argparse, json, math, os, random, time
import torch
import torch.nn.functional as F
from model_v3 import MoleculeV3
from tokenizer_bpe import ByteBPETokenizer

SYS = ("你是 molecule，一个开源语言模型。回答时先简短思考，再给出准确答案。"
       "不会的问题就直说不知道，不要编造。")
CHAT_U = "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"


def build_example(tk, row, max_len):
    """把一条数据编码成 ids/labels：prompt 段 -100，cot 段算 loss。"""
    pfx = CHAT_U.format(p=row["prompt"])
    cot = row["full"]
    # 分别编码避免 BPE 在边界合并；推理时模型也是逐段看到 prefix 后生成 cot
    p_ids = tk.encode(pfx)
    c_ids = tk.encode(cot)
    e_id = tk._special_ids["im_end"]
    ids = p_ids + c_ids + [e_id]
    labels = [-100] * len(p_ids) + c_ids + [e_id]
    if len(ids) > max_len:
        # 超长截断：保留 prompt + cot 前缀（尾部截掉，保证回答起点在）
        ids = ids[:max_len]
        labels = labels[:max_len]
    return ids, labels


def collate(batch, pad_id):
    L = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        lab[i, :len(y)] = torch.tensor(y, dtype=torch.long)
    return ids, lab


def set_seed(s):
    random.seed(s); torch.manual_seed(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/v3.1_cot.jsonl')
    ap.add_argument('--base', default='checkpoints/v3.1_base.pt')
    ap.add_argument('--out', default='checkpoints/v3.1_sft.pt')
    ap.add_argument('--steps', type=int, default=0, help='0=跑完所有数据一个 epoch')
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--max-len', type=int, default=320)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--log', default='data/v3.1_sft_log.jsonl')
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    torch.manual_seed(args.seed)

    tk = ByteBPETokenizer.load()
    pad = tk._special_ids["pad"]

    rows = [json.loads(l) for l in open(args.data, encoding='utf-8') if l.strip()]
    print("[data] %d 条" % len(rows))

    # 推断词表大小：优先基座 embed 形状，其次 tokenizer
    vocab = None
    if os.path.exists(args.base):
        base_sd = torch.load(args.base, map_location='cpu', weights_only=False)
        if isinstance(base_sd, dict) and 'model' in base_sd:
            base_sd = base_sd['model']
        for k in ('embed.weight', 'tok_emb.weight'):
            if k in base_sd:
                vocab = base_sd[k].shape[0]
                break
    if vocab is None:
        vocab = max(max(tk.encode(r['prompt'] + r['full'])) for r in rows[:500]) + 10
        vocab = max(vocab, 8192)
    print("[model] vocab=%d base=%s" % (vocab, args.base if os.path.exists(args.base) else '(随机)'))

    model = MoleculeV3(vocab_size=vocab)
    if os.path.exists(args.base):
        missing, unexpected = model.load_state_dict(base_sd, strict=False)
        print("[model] 载入基座 ok; missing=%d unexpected=%d" % (len(missing), len(unexpected)))
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    encoded = [build_example(tk, r, args.max_len) for r in rows]
    order = list(range(len(encoded)))

    total_steps = args.steps or (len(encoded) * args.epochs // args.batch)
    print("[train] total_steps=%d batch=%d lr=%.2e" % (total_steps, args.batch, args.lr))

    t0 = time.time(); step = 0; run_loss = None; best = 1e9
    logf = open(args.log, 'a', encoding='utf-8')
    cursor = 0
    while step < total_steps:
        if cursor + args.batch > len(order):
            random.shuffle(order); cursor = 0
        idxs = order[cursor:cursor + args.batch]; cursor += args.batch
        batch = [encoded[i] for i in idxs]
        ids, lab = collate(batch, pad)

        # warmup + 余弦到 10%
        if step < args.warmup:
            lr = args.lr * (step / max(1, args.warmup))
        else:
            prog = (step - args.warmup) / max(1, total_steps - args.warmup)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g['lr'] = lr

        out = model(ids)                       # 只前向取 logits，loss 自己做（带 mask）
        logits = out["logits"]
        sh_logits = logits[:, :-1, :].reshape(-1, vocab).float()
        sh_lab = lab[:, 1:].reshape(-1)
        loss = F.cross_entropy(sh_logits, sh_lab, ignore_index=-100)
        if not torch.isfinite(loss):
            print("[warn] loss 非有限，跳过 step", step); continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        lv = float(loss.item())
        run_loss = lv if run_loss is None else 0.95 * run_loss + 0.05 * lv
        step += 1
        if step % 20 == 1 or step == total_steps:
            el = time.time() - t0
            ppl = math.exp(min(run_loss, 20))
            rec = {"step": step, "loss": round(lv, 4), "ema": round(run_loss, 4),
                   "ppl": round(ppl, 3), "lr": "%.2e" % lr, "gn": round(float(gn), 3),
                   "elapsed": round(el, 1)}
            logf.write(json.dumps(rec, ensure_ascii=False) + "\n"); logf.flush()
            print("[step %d/%d] loss=%.4f ema=%.4f ppl=%.3f lr=%.2e gn=%.2f %.0fs" %
                  (step, total_steps, lv, run_loss, ppl, lr, float(gn), el))

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save({"model": model.state_dict(), "step": step, "ppl": math.exp(min(run_loss, 20)),
                "kind": "v3.1_sft_cot", "vocab": vocab}, args.out)
    logf.close()
    print("[done] 保存 %s（%.1f 分钟）" % (args.out, (time.time() - t0) / 60))


if __name__ == '__main__':
    main()
