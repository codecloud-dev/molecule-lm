#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reason_engine.py —— "超长思考"推理引擎（v3.1 外围，零训练、零改权重、零碰训练主链）

目标：把只有大模型才有的"深度推理 / 自我校验 / 高智商"能力，搬到 molecule 小模型上。
行业依据（均已联网核实 2026-12-18）：
  - THINKLOGIT (ACL 2026 Findings)：不训练目标模型，用小引导模型改 logit 就能激发长思考，相对 +21.5%。
  - CAN 1B SURPASS 405B (上海AI Lab/清华)：compute-optimal TTS 下 1B 超 405B、0.5B 超 GPT-4o。
  - s1 (李飞飞, EMNLP 2025)：1000 条 + budget forcing（追加 Wait）逼模型复查，超 o1-preview 27%。
  - Self-Consistency (Wang 2022)：同题采样 N 条投票，GSM8K +17.9pp，无需训练/验证器。
  - PaCoRe (ACL 2026)：并行多轨迹 + 消息传递 + 结果验证，8B 超 GPT-5。
  - 行业共识：TTS 对"可验证、离散答案、单次正确率>50%"的任务增益最大；越难越要深想，简单题别浪费。

本引擎实现 4 个可叠加的"推理时算力"手段：
  1) 难度路由 router：简单题单次贪心、难题才触发深度模式（自适应思考，不过度思考）。
  2) budget forcing：思考不够深时注入"Wait/等等，让我再核对一遍"，强制模型延长推理、自我修正。
  3) self-consistency：同题采样 N 条，抽取答案多数投票 + 置信度（票数占比）。
  4) 符号验证 verifier：数值/算术题用 SymPy 独立求解，与模型答案交叉核对（可验证任务最有效）。

全部在推理入口外围，作为可选开关；不加载就走原路径。开源用户拿到权重 + 这个文件也能用。
"""
import argparse, re, json, math
from collections import Counter

try:
    import sympy as sp
    HAS_SYMPY = True
except Exception:
    HAS_SYMPY = False


# ---------- ① 难度路由：判断题该花多少推理算力 ----------
DEEP_MARKERS = ["为什么", "证明", "推导", "分析", "步骤", "过程", "如何", "计算",
                "多少", "平均", "如果", "假设", "比较", "solve", "why", "prove",
                "calculate", "step by step", "explain", "="]
SIMPLE_MARKERS = ["你是谁", "叫什么", "你好", "首都是", "生日", "谢谢", "再见"]


def route(prompt):
    """返回 (level, budget)：0=秒答 1=常规 2=深想。简单题不浪费算力。"""
    p = prompt.lower()
    if any(m in p for m in SIMPLE_MARKERS) and len(prompt) < 20:
        return 0, {"samples": 1, "wait": 0}
    deep_hits = sum(1 for m in DEEP_MARKERS if m in p)
    if deep_hits >= 2 or len(prompt) > 60:
        return 2, {"samples": 8, "wait": 2}
    if deep_hits == 1 or len(prompt) > 28:
        return 1, {"samples": 5, "wait": 1}
    return 0, {"samples": 1, "wait": 0}


# ---------- ② 答案抽取：从自由文本里抠出可投票的"离散答案" ----------
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_CHOICE_RE = re.compile(r"(?:答案|选|answer|option)?\s*[：:]?\s*([A-Da-d])\b")
_YN_RE = re.compile(r"(是|不是|能|不能|对|错|正确|错误|yes|no|true|false)")


def extract_answer(text):
    """优先抓最后出现的明确答案；返回归一化字符串，抓不到返回 None。
    优先级：选择题字母 > 纯判断词(短句) > 数字 > 长文本里的判断词。
    避免把"大概是3.5米"里的"是"误当判断词。
    """
    t = text.strip()
    # 选择题字母：找 "答案：B" / "选 A" 等
    m = list(_CHOICE_RE.finditer(t))
    if m:
        return "CHOICE:" + m[-1].group(1).upper()
    # "回答不是"/"答：是" 这类显式判断：优先于数字（题面里常带数字）
    ans_yn = re.search(r"(?:回答|答案是?|答[：:]?)\s*(是|不是|能|不能|对|错|正确|错误)\s*[。.]?$", t)
    if ans_yn:
        return "YN:" + ans_yn.group(1).lower()
    nums = _NUM_RE.findall(t)
    # 纯判断短句（无数字）：是/不是/能/不能...
    if not nums and len(t) <= 12:
        y = list(_YN_RE.finditer(t))
        if y:
            return "YN:" + y[0].group(1).lower()  # 取第一个，"是的"抓"是"不抓"错"
    # 数字：取最后一个（多数应用题答案在末尾）
    if nums:
        v = nums[-1]
        return "NUM:" + (v.rstrip("0").rstrip(".") if "." in v else v)
    # 长文本兜底判断词
    y = list(_YN_RE.finditer(t))
    if y:
        return "YN:" + y[-1].group(1).lower()
    return None


def canonical(ans):
    return ans if ans is not None else "NONE"


# ---------- ③ 符号验证器：数值题用 SymPy 独立求解 ----------
_ARITH_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*([+\-×x*/])\s*(-?\d+(?:\.\d+)?)")


def sympy_check(prompt, model_answer):
    """对纯算术题独立求解并比对。返回 (结论, 正确答案) 或 (None, None) 表示不适用。"""
    if not HAS_SYMPY:
        return None, None
    m = _ARITH_RE.search(prompt)
    if not m:
        return None, None
    a, op, b = m.group(1), m.group(2), m.group(3)
    try:
        a, b = sp.Rational(str(a)), sp.Rational(str(b))
        f = {"+": lambda: a + b, "-": lambda: a - b,
             "×": lambda: a * b, "x": lambda: a * b,
             "*": lambda: a * b, "/": lambda: a / b}[op]()
        truth = str(f) if not f.is_Integer else str(int(f))
        if model_answer and model_answer.startswith("NUM:"):
            mv = model_answer[4:]
            return ("OK" if abs(float(mv) - float(f)) < 1e-6 else "MISMATCH"), truth
        return "NO_PARSE", truth
    except Exception:
        return None, None


# ---------- ④ 深度推理主流程 ----------
def deep_solve(generate_fn, model, tk, prompt, max_new=96, temperature=0.8,
               samples=5, wait_rounds=1, verbose=False):
    """
    generate_fn(model, tk, prompt, max_new, temperature, ...) -> str
    返回 dict：answer / confidence / votes / traces / verified / level
    """
    traces = []
    answers = []

    # 第一轮：正常采样 N 条
    for i in range(samples):
        txt = generate_fn(model, tk, prompt, max_new=max_new,
                          temperature=temperature, seed=1000 + i)
        traces.append(txt)
        a = extract_answer(txt)
        if a is not None:
            answers.append(a)

    # budget forcing：对得票不够集中的题，注入"再想想"强制延长思考
    winner_before = Counter(answers).most_common(1)[0][0] if answers else None
    if wait_rounds > 0 and answers:
        top_count = Counter(answers).most_common(1)[0][1]
        if top_count < max(2, samples * 0.6):  # 不够果断 → 逼它复查
            for j in range(wait_rounds):
                nudged = prompt + "\n等等，让我再仔细核对一遍计算和推理步骤。"
                txt = generate_fn(model, tk, nudged, max_new=max_new,
                                  temperature=0.6, seed=2000 + j)
                traces.append("[Wait复查] " + txt)
                a = extract_answer(txt)
                if a is not None:
                    answers.append(a)

    votes = Counter(answers)
    if votes:
        winner, count = votes.most_common(1)[0]
        conf = count / len(answers)
    else:
        winner, conf = None, 0.0

    # 符号验证（数值题）
    verdict, truth = sympy_check(prompt, winner)
    if verdict == "MISMATCH" and truth is not None:
        winner = "NUM:" + truth  # 符号引擎纠错覆盖模型答案
        conf = max(conf, 0.95)
        verified = True
    else:
        verified = verdict == "OK"

    return {
        "answer": winner,
        "confidence": round(conf, 3),
        "votes": dict(votes),
        "n_valid": len(answers),
        "traces": traces,
        "symbolic_verdict": verdict,
        "truth": truth,
        "verified": verified,
    }


def answer(prompt, level, budget, generate_fn, model, tk, **kw):
    """统一入口：按难度返回答案与推理元数据。"""
    if level == 0:
        txt = generate_fn(model, tk, prompt, max_new=kw.get("max_new", 80),
                          temperature=0.2, seed=0)
        a = extract_answer(txt) or txt.strip()
        return {"answer": a, "confidence": 1.0, "level": 0,
                "mode": "fast", "traces": [txt]}
    res = deep_solve(generate_fn, model, tk, prompt,
                     samples=budget["samples"], wait_rounds=budget["wait"], **kw)
    res["level"] = level
    res["mode"] = "deep"
    return res


def main():
    ap = argparse.ArgumentParser(description="超长思考推理引擎（演示/自测，可接 generate_v3）")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--ckpt", default="checkpoints/v3.pt")
    ap.add_argument("--samples", type=int, default=0, help="0=自动按难度路由")
    args = ap.parse_args()

    from generate_v3 import load, generate
    tk = __import__("tokenizer_bpe").ByteBPETokenizer.load()
    model = load(args.ckpt)
    level, budget = route(args.prompt)
    if args.samples:
        budget = {"samples": args.samples, "wait": 1}
    print("难度级别:", level, "预算:", budget)
    res = answer(args.prompt, level, budget, generate, model, tk)
    print("结论:", res["answer"], "| 置信度:", res["confidence"])
    print("投票:", res["votes"])
    if res.get("verified"):
        print("符号验证: 已核对")
    for i, t in enumerate(res["traces"]):
        print("--- 轨迹 %d ---" % (i + 1))
        print(t)


if __name__ == "__main__":
    main()
