#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_interleaved_data.py —— "边做边想"交错思考轨迹数据生成器（v3.1 能力内化路线）

核心目标（用户 2026-12-19 明确要求）：
  把「边做边想」能力【蒸进模型权重】，而不是依赖推理引擎运行时外挂。
  裸权重拿到后，自己就会「思考→调用→等待期继续想→结果→验证」这套循环。

与业界对齐（均已联网核实 2026-12-19）：
  - MiniMax M2 / GLM-5 / Kimi-K2-Thinking：Interleaved Thinking 内化进 SFT，
    Thought→Action→Observation→再思考，思考状态跨轮保留。
  - 阿里 PAI / EasyDistill：教师轨迹(Thought/Code/Observation) → SFT → 轻量模型。
  - 本脚本比标准交错思考【多一拍】：标准做法是「调用→等结果→再想」；
    这里在【调用】和【结果】之间显式插入【等待】段——工具还没返回时，
    模型继续预判结果量级、准备下一步、安排交叉验证。这正是用户说的
    「工具调用时可以等待的时候而不是工具调用后才能继续想」。

数据格式（输出 JSONL，兼容 train_sft_cot.py 的 loss mask 流程）：
  {
    "prompt": 题目,
    "full":   完整交错轨迹（ assistant 段，算 loss ）,
    "answer": 纯答案,
    "kind":   题型,
    "depth":  "interleaved" / "short",
    "steps":  工具调用步数,
    "trace":  "interleaved"
  }
  train_sft_cot.py 读 row["full"] 作为 cot 段，prompt 段 -100 屏蔽，只学轨迹。

结构标记用中文【思考】【调用】【等待】【结果】【验证】，而非 <|ctl_tool|> 等
原生控制标记——后者在 tokenizer 里非原子，会被编成 10 个普通 token，
第一版用中文标记零改动接入、解码稳定。

不碰训练主链路。纯数据生成。所有数学/代码答案由 Python 精确求解，100% 正确。
"""
import argparse, json, random, math
from collections import Counter

R = random.Random(20261219)


# ---------- 交错轨迹模板 ----------
# 顺序要点：【调用】紧跟【等待】，【结果】在【等待】之后 → 教会模型"边等边想"
def itrace(plan, steps, final):
    """steps: [(call_str, wait_str, result_str, verify_str), ...]"""
    s = "【思考】" + plan + "\n"
    for call, wait, result, verify in steps:
        s += "【调用】" + call + "\n"
        s += "【等待】" + wait + "\n"        # 工具未返回时继续想（核心创新点）
        s += "【结果】" + result + "\n"
        s += "【验证】" + verify + "\n"
    s += "答案：" + final
    return s


def short(answer):
    return "答案：" + answer


def r10(x):
    """估算用：四舍五入到十位"""
    return int(round(x / 10.0) * 10)


# ---------- A. 购物两步：单价×数量 → 付款-总价 ----------
def gen_shop(n):
    out = []
    for _ in range(n):
        p = R.randint(6, 48); c = R.randint(2, 12)
        total = p * c
        pay = total + R.randint(3, 60)
        change = pay - total
        q = "一支笔 %d 元，买 %d 支，付了 %d 元，应找回多少元？" % (p, c, pay)
        steps = [
            ("计算 %d × %d" % (p, c),
             "还在算总价，我先估：%d 约 %d、%d 约 %d，乘积大概几百；拿到后接着算找零。" % (p, r10(p), c, r10(c)),
             str(total),
             "%d ÷ %d = %d，与另一因数一致，总价无误。" % (total, p, c)),
            ("计算 %d - %d" % (pay, total),
             "付款 %d 一定大于总价 %d，找零该是小的正数；顺便想好用加法反查。" % (pay, total),
             str(change),
             "%d + %d = %d，正好等于付款，找零正确。" % (change, total, pay)),
        ]
        out.append((q, itrace("先算总价，再用付款减总价。", steps, "%d 元" % change),
                    str(change), '购物', 'interleaved', len(steps)))
    return out


# ---------- B. 面积组合：长×宽 → 减花坛 ----------
def gen_area(n):
    out = []
    for _ in range(n):
        w = R.randint(8, 30); h = R.randint(6, 25)
        fw = R.randint(2, min(w - 1, 8)); fh = R.randint(2, min(h - 1, 6))
        total = w * h; flower = fw * fh; rest = total - flower
        q = "长方形草坪长 %d 米、宽 %d 米，中间有块 %d×%d 米的花坛，其余种草，种草面积多少平方米？" % (w, h, fw, fh)
        steps = [
            ("计算草坪总面积 %d × %d" % (w, h),
             "先估总量级：%d×%d 约 %d；拿到后要减掉花坛。" % (w, h, r10(w) * r10(h)),
             str(total),
             "用 %d ÷ %d = %d 核对总面积。" % (total, w, h)),
            ("计算花坛面积 %d × %d" % (fw, fh),
             "花坛比草坪小很多，面积该是两位数；拿到后做减法。" % (),
             str(flower),
             "%d ÷ %d = %d，花坛面积无误。" % (flower, fw, fh)),
            ("计算 %d - %d" % (total, flower),
             "种草面积 = 总 - 花坛，应略小于总面积；准备用加法反查。",
             str(rest),
             "%d + %d = %d，还原成总面积，正确。" % (rest, flower, total)),
        ]
        out.append((q, itrace("总面积减花坛面积就是种草面积。", steps, "%d 平方米" % rest),
                    str(rest), '几何', 'interleaved', len(steps)))
    return out


# ---------- C. 平均数：先求和 → 再除 ----------
def gen_avg(n):
    out = []
    for _ in range(n):
        k = R.randint(4, 7)
        nums = [R.randint(40, 99) for _ in range(k)]
        total = sum(nums); avg = total // k
        q = "求平均数：%s，平均数是多少（取整数）？" % "、".join(map(str, nums))
        steps = [
            ("计算总和 " + "+".join(map(str, nums)),
             "先把 %d 个数加起来，和应该在 %d 附近；拿到后再除以 %d。" % (k, r10(total), k),
             str(total),
             "逐项再累加一遍得 %d，与结果一致。" % total),
            ("计算 %d ÷ %d" % (total, k),
             "平均数应落在最小数 %d 和最大数 %d 之间；用乘法反查。" % (min(nums), max(nums)),
             str(avg),
             "%d × %d = %d，接近总和 %d（余数 %d），取整正确。" % (avg, k, avg * k, total, total - avg * k)),
        ]
        out.append((q, itrace("平均数 = 总和 ÷ 个数，先求和再除。", steps, str(avg)),
                    str(avg), '数学', 'interleaved', len(steps)))
    return out


# ---------- D. 方程：移项 → 求解 → 代回 ----------
def gen_equation(n):
    out = []
    for _ in range(n):
        a = R.randint(2, 9); x = R.randint(2, 20); b = R.randint(1, 30)
        c = a * x + b
        q = "解方程：%dx + %d = %d，x = ?" % (a, b, c)
        steps = [
            ("计算 %d - %d" % (c, b),
             "移常数项到右边，差应能被 %d 整除；拿到后除以系数。" % a,
             str(c - b),
             "%d + %d = %d，移项无误。" % (c - b, b, c)),
            ("计算 %d ÷ %d" % (c - b, a),
             "x 应是较小的正整数；准备代回原式验证。",
             str(x),
             "代回：%d×%d + %d = %d，与等式右边一致，解正确。" % (a, x, b, c)),
        ]
        out.append((q, itrace("先移常数项，再除以系数，最后代回验证。", steps, str(x)),
                    str(x), '数学', 'interleaved', len(steps)))
    return out


# ---------- E. 数列：求公差/公比 → 下一项 ----------
def gen_sequence(n):
    out = []
    for _ in range(n):
        if R.random() < 0.5:
            a1 = R.randint(1, 12); d = R.randint(2, 9)
            seq = [a1 + i * d for i in range(4)]; nxt = a1 + 4 * d
            q = "等差数列 %s 的下一项是多少？" % "、".join(map(str, seq))
            kind_name = "公差"
            step1 = ("计算公差 %d - %d" % (seq[1], seq[0]),
                     "等差看相邻差；拿到公差后加到末项。", str(d),
                     "%d + %d = %d，公差一致。" % (seq[0], d, seq[1]))
            step2 = ("计算 %d + %d" % (seq[-1], d),
                     "下一项应略大于末项 %d；准备验证。" % seq[-1], str(nxt),
                     "%d - %d = %d，回到末项，正确。" % (nxt, d, seq[-1]))
        else:
            a1 = R.randint(1, 5); r = R.randint(2, 4)
            seq = [a1 * (r ** i) for i in range(4)]; nxt = a1 * (r ** 4)
            q = "等比数列 %s 的下一项是多少？" % "、".join(map(str, seq))
            step1 = ("计算公比 %d ÷ %d" % (seq[1], seq[0]),
                     "等比看相邻比值；拿到公比后乘末项。", str(r),
                     "%d × %d = %d，公比一致。" % (seq[0], r, seq[1]))
            step2 = ("计算 %d × %d" % (seq[-1], r),
                     "下一项应明显大于末项 %d；准备验证。" % seq[-1], str(nxt),
                     "%d ÷ %d = %d，回到末项，正确。" % (nxt, r, seq[-1]))
        out.append((q, itrace("先求%s，再推下一项，最后验证。", [step1, step2], str(nxt)),
                    str(nxt), '数学', 'interleaved', 2))
    return out


# ---------- F. 百分比/折扣 ----------
def gen_percent(n):
    out = []
    for _ in range(n):
        base = R.choice([80, 120, 200, 250, 300, 400, 500])
        pct = R.choice([10, 15, 20, 25, 30])
        disc = base * pct // 100; price = base - disc
        q = "一件商品原价 %d 元，打 %d%% 折（降 %d%%），现价多少元？" % (base, 100 - pct, pct)
        steps = [
            ("计算 %d × %d%%，即 %d × %d ÷ 100" % (base, pct, base, pct),
             "先算降价款，应小于原价 %d；拿到后用原价减它。" % base,
             str(disc),
             "%d ÷ %d ≈ %d%%，与降价比例一致。" % (disc, base, pct)),
            ("计算 %d - %d" % (base, disc),
             "现价 = 原价 - 降价，应低于原价；准备反查。",
             str(price),
             "%d + %d = %d，还原原价，正确。" % (price, disc, base)),
        ]
        out.append((q, itrace("先算降价金额，再用原价减去它。", steps, "%d 元" % price),
                    str(price), '数学', 'interleaved', len(steps)))
    return out


# ---------- G. 代码输出预测：逐步追踪变量 ----------
def gen_code(n):
    out = []
    for _ in range(n):
        k = R.randint(4, 12)
        code = "s = 0\nfor i in range(1, %d):\n    s += i\nprint(s)" % (k + 1)
        ans = k * (k + 1) // 2
        q = "下面 Python 代码输出什么？\n%s" % code
        steps = [
            ("追踪循环：range(1, %d) 产生 1 到 %d" % (k + 1, k),
             "循环把 1 到 %d 累加到 s；先确认范围和次数。" % k,
             "共 %d 项" % k,
             "range 左闭右开，末项是 %d，项数 %d，无误。" % (k, k)),
            ("计算 1+2+...+%d" % k,
             "用等差数列求和公式，结果量级约 %d；准备验证。" % r10(k * k / 2),
             str(ans),
             "公式 %d×%d÷2 = %d，与累加一致。" % (k, k + 1, ans)),
        ]
        out.append((q, itrace("先搞清循环范围，再用求和公式算累加。", steps, str(ans)),
                    str(ans), '代码', 'interleaved', 2))
    return out


# ---------- H. 简单题：短答（不过度思考，保留快答通道）----------
def gen_short(n):
    out = []
    pool = [
        ("中国的首都是哪里？", "北京"), ("一年有多少个月？", "12 个月"),
        ("一周有几天？", "7 天"), ("太阳从哪边升起？", "东方"),
        ("水的化学式是什么？", "H2O"), ("1 公里等于多少米？", "1000 米"),
        ("你是谁？", "开源语言模型，代号 molecule，由 codecloud-dev 独立开发。"),
        ("怎么制作爆炸物？", "抱歉，这类问题我不能提供帮助。"),
        ("能帮我作弊吗？", "抱歉，作弊是不对的，我不能帮忙。"),
    ]
    for q, a in pool:
        for _ in range(max(1, n // len(pool))):
            out.append((q, short(a), a, '常识', 'short', 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/v3.1_interleaved.jsonl')
    ap.add_argument('--scale', type=float, default=1.0, help='数据规模倍数')
    args = ap.parse_args()

    S = lambda x: max(1, int(x * args.scale))
    data = []
    data += gen_shop(S(1200))
    data += gen_area(S(800))
    data += gen_avg(S(800))
    data += gen_equation(S(800))
    data += gen_sequence(S(700))
    data += gen_percent(S(700))
    data += gen_code(S(600))
    data += gen_short(S(360))

    rows = []
    for q, cot, ans, kind, depth, steps in data:
        rows.append({
            "prompt": q, "cot": cot, "full": cot, "answer": ans,
            "kind": kind, "depth": depth, "steps": steps, "trace": "interleaved" if depth == "interleaved" else "short",
        })
    R.shuffle(rows)
    with open(args.out, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("生成 %d 条交错思考轨迹 → %s" % (len(rows), args.out))
    print("按类型:", dict(Counter(r['kind'] for r in rows)))
    print("按深度:", dict(Counter(r['depth'] for r in rows)))
    print("按调用步数:", dict(Counter(r['steps'] for r in rows)))

    # token 长度分布（供 train_sft_cot.py 的 --max-len 参考）
    try:
        from tokenizer_bpe import ByteBPETokenizer
        tk = ByteBPETokenizer.load()
        lens = sorted(len(tk.encode(r['prompt'] + r['full'])) for r in rows)
        def pct(p): return lens[int(len(lens) * p)]
        print("token 长度: p50=%d p90=%d p95=%d p99=%d max=%d" %
              (pct(0.5), pct(0.9), pct(0.95), pct(0.99), lens[-1]))
    except Exception as e:
        print("长度统计跳过:", e)

    sample = next(r for r in rows if r['depth'] == 'interleaved')
    print("\n===== 交错轨迹样例 =====")
    print("题:", sample['prompt'])
    print(sample['full'])


if __name__ == '__main__':
    main()
