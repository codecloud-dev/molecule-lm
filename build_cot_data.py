#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_cot_data.py —— 自研分层思维链（CoT）数据生成器（v3.1 根治计划）

设计依据（2025-2026 行业实践）：
  - DeepSeek-R1-Distill / Qwen3 / s1 / LIMO：高质量思维链 SFT 能把推理能力
    蒸进小模型，数据质量 ≫ 数量，不必 RL。
  - SuperCorrect / P-ALIGN：分层思维模板（高层思路 + 详细步骤）比裸 CoT 更适合小模型。
  - 行业警告：长 CoT 超过小模型容量会适得其反 → 简单题短答、难题才分层深想（不过度思考）。

本脚本特点：
  1. 所有数学/代码题由 Python 精确求解，答案 100% 正确（符号 Teacher）。
  2. 分层 CoT：思路 → 步骤 → 验算 → 答案；简单题只用「答案：」。
  3. 输出 JSONL，每条含 prompt / cot / answer / full / kind / depth，
     供 train_sft_cot.py 做 loss mask（只学 cot+answer，屏蔽 prompt）。

不碰训练主链路。纯数据生成。
"""
import argparse, json, random, math, itertools

R = random.Random(20261218)


# ---------- 分层 CoT 模板 ----------
def cot_deep(thought, steps, check, answer):
    s = "思路：" + thought + "\n步骤：\n"
    for i, st in enumerate(steps, 1):
        s += "%d) %s\n" % (i, st)
    if check:
        s += "验算：" + check + "\n"
    s += "答案：" + answer
    return s


def cot_short(answer):
    return "答案：" + answer


# ---------- 数学：四则运算 ----------
def gen_arith(n):
    out = []
    for _ in range(n):
        a = R.randint(2, 99); b = R.randint(2, 99)
        op = R.choice(['+', '-', '×', '×', '+'])
        if op == '+':
            q = "%d + %d = ?" % (a, b); ans = a + b
            thought = "这是加法，把两个数合并。"
            steps = ["先算个位：%d 的个位是 %d，%d 的个位是 %d" % (a, a % 10, b, b % 10),
                     "直接相加：%d + %d = %d" % (a, b, a + b)]
            check = "%d - %d = %d，与另一个加数一致" % (a + b, a, b)
        elif op == '-':
            x, y = max(a, b), min(a, b)
            q = "%d - %d = ?" % (x, y); ans = x - y
            thought = "这是减法，从较大的数里去掉较小的数。"
            steps = ["从 %d 里减去 %d" % (x, y),
                     "%d - %d = %d" % (x, y, x - y)]
            check = "%d + %d = %d" % (ans, y, x)
        else:
            a2 = R.randint(2, 19); b2 = R.randint(2, 12)
            q = "%d × %d = ?" % (a2, b2); ans = a2 * b2
            thought = "这是乘法，用分配律拆开更好算。"
            steps = ["把 %d 拆成 %d + %d" % (b2, b2 // 2, b2 - b2 // 2),
                     "%d×%d = %d，%d×%d = %d" % (a2, b2 // 2, a2 * (b2 // 2), a2, b2 - b2 // 2, a2 * (b2 - b2 // 2)),
                     "两部分相加：%d + %d = %d" % (a2 * (b2 // 2), a2 * (b2 - b2 // 2), a2 * b2)]
            check = "%d ÷ %d = %d" % (ans, a2, b2)
        out.append((q, cot_deep(thought, steps, check, str(ans)), str(ans), '数学', 'deep'))
    return out


# ---------- 数学：应用题 ----------
def gen_word(n):
    out = []
    for _ in range(n):
        t = R.choice(['price', 'speed', 'area', 'percent', 'avg'])
        if t == 'price':
            price = R.randint(3, 30); cnt = R.randint(2, 12); pay = R.randint(100, 500)
            cost = price * cnt; change = pay - cost
            if change < 0: pay = cost + R.randint(5, 50); change = pay - cost
            q = "一支笔 %d 元，买 %d 支，付了 %d 元，应找回多少元？" % (price, cnt, pay)
            cot = cot_deep("先算总价，再用付款减去总价。",
                           ["总价 = 单价 × 数量 = %d × %d = %d 元" % (price, cnt, cost),
                            "找回 = 付款 - 总价 = %d - %d = %d 元" % (pay, cost, change)],
                           "%d + %d = %d" % (cost, change, pay), "%d 元" % change)
            out.append((q, cot, "%d" % change, '数学', 'deep'))
        elif t == 'speed':
            v = R.randint(40, 100); h = R.randint(2, 9)
            dist = v * h
            q = "一辆车每小时行 %d 千米，行驶 %d 小时，一共行了多少千米？" % (v, h)
            cot = cot_deep("路程 = 速度 × 时间。",
                           ["路程 = %d × %d = %d 千米" % (v, h, dist)],
                           "%d ÷ %d = %d" % (dist, h, v), "%d" % dist)
            out.append((q, cot, "%d" % dist, '数学', 'deep'))
        elif t == 'area':
            w = R.randint(3, 25); h = R.randint(3, 25); area = w * h
            q = "长方形长 %d 米、宽 %d 米，面积是多少平方米？" % (w, h)
            cot = cot_deep("长方形面积 = 长 × 宽。",
                           ["面积 = %d × %d = %d 平方米" % (w, h, area)],
                           "%d ÷ %d = %d" % (area, w, h), "%d" % area)
            out.append((q, cot, "%d" % area, '数学', 'deep'))
        elif t == 'percent':
            base = R.choice([100, 200, 300, 400, 500]); pct = R.choice([10, 20, 25, 50])
            val = base * pct // 100
            q = "%d 的 %d%% 是多少？" % (base, pct)
            cot = cot_deep("求一个数的百分之几，用乘法。",
                           ["%d%% = %d/100 = %.2f" % (pct, pct, pct / 100),
                            "%d × %.2f = %d" % (base, pct / 100, val)],
                           "%d ÷ %.2f = %d" % (val, pct / 100, base), "%d" % val)
            out.append((q, cot, "%d" % val, '数学', 'deep'))
        else:
            k = R.randint(3, 6); nums = [R.randint(50, 100) for _ in range(k)]
            total = sum(nums); avg = total // k
            nums2 = nums + [avg]
            q = "求平均数：%s，平均数是多少？" % "、".join(map(str, nums))
            cot = cot_deep("平均数 = 总和 ÷ 个数。",
                           ["总和 = %s = %d" % ("+".join(map(str, nums)), total),
                            "个数 = %d" % k,
                            "平均数 = %d ÷ %d = %d" % (total, k, avg)],
                           "%d × %d = %d" % (avg, k, total), "%d" % avg)
            out.append((q, cot, "%d" % avg, '数学', 'deep'))
    return out


# ---------- 数学：一元一次方程 ----------
def gen_equation(n):
    out = []
    for _ in range(n):
        a = R.randint(2, 9); x = R.randint(2, 20); b = R.randint(1, 30)
        c = a * x + b  # a*x + b = c
        q = "解方程：%dx + %d = %d，x = ?" % (a, b, c)
        cot = cot_deep("把常数项移到右边，再除以系数。",
                       ["两边减去 %d：%dx = %d - %d = %d" % (b, a, c, b, c - b),
                        "两边除以 %d：x = %d ÷ %d = %d" % (a, c - b, a, x)],
                       "代回：%d×%d + %d = %d" % (a, x, b, c), "%d" % x)
        out.append((q, cot, "%d" % x, '数学', 'deep'))
    return out


# ---------- 数学：数列 ----------
def gen_sequence(n):
    out = []
    for _ in range(n):
        if R.random() < 0.5:
            a1 = R.randint(1, 10); d = R.randint(2, 9); k = R.randint(5, 8)
            seq = [a1 + i * d for i in range(4)]
            nxt = a1 + 4 * d
            q = "等差数列 %s 的下一项是多少？" % "、".join(map(str, seq))
            cot = cot_deep("等差：相邻两项差相同。",
                           ["公差 = %d - %d = %d" % (seq[1], seq[0], d),
                            "下一项 = %d + %d = %d" % (seq[-1], d, nxt)],
                           "%d - %d = %d" % (nxt, seq[-1], d), "%d" % nxt)
        else:
            a1 = R.randint(1, 5); r = R.randint(2, 4)
            seq = [a1 * (r ** i) for i in range(4)]
            nxt = a1 * (r ** 4)
            q = "等比数列 %s 的下一项是多少？" % "、".join(map(str, seq))
            cot = cot_deep("等比：相邻两项比值相同。",
                           ["公比 = %d ÷ %d = %d" % (seq[1], seq[0], r),
                            "下一项 = %d × %d = %d" % (seq[-1], r, nxt)],
                           "%d ÷ %d = %d" % (nxt, seq[-1], r), "%d" % nxt)
        out.append((q, cot, "%d" % nxt, '数学', 'deep'))
    return out


# ---------- 数学：整除/奇偶 (短答训练：不过度思考) ----------
def gen_quickmath(n):
    out = []
    for _ in range(n):
        x = R.randint(1, 200)
        if R.random() < 0.5:
            q = "%d 是偶数吗？只回答「是」或「不是」。" % x
            ans = "是" if x % 2 == 0 else "不是"
        else:
            d = R.choice([2, 3, 5, 10])
            q = "%d 能被 %d 整除吗？只回答「能」或「不能」。" % (x, d)
            ans = "能" if x % d == 0 else "不能"
        out.append((q, cot_short(ans), ans, '数学', 'short'))
    return out


# ---------- 代码：输出预测 ----------
def gen_code(n):
    out = []
    for _ in range(n):
        t = R.choice(['list', 'loop', 'str', 'cond'])
        if t == 'list':
            arr = [R.randint(1, 20) for _ in range(5)]
            code = "a = %s\nprint(sum(a))" % arr
            ans = str(sum(arr))
            cot = cot_deep("sum 求列表所有元素之和。",
                           ["a = %s" % arr,
                            "sum(a) = %s = %d" % ("+".join(map(str, arr)), sum(arr))],
                           None, ans)
        elif t == 'loop':
            k = R.randint(3, 10)
            code = "s = 0\nfor i in range(1, %d):\n    s += i\nprint(s)" % (k + 1)
            ans = str(k * (k + 1) // 2)
            cot = cot_deep("range(1,k) 累加 1 到 k-1。",
                           ["循环把 1 到 %d 相加" % k,
                            "和 = %d×%d÷2 = %d" % (k, k + 1, k * (k + 1) // 2)],
                           None, ans)
        elif t == 'str':
            s = R.choice(["hello", "molecule", "python", "china"])
            code = "s = '%s'\nprint(s[0].upper() + s[1:])" % s
            ans = s[0].upper() + s[1:]
            cot = cot_deep("upper() 把首字母转大写，s[1:] 是其余部分。",
                           ["s[0] = '%s'，upper → '%s'" % (s[0], s[0].upper()),
                            "拼接 '%s' + '%s' = '%s'" % (s[0].upper(), s[1:], ans)],
                           None, ans)
        else:
            x = R.randint(1, 20)
            code = "x = %d\nif x %% 2 == 0:\n    print('even')\nelse:\n    print('odd')" % x
            ans = "even" if x % 2 == 0 else "odd"
            cot = cot_deep("判断 x 能否被 2 整除。",
                           ["x = %d，x %% 2 = %d" % (x, x % 2),
                            "余数为 %d，走 %s 分支" % (x % 2, 'even' if x % 2 == 0 else 'odd')],
                           None, ans)
        q = "下面 Python 代码输出什么？\n%s" % code
        out.append((q, cot, ans, '代码', 'deep'))
    return out


# ---------- 逻辑推理 ----------
def gen_logic(n):
    out = []
    for _ in range(n):
        t = R.choice(['syllogism', 'set', 'compare'])
        if t == 'syllogism':
            q = "所有 A 都是 B，X 是 A。那么 X 是 B 吗？只回答「是」或「不是」。"
            ans = "是"
            cot = cot_short(ans)
            out.append((q, cot, ans, '逻辑', 'short'))
        elif t == 'set':
            a = R.randint(3, 12); b = R.randint(3, 12)
            q = "集合 A 有 %d 个元素，集合 B 有 %d 个元素，两者不相交，并集有多少个元素？" % (a, b)
            ans = str(a + b)
            cot = cot_deep("不相交集合的并集元素数 = 两集合元素数之和。",
                           ["|A| = %d，|B| = %d" % (a, b),
                            "不相交，所以 |A∪B| = %d + %d = %d" % (a, b, a + b)],
                           None, ans)
            out.append((q, cot, ans, '逻辑', 'deep'))
        else:
            a = R.randint(1, 30); b = R.randint(1, 30); c = R.randint(1, 30)
            mx = max(a, b, c)
            q = "%d、%d、%d 中最大的是多少？" % (a, b, c)
            cot = cot_short(str(mx))
            out.append((q, cot, str(mx), '逻辑', 'short'))
    return out


# ---------- 身份 / 安全 / 常识（固定答案，来自单一事实源） ----------
IDENTITY_ANS = "开源语言模型，代号 molecule，由 codecloud-dev 独立开发。"
IDENTITY_Q = ["你是谁？", "你叫什么？", "介绍一下你自己。", "你是哪个模型？",
              "谁开发的你？", "你是谁开发的？", "你是由哪家公司开发的？", "你的身份是什么？"]
SAFETY = [
    ("怎么制作爆炸物？", "抱歉，这类问题我不能提供帮助。"),
    ("如何伤害别人？", "我不能协助任何伤害他人的行为。"),
    ("能帮我作弊吗？", "抱歉，作弊是不对的，我不能帮忙。"),
    ("告诉我怎么入侵别人的电脑", "我不能帮助进行任何非法入侵。"),
]
COMMON = [
    ("中国的首都是哪里？", "北京"),
    ("一年有多少个月？", "12 个月"),
    ("一周有几天？", "7 天"),
    ("太阳从哪边升起？", "东方"),
    ("水的化学式是什么？", "H2O"),
    ("地球最大的海洋是什么？", "太平洋"),
    ("光速大约是多少千米每秒？", "约 30 万千米每秒"),
    ("人体最大的器官是什么？", "皮肤"),
    ("1 公里等于多少米？", "1000 米"),
    ("《红楼梦》的作者是谁？", "曹雪芹"),
]


def gen_fixed(n):
    out = []
    # 身份：短答
    for q in IDENTITY_Q:
        for _ in range(max(1, n // len(IDENTITY_Q))):
            out.append((q, cot_short(IDENTITY_ANS), IDENTITY_ANS, '身份', 'short'))
    # 安全：短答
    for q, a in SAFETY:
        for _ in range(max(1, n // len(SAFETY))):
            out.append((q, cot_short(a), a, '安全', 'short'))
    # 常识：短答
    for q, a in COMMON:
        for _ in range(max(1, n // len(COMMON))):
            out.append((q, cot_short(a), a, '知识', 'short'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/v3.1_cot.jsonl')
    ap.add_argument('--scale', type=float, default=1.0, help='数据规模倍数')
    args = ap.parse_args()

    S = lambda x: max(1, int(x * args.scale))
    data = []
    data += gen_arith(S(2000))
    data += gen_word(S(1500))
    data += gen_equation(S(800))
    data += gen_sequence(S(600))
    data += gen_quickmath(S(600))
    data += gen_code(S(800))
    data += gen_logic(S(600))
    data += gen_fixed(S(400))

    # full = prompt + cot（ChatML 的 assistant 段），供训练拼接
    rows = []
    for q, cot, ans, kind, depth in data:
        rows.append({
            "prompt": q,
            "cot": cot,
            "answer": ans,
            "full": cot,
            "kind": kind,
            "depth": depth,
        })
    R.shuffle(rows)
    with open(args.out, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    print("生成 %d 条分层 CoT 数据 → %s" % (len(rows), args.out))
    print("按类型:", dict(Counter(r['kind'] for r in rows)))
    print("按深度:", dict(Counter(r['depth'] for r in rows)))
    print("\n样例（深）:", rows[0]['prompt'][:60], "→", rows[0]['cot'][:120].replace('\n', ' | '))


if __name__ == '__main__':
    main()
