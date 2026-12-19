"""molecule v3 · 推理端固定问答兜底（外围，不碰训练主链路）。

用途：v3.0 基础模型只会"续写"，问身份/生日会吐乱码。本模块在【推理入口】
拦截少数固定问题，直接返回预设答案，其余问题一律照常走模型，不做任何改写。

纪律：
  - 只读 config.MoleculeConfig.identity_fixed 作为身份句（单一事实源）；
  - 不改 generate_v3.generate 的逻辑，不碰训练/语料/checkpoint/clock/续训；
  - 命中规则以外的输入返回 None，调用方据此决定是否短路。

生日祝福：默认关闭，仅在调用方显式传入 birthday 日期时按"当天/临近"返回，
避免平时乱祝生日。日期格式 YYYY-MM-DD。
"""

import re
from datetime import date, datetime

from config import MoleculeConfig

_IDENTITY = MoleculeConfig().identity_fixed

# 身份问法：必须问"是谁/谁开发/什么模型"这类，才回身份句。
_IDENTITY_PAT = re.compile(
    r"(你是谁|你叫什么|谁开发|谁做的|谁创造|你的开发|你的作者|"
    r"哪家公司|哪个公司|哪家.*开发|什么模型|什么语言模型|"
    r"介绍一下你自己|自我介绍|你是.*模型|你的身份)"
)

# 生日问法
_BIRTHDAY_PAT = re.compile(r"(生日|生日快乐|祝我生日|今天.*生日)")


def _near_birthday(birthday, today=None, window_days=1):
    """birthday 为 YYYY-MM-DD；只看月日，今天前后 window_days 天内算命中。"""
    if not birthday:
        return False
    try:
        b = datetime.strptime(birthday, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return False
    if today is None:
        today = date.today()
    elif isinstance(today, str):
        try:
            today = datetime.strptime(today, "%Y-%m-%d").date()
        except (ValueError, TypeError):
            today = date.today()
    # 只比较月日，处理跨年：把今年/去年/明年的同月日的距离都算一遍取最小。
    best = 999
    for y in (today.year - 1, today.year, today.year + 1):
        try:
            d = date(y, b.month, b.day)
        except ValueError:
            continue
        best = min(best, abs((d - today).days))
    return best <= window_days


def safe_reply(prompt, birthday=None, today=None):
    """命中固定问法返回预设答案字符串；否则返回 None。

    birthday: 显式传入才启用生日祝福（如 "2000-12-19"），默认 None 不启用。
    today:    便于测试注入日期，默认取系统当天。
    """
    if not isinstance(prompt, str):
        return None
    q = prompt.strip()

    # 生日祝福：用户明确要求不要生日祝福，此分支已停用（保留函数以兼容接口）。
    # if _BIRTHDAY_PAT.search(q) and _near_birthday(birthday, today=today):
    #     return "生日快乐！愿你今天开开心心，岁岁都顺遂。"

    if _IDENTITY_PAT.search(q):
        return _IDENTITY

    return None
