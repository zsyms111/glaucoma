"""数值溯源校验（防大模型编造数值）。

两道检查：
  1. 出处检查：回答里的小数、以及带单位的整数（mmHg / 岁 / 分 / dB / % / px / 种），
     必须能在本次会话的工具输出、医生输入、患者信息表、知识库或规则表中找到（允许四舍五入）。
  2. 指标绑定检查：紧跟在 vCDR / 垂直杯盘比 / 风险总分 等指标名后面的数，必须等于【当前】工具结果里
     这个指标的值。只做出处检查时，"vCDR 0.6"会因为 0.6 恰好是规则表里的阈值而被误判为"有出处"；
     医生手动重新分析后仍引用旧的 vCDR，也只有这一道能拦住。

返回每个数值在回答中的位置（spans），供界面逐个标注出处。
"""
from __future__ import annotations

import re

# 小数（可带负号）；或整数 + 单位。单位用前瞻，不计入数值本身。
# 注意 Python 的 \w 包含汉字，"眼压27" 里的 27 前面是汉字，所以边界只排除 ASCII 字母数字（T0010、Test400 之类）。
_UNITS = r"(?:\s*(?:mmHg|毫米汞柱|岁|分(?!钟)|dB|%|％|px|种))"
_B = r"(?<![A-Za-z0-9_.])"
_NUM_RE = re.compile(_B + r"-?\d+\.\d+(?![\d.])|" + _B + r"-?\d+(?=" + _UNITS + r")")

# 指标名 -> 取当前值的函数。名字按长度从长到短匹配，避免"杯盘比"抢先匹配"垂直杯盘比"。
_SEP = r"\s*(?:[（(][^）)\n]{0,14}[）)])?\s*(?:[:：=]|为|是|约|达到|仅)?\s*"


def _metric(key):
    return lambda case: (case.metrics or {}).get(key) if (case.metrics or {}).get("ok") else None


def _risk(key):
    return lambda case: (case.risk or {}).get(key)


BINDINGS = [
    (("vCDR", "垂直杯盘比", "垂直 CDR", "垂直CDR"), "vCDR", _metric("vCDR")),
    (("hCDR", "水平杯盘比", "水平 CDR", "水平CDR"), "hCDR", _metric("hCDR")),
    (("aCDR", "面积杯盘比", "面积 CDR", "面积CDR"), "aCDR", _metric("aCDR")),
    (("最窄盘沿", "最小盘沿比", "min_rim_ratio"), "最窄盘沿比", _metric("min_rim_ratio")),
    (("风险总分", "风险评分", "总分"), "风险总分", _risk("总分")),
]
_RANGE_AFTER = re.compile(r"\s*(?:[-–—~～至到≤<>≥]|分|以[上下])")
_BIND_RE = [(re.compile("(?:" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + ")" + _SEP
                        + r"(-?\d+(?:\.\d+)?)"), label, get) for names, label, get in BINDINGS]


def _collect_numbers(obj, out: dict, source: str):
    """把 obj 中出现的所有数值登记到 out[value] = source（先登记者优先），负数同时登记绝对值。"""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.setdefault(float(obj), source)
        out.setdefault(abs(float(obj)), source)
    elif isinstance(obj, str):
        for m in re.findall(r"\d+(?:\.\d+)?", obj):
            out.setdefault(float(m), source)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, out, source)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, out, source)


def _known_numbers(case) -> dict:
    from engine.risk import RULEBOOK
    from engine.treatment import PLANBOOK
    from .knowledge import KNOWLEDGE
    from .tools import TOOL_CN
    known: dict = {}
    # 出处优先级：真正"算出"数值的工具优先（分割 > 风险 > 其他），同一工具取最新一次结果
    order = {"segment_optic_disc": 0, "assess_glaucoma_risk": 1}
    for t in sorted(reversed(case.tool_log), key=lambda t: order.get(t["tool"], 2)):
        _collect_numbers(t["result"], known, TOOL_CN.get(t["tool"], t["tool"]))
        _collect_numbers(t.get("args"), known, TOOL_CN.get(t["tool"], t["tool"]) + "（参数）")
    _collect_numbers([m["text"] for m in case.chat_log if m["role"] == "user"], known, "医生输入")
    _collect_numbers(case.patient, known, "患者信息表")
    _collect_numbers([k["content"] for k in KNOWLEDGE], known, "医学知识库")
    _collect_numbers(RULEBOOK, known, "风险评分规则")
    _collect_numbers(PLANBOOK, known, "诊疗方案规则")
    for v, src in list(known.items()):                # 允许百分数写法：0.62 -> 62.0
        known.setdefault(round(v * 100, 1), src)
    return known


def _same(true_value, shown: str) -> bool:
    """shown 是 true_value 按其小数位数四舍五入后的写法（或完全相等）。"""
    v = float(shown)
    dec = len(shown.split(".")[1]) if "." in shown else 0
    return abs(true_value - v) < 1e-9 or abs(round(true_value, dec) - v) < 1e-9


def fact_check(reply: str, case) -> dict:
    known = _known_numbers(case)
    spans, verified, unverified, mismatch = [], [], [], []
    bound = {}                                        # 数值起始位置 -> (指标名, 当前值)
    for rx, label, get in _BIND_RE:
        for m in rx.finditer(reply):
            cur = get(case)
            # "vCDR 0.6–0.7 加 2 分""vCDR 0.6≤0.651""vCDR 2 分"是规则区间 / 分值，不是在报这个指标的值
            if cur is not None and not _RANGE_AFTER.match(reply, m.end(1)):
                bound[m.start(1)] = (label, cur, m.end(1))
    found = {m.start(): m.end() for m in _NUM_RE.finditer(reply)}
    for a, (_, _, b) in bound.items():               # 指标名后的无单位整数（"总分 4"）也要检查
        found.setdefault(a, b)
    for a in sorted(found):
        b = found[a]
        s = reply[a:b]
        if a in bound:
            label, cur, _ = bound[a]
            if _same(cur, s):
                src = f"{label} = {cur}（当前分析结果）"
                verified.append({"text": s, "source": src})
                spans.append({"start": a, "end": b, "status": "ok", "source": src})
            else:
                note = f"与当前结果不符：{label} = {cur}"
                mismatch.append({"text": s, "metric": label, "actual": cur})
                spans.append({"start": a, "end": b, "status": "bad", "source": note})
            continue
        v = abs(float(s))
        src = next((src for k, src in known.items() if abs(k - v) < 1e-9), None) or \
            next((src for k, src in known.items() if _same(k, s.lstrip("-"))), None)
        if src:
            verified.append({"text": s, "source": src})
            spans.append({"start": a, "end": b, "status": "ok", "source": src})
        else:
            unverified.append(s)
            spans.append({"start": a, "end": b, "status": "bad", "source": "未在工具结果中找到，请核对"})
    return {"checked": len(spans), "verified": verified, "unverified": unverified,
            "mismatch": mismatch, "spans": spans}


def correction_prompt(fc: dict) -> str | None:
    """校验不通过时，给大模型的自我修正指令；通过则返回 None。"""
    items = [f"「{x}」找不到出处" for x in dict.fromkeys(fc["unverified"])]
    items += [f"「{x['text']}」写成了{x['metric']}，但当前{x['metric']} = {x['actual']}" for x in fc["mismatch"]]
    if not items:
        return None
    return ("[系统数值校验] 你上一条回答中：" + "；".join(items) + "。"
            "请只使用工具结果、医生输入或知识库中的数值，重新写出完整回答（必要时可重新调用工具）；"
            "不要在回答里提到本次校验。")
