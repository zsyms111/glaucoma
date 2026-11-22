"""透明的规则化青光眼风险分层（筛查参考，不构成诊断）。

每一条规则都给出"依据的数值、阈值、加分"，智能体只能引用这里的结论，
不能自行编造分数。阈值采用眼科筛查中通用的经验值，并在界面中标注"需医生复核"。
"""
from __future__ import annotations


# 评分规则全文（供数值溯源：回答中引用阈值时可追溯到这里）
RULEBOOK = ("vCDR ≥ 0.7 加3分；0.6 ≤ vCDR < 0.7 加2分；0.5 ≤ vCDR < 0.6 加1分；ISNT 不满足加1分；"
            "盘沿/视盘半径 < 0.1 加2分；眼压 > 21 mmHg 加2分；年龄 ≥ 60 岁加1分；家族史加1分；高度近视加1分；"
            "vCDR ≥ 0.7 或总分 ≥ 5 为高风险；总分 ≥ 3 为中风险；其余为低风险")


def assess_risk(metrics: dict, patient: dict | None = None) -> dict:
    patient = patient or {}
    items = []

    def add(name, value, rule, points):
        items.append({"因素": name, "数值": value, "规则": rule, "加分": points})

    vcdr = metrics.get("vCDR")
    if vcdr is not None:
        if vcdr >= 0.7:
            add("垂直杯盘比", vcdr, "vCDR ≥ 0.7", 3)
        elif vcdr >= 0.6:
            add("垂直杯盘比", vcdr, "0.6 ≤ vCDR < 0.7", 2)
        elif vcdr >= 0.5:
            add("垂直杯盘比", vcdr, "0.5 ≤ vCDR < 0.6", 1)
        else:
            add("垂直杯盘比", vcdr, "vCDR < 0.5", 0)

    if metrics.get("isnt_rule_satisfied") is False:
        v = metrics.get("isnt_violations") or []
        add("ISNT 规则", "不满足", ("应为 下≥上≥鼻≥颞，实际 " + "、".join(v)) if v else "盘沿顺序不符合 ISNT", 1)
    mr = metrics.get("min_rim_ratio")
    if mr is not None and mr < 0.1:
        add("最窄盘沿", mr, "盘沿/视盘半径 < 0.1（盘沿明显变窄）", 2)

    iop = patient.get("iop")
    if iop is not None:
        if iop > 21:
            add("眼压", f"{iop} mmHg", "眼压 > 21 mmHg（高于统计学正常上限）", 2)
        else:
            add("眼压", f"{iop} mmHg", "眼压 ≤ 21 mmHg", 0)
    age = patient.get("age")
    if age is not None and age >= 60:
        add("年龄", age, "年龄 ≥ 60 岁", 1)
    if patient.get("family_history"):
        add("家族史", "有", "一级亲属青光眼家族史", 1)
    if patient.get("high_myopia"):
        add("高度近视", "有", "高度近视", 1)

    score = sum(i["加分"] for i in items)
    if (vcdr is not None and vcdr >= 0.7) or score >= 5:
        level, advice = "高风险", "建议尽快转诊眼科，完善眼压、视野、OCT(RNFL) 检查"
    elif score >= 3:
        level, advice = "中风险", "建议 1–3 个月内眼科复查，结合眼压与视野评估"
    else:
        level, advice = "低风险", "建议常规年度眼底检查"

    missing = [k for k, n in (("iop", "眼压"), ("age", "年龄"), ("family_history", "家族史"))
               if k not in patient]
    return {
        "风险等级": level,
        "总分": score,
        "处理建议": advice,
        "评分明细": items,
        "缺失信息": [dict(iop="眼压", age="年龄", family_history="家族史")[k] for k in missing],
        "声明": "本结果为 AI 辅助筛查参考，不构成诊断，须由眼科医生结合临床检查确认",
    }
