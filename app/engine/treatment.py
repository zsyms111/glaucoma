"""透明的阶梯式辅助诊疗方案（参考，不构成医嘱）。

与 risk.py 同样的原则：每一步都写明"依据什么信息、落在哪一级、出自哪份指南"，
智能体只能转述这里的结论，不能自行开药或编造剂量。

关键前提（也是本模块首先检查的）：眼底照片只能提示视神经结构改变，决定治疗路径的
三项信息 —— 房角开闭（房角镜）、视功能损害程度（视野 MD）、基线眼压 —— 照片里都没有，
缺哪项就明确列出，由智能体向医生追问。医生未确诊青光眼前只给"确诊前检查"，不给治疗方案。
"""
from __future__ import annotations

# 依据来源（逐条核实过原文或官方摘要；不在此列表中的内容不得写进方案）
REFS = {
    "CN2020": "中华医学会眼科学分会青光眼学组, 中国医师协会眼科医师分会青光眼学组. 中国青光眼指南（2020年）. 中华眼科杂志, 2020, 56(8): 573-586",
    "AAO_POAG": "Gedde SJ, et al. Primary Open-Angle Glaucoma Preferred Practice Pattern®. Ophthalmology（AAO 2020 版，2020-11 在线发表）",
    "AAO_PACD": "Gedde SJ, Chen PP, Muir KW, et al. Primary Angle-Closure Disease Preferred Practice Pattern®. Ophthalmology, 2021, 128(1): P30-P70",
    "LiGHT": "Gazzard G, et al. Selective laser trabeculoplasty versus eye drops for first-line treatment of ocular hypertension and glaucoma (LiGHT). Lancet, 2019, 393(10180): 1505-1516",
    "TAGS": "King AJ, et al. Primary trabeculectomy for advanced glaucoma: pragmatic multicentre randomised controlled trial (TAGS). BMJ, 2021, 373: n1014",
    "HPA": "Hodapp E, Parrish RK, Anderson DR. 青光眼视野分期标准. St. Louis: CV Mosby, 1993: 52-61",
    "TIMOLOL": "噻吗洛尔滴眼液说明书（FDA，Timoptic NDA 18086）禁忌证",
}

# 规则全文（供数值溯源）
PLANBOOK = ("视野 MD ≥ -6 dB 为早期，-6 至 -12 dB 为中期，< -12 dB 为晚期；"
            "早期目标眼压 < 21 mmHg 且较基线至少降低 20%；中期 < 18 mmHg 且至少降低 30%；晚期可能需要更低；"
            "开角型：前列腺素类单药或 SLT 起始 → 换药/联合用药 → 联合用药仍未达标行滤过性手术（小梁切除术等）；"
            "闭角型：首选激光周边虹膜切开术 → 仍高且有视神经损伤加用药物 → 仍控制不住行复合式小梁切除术")

DISCLAIMER = "本方案为依据公开指南生成的辅助参考，不构成医嘱；治疗决策须由眼科医生结合完整检查和患者意愿作出"


def _stage(md):
    if md is None:
        return None
    if md >= -6:
        return "早期"
    if md >= -12:
        return "中期"
    return "晚期"


def _target(stage, baseline):
    """按中国指南 2020 计算初始目标眼压上限（mmHg）。只用乘法与比较，不做除法。"""
    if stage is None:
        return None
    if stage == "早期":
        cap, keep, rule = 21.0, 0.8, "早期：< 21 mmHg 且较基线至少降低 20%"
    else:
        cap, keep, rule = 18.0, 0.7, "中期：< 18 mmHg 且较基线至少降低 30%"
    out = {"规则": rule, "依据": "CN2020 [Ⅱ,D]"}
    if stage == "晚期":
        out["规则"] = "晚期：指南要求可能需要比中期（< 18 mmHg 且降低 30%）更低，由医生个体化确定"
        out["依据"] = "CN2020 [Ⅰ,D]"
    if baseline is None:
        out["目标上限_mmHg"] = None
        out["说明"] = f"缺少治疗前基线眼压，只能给绝对上限 {cap:g} mmHg"
    else:
        by_pct = round(baseline * keep, 1)
        v = round(min(cap, by_pct), 1)
        out["目标上限_mmHg"] = v
        # 中间值一并给出，大模型解释计算过程时不必自己算（自己算出的数无法溯源）
        out["按降幅计算_mmHg"] = by_pct
        out["需降低至少_mmHg"] = round(baseline - by_pct, 1)
        out["说明"] = f"基线 {baseline:g} mmHg × {keep:g} = {by_pct:g} mmHg，与 {cap:g} mmHg 取较低者" +             ("，且晚期应更低" if stage == "晚期" else "")
    return out


def propose_plan(metrics: dict | None, patient: dict | None) -> dict:
    p = patient or {}
    m = metrics or {}
    missing, exams, cautions = [], [], []

    # 0. 急症优先：疑似急性房角关闭发作不走任何阶梯
    if p.get("acute_symptoms"):
        return {"阶段": "急诊", "当前建议": "疑似急性房角关闭发作（眼痛、头痛、恶心、虹视或视力骤降），应立即转诊眼科急诊处理",
                "阶梯方案": [], "尚缺信息": [], "需完善检查": [], "用药注意": [],
                "依据来源": [REFS["CN2020"], REFS["AAO_PACD"]], "声明": DISCLAIMER}

    # 1. 眼底照片给出的结构线索（只作提示）
    vcdr, mr = m.get("vCDR"), m.get("min_rim_ratio")
    struct = []
    if vcdr is not None and vcdr >= 0.6:
        struct.append(f"vCDR {vcdr} ≥ 0.6")
    if mr is not None and mr < 0.1:
        struct.append(f"最窄盘沿 {mr} < 0.1")
    if m.get("isnt_rule_satisfied") is False:
        struct.append("ISNT 规则不满足")
    struct_txt = ("眼底照片提示可疑青光眼性视神经改变（" + "、".join(struct) + "）") if struct \
        else "眼底照片未见明显可疑视神经改变（仍需结合其他检查）"

    angle, md = p.get("angle"), p.get("vf_md")
    n_meds = p.get("n_meds")
    stage = _stage(md)
    iop = p.get("iop")
    baseline = p.get("iop_baseline")
    if baseline is None and iop is not None and n_meds == 0:
        baseline = iop                          # 未用药时当前眼压即基线

    if angle is None:
        missing.append("房角类型（开角 / 闭角，需房角镜检查）—— 两类治疗路径完全不同")
        exams.append("房角镜检查")
    if md is None:
        missing.append("视野 MD 值（决定早/中/晚期与目标眼压）")
        exams.append("标准自动视野检查")
    if iop is None:
        missing.append("眼压")
        exams.append("眼压测量（必要时测昼夜眼压曲线）")
    if n_meds is None:
        missing.append("目前在用的降眼压药物种数（未用药填 0）")
    elif n_meds > 0 and baseline is None:
        missing.append("治疗前基线眼压（已在用药，当前眼压不能当作基线）")
    exams.append("OCT 测量视网膜神经纤维层厚度")

    base = {"房角类型": angle or "未知", "病情分期": stage or "未分期（无视野结果）",
            "分期依据": ("视野 MD " + f"{md:g}" + " dB（仅按 MD 分期，完整 Hodapp 标准还需看模式偏差点数，需医生核对）") if md is not None else None,
            "结构提示": struct_txt, "用药注意": cautions, "尚缺信息": missing, "需完善检查": exams, "声明": DISCLAIMER}

    # 2. 未确诊：只给确诊前检查，不给治疗
    if not p.get("confirmed"):
        return {**base, "阶段": "确诊前评估", "阶梯方案": [],
                "当前建议": "尚未由医生确诊青光眼，暂不给出治疗方案；请先完善上述检查，确诊后告诉我诊断、房角类型和视野 MD，即可生成阶梯方案",
                "依据来源": [REFS["CN2020"]]}

    if angle is None:
        return {**base, "阶段": "信息不足", "阶梯方案": [],
                "当前建议": "已确诊，但房角类型未知：开角型从药物/SLT 起步，闭角型从激光周边虹膜切开起步，请先告诉我房角镜结果",
                "依据来源": [REFS["CN2020"]]}

    # 3. 用药禁忌（β 受体阻滞剂是最常见的二线药）
    if p.get("asthma_copd") or p.get("cardiac_contra"):
        why = "、".join(n for k, n in (("asthma_copd", "哮喘/严重慢阻肺"), ("cardiac_contra", "心动过缓/二至三度房室传导阻滞/心衰"))
                       if p.get(k))
        cautions.append(f"患者有{why}：避免使用 β 受体阻滞剂类滴眼液（如噻吗洛尔），滴眼后可全身吸收（TIMOLOL）")
    elif p.get("asthma_copd") is None and p.get("cardiac_contra") is None:
        cautions.append("加用 β 受体阻滞剂（如噻吗洛尔）前须确认无哮喘、严重慢阻肺、心动过缓、房室传导阻滞、心衰（TIMOLOL）")

    target = _target(stage, baseline)
    at_target = None
    if target and target.get("目标上限_mmHg") is not None and iop is not None and n_meds:
        at_target = iop < target["目标上限_mmHg"] if stage != "晚期" else None

    refs = [REFS["CN2020"]]
    if angle == "开角":
        ladder = [
            {"层级": "① 药物 / 激光起始", "措施": "前列腺素类滴眼液单药（一线首选）；或选择性激光小梁成形术（SLT）作为起始治疗",
             "适用": "新确诊、尚未治疗", "依据": "CN2020（前列腺素类为一线；SLT 可首选，但中国人群高质量证据尚缺）；AAO_POAG；LiGHT"},
            {"层级": "② 换药 / 联合用药", "措施": "单药无效则换药；有效但未达目标眼压则联合（β 受体阻滞剂、碳酸酐酶抑制剂、α2 受体激动剂等）；可补充 SLT",
             "适用": "已用药但未达目标眼压", "依据": "CN2020 药物治疗流程；AAO_POAG"},
            {"层级": "③ 手术", "措施": "滤过性手术（小梁切除术）或微创抗青光眼手术",
             "适用": "联合用药仍未达目标眼压，或视野持续进展", "依据": "CN2020（联合用药仍不达标应改激光或手术）"},
        ]
        refs += [REFS["AAO_POAG"], REFS["LiGHT"]]
        if n_meds is None or n_meds == 0:
            cur = 0
            advice = "处于起始阶段：建议从前列腺素类滴眼液单药或 SLT 开始，按目标眼压定期复查"
            if stage == "晚期":
                advice += "；晚期患者也可与患者讨论直接行小梁切除术（TAGS 试验：与起始用药相比生活质量相近、眼压更低）"
                refs.append(REFS["TAGS"])
        elif at_target is True:
            cur = 0 if n_meds == 1 else 1
            advice = f"当前眼压 {iop:g} mmHg 已低于目标上限，维持现方案并定期复查视野与 OCT"
        elif n_meds >= 2:
            cur = 2
            advice = f"已联合 {n_meds} 种药物" + (f"，当前眼压 {iop:g} mmHg 未达目标上限" if at_target is False else "") + \
                     "：按指南应考虑激光补充或滤过性手术（小梁切除术），请评估手术条件"
        else:
            cur = 1
            advice = "单药治疗" + (f"后眼压 {iop:g} mmHg 仍未达目标上限" if at_target is False else "中") + \
                     "：按指南先换药或联合第二种药物，也可补充 SLT"
    else:  # 闭角
        ladder = [
            {"层级": "① 激光 / 晶状体手术", "措施": "激光周边虹膜切开术（LPI）或手术周边虹膜切除术；合并白内障者首选白内障摘除 + 人工晶状体植入联合房角分离术",
             "适用": "房角关闭、未行过 LPI", "依据": "CN2020 [Ⅰ,D]；AAO_PACD"},
            {"层级": "② 药物", "措施": "LPI 后眼压仍高且已有视神经损伤：加用降眼压药物，暂不急于滤过手术",
             "适用": "已行 LPI，眼压仍高", "依据": "CN2020"},
            {"层级": "③ 手术", "措施": "复合式小梁切除术（或青光眼引流装置植入）",
             "适用": "联合用药仍控制不住眼压，或视神经损伤继续加重", "依据": "CN2020 [Ⅰ,D]"},
        ]
        refs.append(REFS["AAO_PACD"])
        if not p.get("prior_lpi"):
            cur = 0
            advice = ("合并白内障：建议首选白内障摘除 + 人工晶状体植入联合房角分离术" if p.get("cataract")
                      else "尚未行 LPI：建议首选激光周边虹膜切开术，解除瞳孔阻滞")
            if p.get("cataract") is None:
                missing.append("是否合并白内障（闭角型合并白内障时首选晶状体手术）")
        elif n_meds and n_meds >= 2 and at_target is not True:
            cur = 2
            advice = f"已行 LPI 且联合 {n_meds} 种药物仍未控制：按指南建议复合式小梁切除术"
        else:
            cur = 1
            advice = "已行 LPI：若眼压仍高且有视神经损伤，加用降眼压药物并密切随访"
    for i, step in enumerate(ladder):
        step["当前"] = i == cur
    if md is not None:
        refs.append(REFS["HPA"])
    if cautions:
        refs.append(REFS["TIMOLOL"])
    return {**base, "阶段": "治疗方案参考", "目标眼压": target, "阶梯方案": ladder, "当前层级": ladder[cur]["层级"],
            "当前建议": advice, "依据来源": refs}
