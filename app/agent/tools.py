"""智能体可调用的工具。每个工具都操作当前 Case，返回可 JSON 序列化的结果。"""
from __future__ import annotations

from engine.metrics import compute_metrics
from engine.risk import assess_risk
from engine.treatment import propose_plan
from engine.visual import suggest_disc_centre
from report.builder import build_report

from .knowledge import search_knowledge

import time

TOOL_CN = {"locate_optic_disc": "视盘自动定位", "segment_optic_disc": "PSTF-Net 分割与指标计算",
           "update_patient_info": "记录患者信息", "assess_glaucoma_risk": "风险分层评估",
           "search_knowledge": "检索医学知识库", "generate_report": "生成筛查报告",
           "propose_treatment_plan": "阶梯诊疗方案（指南规则）"}


def summarize(name: str, r: dict) -> str:
    """工具结果的一句话摘要（界面步骤卡片用）。"""
    if "error" in r:
        return r["error"]
    if name == "segment_optic_disc":
        if not r.get("ok"):
            return r.get("reason", "")
        return f"vCDR {r['vCDR']} · ISNT {'满足' if r['isnt_rule_satisfied'] else '不满足' if r['isnt_rule_satisfied'] is False else '—'} · {r['inference_ms']} ms"
    if name == "assess_glaucoma_risk":
        return f"{r['风险等级']} · {r['总分']} 分"
    if name == "propose_treatment_plan":
        return ("假设推演 · " if r.get("假设条件") else "") + r["阶段"] + (f" · {r['当前层级']}" if r.get("当前层级") else "") + \
            (f" · 缺 {len(r['尚缺信息'])} 项信息" if r.get("尚缺信息") else "")
    if name == "update_patient_info":
        m = {"age": "年龄", "iop": "眼压", "family_history": "家族史", "high_myopia": "高度近视", "note": "备注"}
        m.update(PLAN_FIELDS_CN)
        return "、".join(m.get(k, k) for k in r["patient_info"]) or "无"
    if name == "search_knowledge":
        return "命中：" + "、".join(x["条目"] for x in r["results"])
    if name == "locate_optic_disc":
        return f"{r['method']} → ({r['suggested_centre_px'][0]}, {r['suggested_centre_px'][1]})"
    if name == "generate_report":
        return r["report"]
    return ""

PLAN_FIELDS_CN = {"confirmed": "已确诊", "angle": "房角类型", "vf_md": "视野MD", "n_meds": "在用药物数",
                  "iop_baseline": "基线眼压", "asthma_copd": "哮喘/慢阻肺", "cardiac_contra": "心动过缓/传导阻滞/心衰",
                  "cataract": "白内障", "prior_lpi": "已行LPI", "acute_symptoms": "急性发作症状"}
PATIENT_KEYS = {"age", "iop", "family_history", "high_myopia", "note"} | set(PLAN_FIELDS_CN)
# 数值字段的合理范围；超出（包括大模型把"未提供"填成 0）一律不写入病例
VALID_RANGE = {"age": (1, 120), "iop": (1, 80), "iop_baseline": (1, 80), "vf_md": (-40, 5), "n_meds": (0, 6)}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "locate_optic_disc",
        "description": "用 AI 定位器找出视盘位置并在界面上标出，供医生在分割前查看确认。"
                       "（不调用也可以直接分割，分割工具内部会自动定位）",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "segment_optic_disc",
        "description": "运行 PSTF-Net 分割视盘和视杯，并计算杯盘比、四象限盘沿宽度、ISNT 规则等形态学指标。"
                       "视盘中心由 AI 定位器与医生点击互相校验确定（医生未点击时全自动）。所有指标数值只能来自本工具。",
        "parameters": {"type": "object", "properties": {
            "tta": {"type": "boolean", "description": "是否使用 4 向翻转测试时增强提高精度（约慢 2 倍），默认 true"},
        }}}},
    {"type": "function", "function": {
        "name": "update_patient_info",
        "description": "记录用户在对话中提供的患者临床信息。只填写用户明确说过的字段，未提及的不要猜。",
        "parameters": {"type": "object", "properties": {
            "age": {"type": "integer", "description": "年龄（岁）"},
            "iop": {"type": "number", "description": "眼压，单位 mmHg"},
            "family_history": {"type": "boolean", "description": "是否有青光眼家族史"},
            "high_myopia": {"type": "boolean", "description": "是否高度近视"},
            "note": {"type": "string", "description": "其他病史或主诉"},
            "confirmed": {"type": "boolean", "description": "医生是否已确诊青光眼（只有医生明确说已确诊才填 true）"},
            "angle": {"type": "string", "enum": ["开角", "闭角"], "description": "房角镜检查结果"},
            "vf_md": {"type": "number", "description": "视野检查 MD 值（dB，通常为负数）"},
            "n_meds": {"type": "integer", "description": "目前在用的降眼压药物种数，未用药为 0"},
            "iop_baseline": {"type": "number", "description": "治疗前基线眼压 mmHg（已用药患者）"},
            "asthma_copd": {"type": "boolean", "description": "是否有哮喘或严重慢阻肺"},
            "cardiac_contra": {"type": "boolean", "description": "是否有心动过缓、二至三度房室传导阻滞或心衰"},
            "cataract": {"type": "boolean", "description": "是否合并白内障"},
            "prior_lpi": {"type": "boolean", "description": "是否已行激光周边虹膜切开术"},
            "acute_symptoms": {"type": "boolean", "description": "是否有眼痛、头痛、恶心、虹视、视力骤降等急性发作症状"},
        }}}},
    {"type": "function", "function": {
        "name": "assess_glaucoma_risk",
        "description": "基于分割指标和已记录的患者信息，按透明规则给出青光眼筛查风险分层和逐项评分依据。"
                       "必须先完成 segment_optic_disc。",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "search_knowledge",
        "description": "检索本地青光眼医学知识库（杯盘比、ISNT、眼压、危险因素、检查、治疗常识、系统局限）。"
                       "回答医学科普类问题前应先检索，只依据检索结果回答。",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "检索问题或关键词"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "propose_treatment_plan",
        "description": "按中国青光眼指南 2020 等公开指南的透明规则，生成阶梯式辅助诊疗方案"
                       "（药物/激光 → 联合用药 → 小梁切除等手术），含目标眼压、用药禁忌、依据来源；"
                       "信息不足时返回'尚缺信息'，你必须据此向医生逐项追问，不得自行补全。"
                       "医生询问怎么治疗、用什么药、要不要手术时调用。"
                       "医生问'如果……会怎样'这类假设时，把假设值放进 what_if，不要写入病例。",
        "parameters": {"type": "object", "properties": {
            "what_if": {"type": "object", "description": "仅用于假设推演的临时覆盖值，不修改病例",
                        "properties": {"iop": {"type": "number"}, "n_meds": {"type": "integer"},
                                       "vf_md": {"type": "number"}, "iop_baseline": {"type": "number"},
                                       "angle": {"type": "string", "enum": ["开角", "闭角"]},
                                       "prior_lpi": {"type": "boolean"}}}}}}},
    {"type": "function", "function": {
        "name": "generate_report",
        "description": "生成本次筛查的图文报告（含原图、分割叠加图、指标表、风险评分明细和你撰写的结论）。"
                       "应在完成分割和风险评估后、用户要求出报告时调用。",
        "parameters": {"type": "object", "properties": {
            "conclusion": {"type": "string",
                           "description": "给医生看的筛查结论与建议（200 字以内），引用的数值必须来自工具结果"}},
            "required": ["conclusion"]}}},
]


class ToolBox:
    def __init__(self, segmenter, llm_name_getter):
        self.segmenter = segmenter
        self.llm_name = llm_name_getter
        self.listener = None          # 可选回调 listener(event: dict)，用于界面实时展示步骤

    def _emit(self, **ev):
        if self.listener is not None:
            self.listener(ev)

    def call(self, case, name: str, args: dict) -> dict:
        fn = getattr(self, "t_" + name, None)
        self._emit(type="tool_start", tool=name, label=TOOL_CN.get(name, name), args=args or {})
        t0 = time.perf_counter()
        if fn is None:
            result = {"error": f"未知工具 {name}"}
        else:
            try:
                result = fn(case, **(args or {}))
            except TypeError as e:
                result = {"error": f"参数错误：{e}"}
        case.tool_log.append({"tool": name, "args": args, "result": result})
        self._emit(type="tool_end", tool=name, label=TOOL_CN.get(name, name), ok="error" not in result,
                   summary=summarize(name, result), ms=round((time.perf_counter() - t0) * 1000))
        return result

    # ------------------------------------------------------------------
    def t_locate_optic_disc(self, case):
        if case.image is None:
            return {"error": "尚未上传眼底图像"}
        seg = self.segmenter
        x = seg.preprocess(case.image).to(seg.device)
        loc = seg.locator.locate(x) if seg.locator is not None else None
        W0, H0 = case.image.size
        if loc is not None:
            px, py = loc["centre"][0] * (W0 - 1) / 255, loc["centre"][1] * (H0 - 1) / 255
            method = "AI 定位器（VM-UNet）"
        else:
            px, py = suggest_disc_centre(case.image)
            method = "亮度启发式（AI 定位器未找到视盘）"
        case.click, case.click_source = (px, py), "自动建议"
        case.reset_analysis()
        return {"suggested_centre_px": [round(px), round(py)], "method": method,
                "note": "已在界面上以红色十字标出，请医生核对；若不对可直接在图上重新点击"}

    def t_segment_optic_disc(self, case, tta: bool = True):
        if case.image is None:
            return {"error": "尚未上传眼底图像"}
        click = case.click if case.click_source == "医生点击" else None
        heur = suggest_disc_centre(case.image)
        fallback = case.click if case.click_source == "自动建议" else heur
        seg = self.segmenter.segment(case.image, click_xy=click, fallback_xy=fallback, tta=tta, check_xy=heur)
        case.seg = seg
        case.metrics = compute_metrics(seg.label_map)
        case.risk = None
        case.report_path, case.review, case.conclusion = None, None, ""   # 旧报告随之失效
        d = seg.decision or {}
        out = {"centre_decision": d.get("decision"), "centre_needs_review": bool(d.get("warning")),
               "click_vs_ai_distance_px": d.get("agree_px"), "refined_steps": seg.refine_steps,
               "inference_ms": round(seg.elapsed_ms), "model": "PSTF-Net (" + self.segmenter.ckpt_name + ")"}
        out.update(case.metrics)
        if case.quality and case.quality.get("issues"):
            out["image_quality_issues"] = case.quality["issues"]
        return out

    def t_update_patient_info(self, case, **fields):
        ok, rejected = {}, {}
        for k, v in fields.items():
            if k not in PATIENT_KEYS or v is None or v == "":
                continue
            lo_hi = VALID_RANGE.get(k)
            if lo_hi and not (isinstance(v, (int, float)) and not isinstance(v, bool) and lo_hi[0] <= v <= lo_hi[1]):
                rejected[k] = v                       # 大模型常把"没提到"填成 0，不能写进病例
                continue
            ok[k] = v
        case.patient.update(ok)
        case.risk = None
        out = {"patient_info": dict(case.patient)}
        if rejected:
            out["rejected"] = {PLAN_FIELDS_CN.get(k, {"age": "年龄", "iop": "眼压"}.get(k, k)): v for k, v in rejected.items()}
            out["note"] = "以上字段数值不合理或医生未提供，未写入病例；医生没说过的字段不要填写"
        return out

    def t_assess_glaucoma_risk(self, case):
        if not case.metrics or not case.metrics.get("ok"):
            return {"error": "还没有有效的分割结果，请先调用 segment_optic_disc"}
        case.risk = assess_risk(case.metrics, case.patient)
        return case.risk

    def t_propose_treatment_plan(self, case, what_if: dict | None = None):
        p = dict(case.patient)
        if what_if:
            # 假设值落在未用药状态时，病例里的当前眼压才是基线；已用药的假设要保留真实基线
            if "iop_baseline" not in p and p.get("n_meds") == 0 and "iop" in p:
                p["iop_baseline"] = p["iop"]
            p.update({k: v for k, v in what_if.items() if k in PATIENT_KEYS and v is not None})
        r = propose_plan(case.metrics if case.metrics and case.metrics.get("ok") else None, p)
        if what_if:
            r["假设条件"] = what_if
            r["说明"] = "假设推演结果，病例信息未修改"
        return r

    def t_search_knowledge(self, case, query: str):
        return {"results": search_knowledge(query)}

    def t_generate_report(self, case, conclusion: str):
        if case.seg is None:
            return {"error": "还没有分割结果，无法生成报告"}
        if case.risk is None:
            case.risk = assess_risk(case.metrics, case.patient)
        case.conclusion = conclusion
        case.review = None
        path = build_report(case, conclusion, llm_name=self.llm_name())
        case.report_path = str(path)
        return {"report": path.name, "status": "待医生复核签发",
                "note": "报告草稿已生成；须由医生在界面上复核（可修改结论）并签发后才为正式报告"}
