"""青光眼筛查智能体：DeepSeek 负责理解与规划，本地工具负责计算。

设计要点
  1. 工具调用循环：模型自主决定调用哪些工具、调用顺序，直到给出最终回答。
  2. 数值溯源校验（factcheck.py）：最终回答里的数值必须能找到出处，指标名后的数必须等于当前结果；
     不通过时先让大模型自我修正一轮，仍不通过的在界面上标红，防止大模型编造指标。
  3. 离线兜底：没有 API Key、断网或余额不足时（网络抖动先重试一次），自动切换为本地固定流程 + 模板化回答，分割功能不受影响。
  4. 上下文压缩：同一工具的旧结果只保留一句摘要（最新一次保留全文），对话越长越慢、越贵的问题因此受控。
"""
from __future__ import annotations

import json
import re

from .factcheck import correction_prompt, fact_check
from .llm import DeepSeekClient, LLMError
from .tools import TOOL_SCHEMAS, ToolBox, summarize

SYSTEM_PROMPT = """你是"青光眼筛查智能助手"，服务对象是基层医院的医生。你通过调用工具完成眼底彩照的青光眼筛查分析。

工作规则：
1. 所有检查数值（杯盘比、盘沿宽度、风险分数等）只能来自工具返回结果，严禁自行估计或编造数值。
2. 用户提到年龄、眼压、家族史、高度近视等信息时，先调用 update_patient_info 记录，再做风险评估。
3. 用户要求分析图像时直接调用 segment_optic_disc（医生没点击也可以，工具会自动定位）。若结果中 centre_needs_review 为 true，要提醒医生核对界面上的中心点位置。
4. 分割完成后应调用 assess_glaucoma_risk，并用通俗的中文解释关键指标的含义，指出缺失的临床信息。
   解释 ISNT 不满足时，以 isnt_violations 列出的顺序为准（正常应为 下≥上≥鼻≥颞，颞侧最薄本身是正常的）。
5. 回答医学知识问题前先调用 search_knowledge，只依据检索结果回答；知识库没有的内容要如实说明。
6. 若工具返回 quality_warnings 或 error，要明确告诉医生，不要掩盖。
7. 你给出的是筛查参考，不是诊断。结论中必须提醒需由眼科医生结合眼压、视野、OCT 等检查确认。
8. 回答简洁、分点，使用中文，不使用 Markdown 表格；不要在回答里写工具的英文字段名（如 centre_needs_review、isnt_violations），改用中文说法。
9. 医生问怎么治疗、用什么药、要不要激光或手术时：先用 update_patient_info 记录对话里给出的诊断、房角类型、视野 MD、用药种数、
   哮喘/心脏病史等，再调用 propose_treatment_plan。按"当前层级"讲清楚为什么在这一级、什么情况下升到下一级；
   返回"尚缺信息"时逐项向医生追问（说明缺了它会影响什么），不要替医生假设。
   严禁给出工具结果里没有的药名、剂量或手术方式；方案是指南参考，最终由眼科医生决定。
10. 医生问"如果/假如……"时，那是假设，不是事实：不要调用 update_patient_info，
   而是把假设值放进 propose_treatment_plan 的 what_if 参数推演，并说明病例本身未改动。"""

MAX_STEPS = 8
MAX_CORRECTIONS = 1          # 数值校验不通过时，让大模型自我修正的最多轮数


def suggest_next(case) -> list:
    """根据会话状态推荐下一步追问（确定性规则，引导医生走完筛查流程）。"""
    if case.image is None:
        return ["青光眼筛查需要做哪些检查？", "这个系统能做什么、不能做什么？"]
    m, r = case.metrics, case.risk
    if not m:
        return ["帮我分析这张眼底图", "先帮我找一下视盘在哪里"]
    if not m.get("ok"):
        return ["为什么没有分割出视盘？"]
    out = []
    d = (case.seg.decision or {}) if case.seg else {}
    if d.get("warning"):
        out.append("为什么提示我核对中心点？")
    missing = [k for k, n in (("age", "年龄"), ("iop", "眼压"), ("family_history", "家族史")) if k not in case.patient]
    if missing:
        out.append("还需要补充哪些信息才能评估得更准？")
    if m.get("isnt_rule_satisfied") is False:
        out.append("ISNT 规则哪里不满足？这说明什么？")
    elif m.get("vCDR") is not None:
        out.append(f"垂直杯盘比 {m['vCDR']} 算高吗？")
    if r and r.get("风险等级") in ("高风险", "中风险"):
        if case.patient.get("confirmed"):
            out.append("按现在的情况该怎么治疗？")
        else:
            out.append("要定治疗方案还需要做哪些检查？")
    if r and not case.report_path:
        out.append("请生成筛查报告")
    elif case.report_path and not case.review:
        out.append("把结论改写成给患者看的通俗版本")
    return out[:3]


class GlaucomaAgent:
    def __init__(self, segmenter):
        self._listener = None
        self.llm = DeepSeekClient()
        self.tools = ToolBox(segmenter, lambda: self.llm_label)

    @property
    def llm_label(self) -> str:
        return f"DeepSeek {self.llm.model_name}" if self.llm.available else "离线模板（未配置大模型）"

    def reload_config(self):
        self.llm = DeepSeekClient()

    # ------------------------------------------------------------------
    def chat(self, case, user_text: str, listener=None) -> dict:
        """listener(event) 可选：实时接收 thinking / tool_start / tool_end 事件。"""
        self.tools.listener = listener
        self._listener = listener
        case.chat_log.append({"role": "user", "text": user_text})
        n_before, n_msg = len(case.tool_log), len(case.messages)
        mode, error, usage, corrected = "llm", None, {}, 0
        if self.llm.available:
            try:
                reply, usage, corrected = self._llm_loop(case, user_text)
            except LLMError as e:
                mode, error = "offline", str(e)
                # 回滚本轮未完成的对话，避免残缺的 tool_calls 破坏后续请求
                del case.messages[max(n_msg, 1):]            # 保留系统提示词
                reply = self._offline(case, user_text)
        else:
            mode = "offline"
            reply = self._offline(case, user_text)
        case.chat_log.append({"role": "assistant", "text": reply})
        self.tools.listener = self._listener = None
        return {
            "reply": reply,
            "mode": mode,
            "error": error,
            "trace": [{"tool": t["tool"], "args": t["args"], "result": t["result"]}
                      for t in case.tool_log[n_before:]],
            "fact_check": fact_check(reply, case),
            "corrected": corrected,
            "usage": usage,
            "suggestions": suggest_next(case),
        }

    def _llm_loop(self, case, user_text):
        if not case.messages:
            case.messages.append({"role": "system", "content": SYSTEM_PROMPT})
        state = []
        state.append("已上传图像" if case.image is not None else "尚未上传图像")
        state.append(f"视盘中心：{case.click_source}" if case.click else "医生尚未点击视盘中心")
        if case.metrics:
            state.append("已有分割结果")
        if case.manual_update and case.metrics and case.metrics.get("ok"):
            m = case.metrics
            state.append(f"医生已在界面上手动调整中心并重新分析，此前的指标作废，最新 vCDR={m['vCDR']}、"
                         f"hCDR={m['hCDR']}、aCDR={m['aCDR']}，如需详细指标请重新调用 segment_optic_disc")
            case.manual_update = False
        if case.patient:
            state.append("患者信息表：" + json.dumps(case.patient, ensure_ascii=False))
        case.messages.append({"role": "user", "content": f"[当前状态：{'；'.join(state)}]\n{user_text}"})
        self._compact(case)
        total, corrected = {}, 0
        for step in range(MAX_STEPS):
            if self._listener:
                self._listener({"type": "thinking", "step": step + 1})
            last = step == MAX_STEPS - 1
            if last:                                  # 步数用尽：禁止再调工具，强制基于已有结果作答
                case.messages.append({"role": "user", "content": "[系统] 工具调用步数已用完，请直接根据已有工具结果回答，"
                                                                 "没有把握的内容如实说明。"})
            resp = self.llm.chat(case.messages, tools=TOOL_SCHEMAS, on_text=self._on_text,
                                 tool_choice="none" if last else None)
            msg = resp["message"]
            for k, v in (resp.get("usage") or {}).items():
                if isinstance(v, int):
                    total[k] = total.get(k, 0) + v
            # 原样保存（含 reasoning_content），DeepSeek 要求工具调用场景下回传
            case.messages.append({k: v for k, v in msg.items() if v not in (None, "") or k == "content"})
            calls = msg.get("tool_calls") or []
            if not calls:
                reply = (msg.get("content") or "").strip()
                fix = correction_prompt(fact_check(reply, case)) if corrected < MAX_CORRECTIONS and not last else None
                if fix is None:
                    return reply, total, corrected
                corrected += 1
                if self._listener:
                    self._listener({"type": "text_reset", "reason": "数值校验未通过，正在自动修正"})
                case.messages.append({"role": "user", "content": fix})
                continue
            if self._listener and msg.get("content"):
                self._listener({"type": "text_reset", "reason": ""})   # 工具调用前的过渡语不作为最终回答
            for c in calls:
                try:
                    args = json.loads(c["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self.tools.call(case, c["function"]["name"], args)
                case.messages.append({"role": "tool", "tool_call_id": c["id"],
                                      "content": json.dumps(result, ensure_ascii=False)})
        return "（本轮工具调用步数已达上限，请换个问法或分步提问）", total, corrected

    def _on_text(self, delta: str):
        if self._listener:
            self._listener({"type": "text", "delta": delta})

    @staticmethod
    def _compact(case):
        """同一工具只保留最新一次结果的全文，更早的结果替换为一句摘要（不影响 reasoning_content 回传）。"""
        names = {}
        for m in case.messages:
            for c in m.get("tool_calls") or []:
                names[c["id"]] = c["function"]["name"]
        latest = {}
        for i, m in enumerate(case.messages):
            if m["role"] == "tool":
                latest[names.get(m["tool_call_id"])] = i
        for i, m in enumerate(case.messages):
            if m["role"] != "tool" or latest.get(names.get(m["tool_call_id"])) == i or                     m["content"].startswith('{"旧结果已压缩"'):
                continue
            name = names.get(m["tool_call_id"], "")
            try:
                brief = summarize(name, json.loads(m["content"]))
            except (ValueError, KeyError, TypeError):
                brief = ""
            m["content"] = json.dumps({"旧结果已压缩": brief, "说明": "已被后续调用取代，数值以最新结果为准"},
                                      ensure_ascii=False)

    # ------------------------------------------------------------------
    def _offline_plan(self, case) -> str:
        r = self.tools.call(case, "propose_treatment_plan", {})
        lines = ["（离线模式：以下为指南规则生成的阶梯方案，未经大模型润色）", f"阶段：{r['阶段']}。{r['当前建议']}。"]
        if r.get("目标眼压") and r["目标眼压"].get("目标上限_mmHg") is not None:
            lines.append(f"目标眼压上限：{r['目标眼压']['目标上限_mmHg']} mmHg（{r['目标眼压']['规则']}）。")
        for s in r.get("阶梯方案", []):
            lines.append(f"{'▶' if s['当前'] else '　'} {s['层级']}：{s['措施']}（适用：{s['适用']}）")
        for c in r.get("用药注意", []):
            lines.append("⚠ " + c)
        if r.get("尚缺信息"):
            lines.append("还需要您补充：" + "；".join(r["尚缺信息"]))
        lines.append(r["声明"])
        return "\n".join(lines)

    def _offline(self, case, text: str) -> str:
        """无大模型时的固定流程：抽取患者信息 -> 分割 -> 风险评估 -> 模板化说明。"""
        info = {}
        m = re.search(r"眼压\D{0,6}(\d{1,2}(?:\.\d)?)", text)
        if m:
            info["iop"] = float(m.group(1))
        m = re.search(r"(\d{1,3})\s*岁", text)
        if m:
            info["age"] = int(m.group(1))
        if "家族史" in text:
            info["family_history"] = not re.search(r"(无|没有|否认)[^，。,]{0,4}家族史", text)
        if "高度近视" in text:
            info["high_myopia"] = not re.search(r"(无|没有|不是)高度近视", text)
        if re.search(r"(已|已经)?确诊", text) and not re.search(r"(未|没有|尚未)确诊", text):
            info["confirmed"] = True
        for a in ("开角", "闭角"):
            if a in text:
                info["angle"] = a
        m = re.search(r"(?:MD|md|视野)\D{0,6}(-\d{1,2}(?:\.\d{1,2})?)", text)
        if m:
            info["vf_md"] = float(m.group(1))
        m = re.search(r"(\d)\s*种(?:降眼压)?(?:药|滴眼液|眼药水)", text)
        if m:
            info["n_meds"] = int(m.group(1))
        elif re.search(r"(未|没|从未)有?(用|使用|点)过?(降眼压)?(药|眼药水|滴眼液)", text):
            info["n_meds"] = 0
        if "哮喘" in text or "慢阻肺" in text:
            info["asthma_copd"] = not re.search(r"(无|没有|否认)[^，。,]{0,4}(哮喘|慢阻肺)", text)
        hypothetical = bool(re.search(r"如果|假如|假设|要是|万一", text))
        if info and not hypothetical:                 # 假设性提问里的数值不能写进病例
            self.tools.call(case, "update_patient_info", info)

        if hypothetical:
            return ("（离线模式）假设性问题需要大模型结合方案规则来推演；当前病例信息未被修改。"
                    "您可以在左侧表单填入假设的眼压/用药情况查看方案卡片的变化，再改回实际值。")
        plan_fields = {"confirmed", "angle", "vf_md", "n_meds", "asthma_copd"}
        if any(k in text for k in ("治疗", "方案", "用药", "眼药水", "滴眼液", "激光", "手术", "怎么治"))                 or (plan_fields & set(info) and case.patient.get("confirmed")):
            return self._offline_plan(case)

        if any(k in text for k in ("是什么", "什么意思", "为什么", "怎么", "吗", "？", "?")) \
                and not any(k in text for k in ("分析", "报告", "风险")):
            res = self.tools.call(case, "search_knowledge", {"query": text})["results"]
            return "（离线模式，以下内容来自本地知识库）\n" + "\n".join(f"【{r['条目']}】{r['内容']}" for r in res)

        if case.image is None:
            return "请先上传一张眼底彩照。"
        if case.metrics is None:
            r = self.tools.call(case, "segment_optic_disc", {"tta": True})
            if "error" in r:
                return r["error"]
        mt = case.metrics
        if not mt.get("ok"):
            return mt["reason"]
        risk = self.tools.call(case, "assess_glaucoma_risk", {})
        lines = ["（离线模式：未连接大模型，以下为固定模板说明）",
                 f"1. 分割完成：垂直杯盘比 {mt['vCDR']}，水平杯盘比 {mt['hCDR']}，面积杯盘比 {mt['aCDR']}。"]
        if mt["isnt_rule_satisfied"] is not None:
            lines.append("2. ISNT 规则：满足（下≥上≥鼻≥颞）。" if mt["isnt_rule_satisfied"] else
                         "2. ISNT 规则：不满足，应为 下≥上≥鼻≥颞，实际 " + "、".join(mt.get("isnt_violations") or []) + "。")
        lines.append(f"3. 风险分层：{risk['风险等级']}（{risk['总分']} 分）。{risk['处理建议']}。")
        if risk["缺失信息"]:
            lines.append(f"4. 尚缺：{'、'.join(risk['缺失信息'])}，补充后评估更可靠。")
        d = case.seg.decision or {}
        lines.append(f"视盘中心：{d.get('decision', '')}。")
        if mt["quality_warnings"]:
            lines.append("⚠ 质量提示：" + "；".join(mt["quality_warnings"]))
        if "报告" in text:
            self.tools.call(case, "generate_report", {"conclusion": "；".join(lines[1:])})
            lines.append("报告已生成。")
        lines.append(risk["声明"])
        return "\n".join(lines)
