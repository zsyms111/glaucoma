"""生成单文件 HTML 筛查报告（图片内嵌 base64，可在浏览器中直接"打印为 PDF"）。"""
from __future__ import annotations

import html
import time
from pathlib import Path

from engine.visual import crop_disc, overlay, to_data_url

REPORT_DIR = Path(__file__).resolve().parents[2] / "reports"

_CSS = """
body{font-family:"Microsoft YaHei",SimHei,sans-serif;max-width:860px;margin:24px auto;color:#222;font-size:14px}
h1{font-size:22px;text-align:center;margin-bottom:4px}.sub{text-align:center;color:#666;margin-bottom:18px}
h2{font-size:16px;border-left:4px solid #2e86de;padding-left:8px;margin-top:22px}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:5px 8px;text-align:left}
th{background:#f3f6fa;width:30%}.imgs{display:flex;gap:10px}.imgs figure{flex:1;margin:0;text-align:center}
.imgs img{width:100%;border:1px solid #ddd}.lv{font-weight:bold;font-size:16px}
.高风险{color:#c0392b}.中风险{color:#d68910}.低风险{color:#1e8449}
.note{color:#777;font-size:12px;margin-top:24px;border-top:1px dashed #bbb;padding-top:8px}
.stamp{border:2px solid;border-radius:6px;padding:6px 12px;display:inline-block;font-weight:bold;margin:6px 0}
.draft{color:#c0392b;border-color:#c0392b}.signed{color:#1e8449;border-color:#1e8449}
body.is-draft{background:repeating-linear-gradient(-45deg,#fff,#fff 120px,#fdf2f2 120px,#fdf2f2 240px)}
@media print{.noprint{display:none}}
"""


def _row(k, v):
    return f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>"


def build_report(case, conclusion: str, llm_name: str) -> Path:
    REPORT_DIR.mkdir(exist_ok=True)
    m, r, seg, p = case.metrics, case.risk, case.seg, case.patient
    ov = overlay(case.image, seg.label_map, click=case.click, centre=seg.centre_used)
    zoom = crop_disc(ov, seg.label_map)
    rim = m.get("rim_width_ratio", {})

    patient_rows = "".join([
        _row("年龄", f"{p['age']} 岁" if "age" in p else "未提供"),
        _row("眼压", f"{p['iop']} mmHg" if "iop" in p else "未提供"),
        _row("青光眼家族史", {True: "有", False: "无"}.get(p.get("family_history"), "未提供")),
        _row("高度近视", {True: "有", False: "无"}.get(p.get("high_myopia"), "未提供")),
        _row("备注", p.get("note", "—")),
    ])
    metric_rows = "".join([
        _row("垂直杯盘比 vCDR", m["vCDR"]), _row("水平杯盘比 hCDR", m["hCDR"]), _row("面积杯盘比 aCDR", m["aCDR"]),
        _row("盘沿宽度比 I / S / N / T", " / ".join("—" if rim.get(k) is None else str(rim[k]) for k in "ISNT")),
        _row("ISNT 规则", {True: "满足", False: "不满足（应为 下≥上≥鼻≥颞，实际 " + "、".join(m.get("isnt_violations") or []) + "）",
                           None: "无法判断（眼别未知）"}[m["isnt_rule_satisfied"]]),
        _row("眼别", m["eye_laterality"]),
        _row("视盘中心确定方式", (seg.decision or {}).get("decision", "—")),
        _row("分割质量提示", "；".join(m["quality_warnings"]) or "无"),
    ])
    score_rows = "".join(
        f"<tr><td>{html.escape(str(i['因素']))}</td><td>{html.escape(str(i['数值']))}</td>"
        f"<td>{html.escape(i['规则'])}</td><td>+{i['加分']}</td></tr>" for i in r["评分明细"])

    from engine.treatment import propose_plan
    plan = propose_plan(m, p)
    plan_html = ""
    if plan["阶段"] in ("治疗方案参考", "急诊"):
        steps = "".join(f"<tr><td>{'▶ ' if s['当前'] else ''}{html.escape(s['层级'])}</td><td>{html.escape(s['措施'])}</td>"
                        f"<td>{html.escape(s['适用'])}</td></tr>" for s in plan["阶梯方案"])
        tg = plan.get("目标眼压") or {}
        plan_html = (f"<h2>六、辅助诊疗方案参考（须眼科医生决策）</h2><p><b>{html.escape(plan['当前建议'])}</b></p>"
                     + (f"<p>目标眼压上限：{tg['目标上限_mmHg']} mmHg（{html.escape(tg['规则'])}）</p>" if tg.get("目标上限_mmHg") is not None else "")
                     + (f"<table><tr><th>层级</th><th>措施</th><th>适用</th></tr>{steps}</table>" if steps else "")
                     + "".join(f"<p>⚠ {html.escape(c)}</p>" for c in plan["用药注意"])
                     + "<p class='note'>依据：" + "；".join(html.escape(x) for x in plan["依据来源"]) + "</p>")

    rv = case.review
    if rv:
        stamp = (f'<div class="stamp signed">✔ 已由 {html.escape(rv["doctor"])} 医生复核签发　{rv["time"]}'
                 f'{"（医生修改了 AI 结论）" if rv.get("edited") else ""}</div>')
    else:
        stamp = '<div class="stamp draft">草稿 · 待医生复核签发，不可作为正式报告</div>'
    doc = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>青光眼筛查报告 {case.case_id}</title>
<style>{_CSS}</style></head><body class="{'' if rv else 'is-draft'}">
<button class="noprint" onclick="window.print()" style="float:right">打印 / 保存为 PDF</button>
<h1>眼底彩照青光眼 AI 辅助筛查报告</h1>
<div class="sub">编号 {case.case_id} ｜ 生成时间 {time.strftime('%Y-%m-%d %H:%M')} ｜ 图像 {html.escape(case.image_name)}</div>
<div style="text-align:center">{stamp}</div>
<h2>一、患者信息</h2><table>{patient_rows}</table>
<h2>二、图像与分割结果</h2>
<p>图像质量：{html.escape('合格' if not (case.quality or {}).get('issues') else '；'.join(case.quality['issues']))}</p>
<div class="imgs"><figure><img src="{to_data_url(ov)}"><figcaption>全图（绿：视盘；蓝：视杯；红十字：点击点）</figcaption></figure>
<figure><img src="{to_data_url(zoom)}"><figcaption>视盘区域放大</figcaption></figure></div>
<h2>三、形态学指标（由分割结果计算）</h2><table>{metric_rows}</table>
<h2>四、风险分层</h2>
<p class="lv {r['风险等级']}">{r['风险等级']}（总分 {r['总分']}）— {html.escape(r['处理建议'])}</p>
<table><tr><th>因素</th><th>数值</th><th>规则</th><th>加分</th></tr>{score_rows}</table>
<h2>五、筛查结论{'（医生复核后）' if rv else '（智能体草拟）'}</h2><p>{html.escape(conclusion).replace(chr(10), '<br>')}</p>
{plan_html}
<div class="note">分割模型：PSTF-Net（极坐标选择性扫描分割网络，本地推理）｜ 结论生成：{html.escape(llm_name)}<br>
{html.escape(r['声明'])}。</div>
</body></html>"""
    path = REPORT_DIR / f"report_{case.case_id}.html"
    path.write_text(doc, encoding="utf-8")
    return path
