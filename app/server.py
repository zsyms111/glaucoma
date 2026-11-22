"""本地 Web 服务：浏览器访问 http://127.0.0.1:5010 使用。

眼底图像只在本机处理（PSTF-Net 本地推理），发送给大模型的只有数值指标和对话文本。
"""
from __future__ import annotations

import io
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from flask import Flask, Response, jsonify, request, send_file, send_from_directory  # noqa: E402
from PIL import Image  # noqa: E402

from agent.agent import GlaucomaAgent, suggest_next  # noqa: E402
from agent.case import Case  # noqa: E402
from agent.llm import CONFIG_DIR, load_config  # noqa: E402
from engine.locator import DiscLocator  # noqa: E402
from engine.risk import assess_risk  # noqa: E402
from engine.segmenter import PSTFSegmenter  # noqa: E402
from engine.treatment import propose_plan  # noqa: E402
from engine.visual import image_quality, mask_layer, to_data_url  # noqa: E402
from report.builder import build_report  # noqa: E402

MODEL_PATH = Path(os.environ.get("PSTF_MODEL", ROOT / "models" / "pstf_w4_refuge.pth"))
PORT = int(os.environ.get("APP_PORT", "5010"))

app = Flask(__name__, static_folder=None)
print(f"[启动] 加载 PSTF-Net 权重：{MODEL_PATH.name}", flush=True)
locator = DiscLocator(ROOT / "models" / "locator_vmunet.pth", device="cpu")
segmenter = PSTFSegmenter(MODEL_PATH, device="cpu", locator=locator)
agent = GlaucomaAgent(segmenter)
CASES: dict[str, Case] = {}
LOCK = threading.RLock()          # CPU 推理与会话状态串行化，避免并发请求互相干扰


def _payload() -> dict:
    return request.get_json(silent=True) or {}


def _case() -> Case:
    cid = request.values.get("case_id") or _payload().get("case_id")
    if not cid or cid not in CASES:
        c = Case()
        CASES[c.case_id] = c
        return c
    return CASES[cid]


def _state(case: Case, with_images: bool = True) -> dict:
    out = {"case_id": case.case_id, "image_name": case.image_name,
           "click": case.click, "click_source": case.click_source,
           "metrics": case.metrics, "risk": case.risk, "patient": case.patient,
           "quality": case.quality, "conclusion": case.conclusion, "review": case.review,
           "report": Path(case.report_path).name if case.report_path else None,
           "chat_log": case.chat_log, "llm": agent.llm_label, "suggestions": suggest_next(case),
           "plan": propose_plan(case.metrics if case.metrics and case.metrics.get("ok") else None, case.patient)}
    if case.seg is not None:
        out["centre_used"] = case.seg.centre_used
        out["decision"] = case.seg.decision
        out["seg_perf"] = {"ms": round(case.seg.elapsed_ms), "tta": case.seg.tta, "device": str(segmenter.device).upper()}
    if case.image is not None:
        out["size"] = [case.image.width, case.image.height]
        if with_images:
            out["image"] = to_data_url(case.image, max_side=1600)
            if case.seg is not None:
                out["layers"] = {"disc": mask_layer(case.seg.label_map, "disc"),
                                 "cup": mask_layer(case.seg.label_map, "cup")}
    return out


@app.get("/")
def index():
    return send_from_directory(APP_DIR / "static", "index.html")


@app.get("/static/<path:p>")
def static_files(p):
    return send_from_directory(APP_DIR / "static", p)


@app.get("/samples")
def samples():
    d = ROOT / "samples"
    return jsonify(sorted(f.name for f in d.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg")))


@app.post("/api/new")
def new_case():
    c = Case()
    CASES[c.case_id] = c
    return jsonify(_state(c))


@app.get("/api/cases")
def list_cases():
    rows = []
    for c in reversed(list(CASES.values())):
        if c.image is None:
            continue
        rows.append({"case_id": c.case_id, "image_name": c.image_name,
                     "level": c.risk["风险等级"] if c.risk else None,
                     "vcdr": c.metrics.get("vCDR") if c.metrics else None,
                     "signed": bool(c.review)})
    return jsonify(rows)


@app.get("/api/state")
def get_state():
    with LOCK:
        return jsonify(_state(_case()))


@app.post("/api/upload")
def upload():
    with LOCK:
        case = _case()
        if case.image is not None:            # 已有图像的病例再上传 => 新建病例，保留历史
            case = Case()
            CASES[case.case_id] = case
        if "file" in request.files:
            f = request.files["file"]
            img = Image.open(io.BytesIO(f.read())).convert("RGB")
            name = f.filename
        else:
            name = Path(request.form["sample"]).name
            img = Image.open(ROOT / "samples" / name).convert("RGB")
        case.image, case.image_name, case.click, case.click_source = img, name, None, ""
        case.quality = image_quality(img)
        case.reset_analysis()
        return jsonify(_state(case))


@app.post("/api/click")
def click():
    with LOCK:
        case = _case()
        d = _payload()
        case.click, case.click_source = (float(d["x"]), float(d["y"])), "医生点击"
        case.reset_analysis()
        return jsonify(_state(case))


@app.post("/api/segment")
def segment_direct():
    """界面直接触发的重新分析（医生拖动中心点后），不经过大模型。"""
    with LOCK:
        case = _case()
        d = _payload()
        if "x" in d:
            case.click, case.click_source = (float(d["x"]), float(d["y"])), "医生点击"
            case.reset_analysis()
        r = agent.tools.call(case, "segment_optic_disc", {"tta": True})
        if case.metrics and case.metrics.get("ok"):
            agent.tools.call(case, "assess_glaucoma_risk", {})
        case.manual_update = True
        return jsonify({"result": r, "state": _state(case)})


@app.post("/api/patient")
def set_patient():
    with LOCK:
        case = _case()
        d = _payload().get("patient", {})
        clean = {}
        for k, cast in (("age", int), ("iop", float), ("vf_md", float), ("n_meds", int), ("iop_baseline", float)):
            if d.get(k) not in (None, ""):
                clean[k] = cast(d[k])
        if d.get("angle") in ("开角", "闭角"):
            clean["angle"] = d["angle"]
        for k in ("family_history", "high_myopia", "confirmed", "asthma_copd", "cardiac_contra", "cataract",
                  "prior_lpi", "acute_symptoms"):
            if d.get(k) is not None:
                clean[k] = bool(d[k])
        if d.get("note"):
            clean["note"] = str(d["note"])[:200]
        case.patient = clean
        if case.metrics and case.metrics.get("ok"):
            case.risk = assess_risk(case.metrics, case.patient)
        return jsonify(_state(case, with_images=False))


@app.post("/api/whatif")
def whatif():
    """假设分析：用临时患者信息重新评分，不修改病例。"""
    with LOCK:
        case = _case()
        if not case.metrics or not case.metrics.get("ok"):
            return jsonify({"error": "尚无分割结果"}), 400
        p = dict(case.patient)
        p.update({k: v for k, v in (_payload().get("patient") or {}).items() if v is not None})
        return jsonify(assess_risk(case.metrics, p))


@app.post("/api/review")
def review():
    """医生复核签发：可修改结论，签发后报告去掉"草稿"标记。"""
    with LOCK:
        case = _case()
        d = _payload()
        if case.seg is None:
            return jsonify({"error": "尚未分析"}), 400
        doctor = (d.get("doctor") or "").strip()[:20]
        if not doctor:
            return jsonify({"error": "请填写复核医生姓名"}), 400
        text = (d.get("conclusion") or "").strip() or case.conclusion
        edited = text != case.conclusion
        case.conclusion = text
        if case.risk is None:
            case.risk = assess_risk(case.metrics, case.patient)
        case.review = {"doctor": doctor, "time": time.strftime("%Y-%m-%d %H:%M"), "edited": edited}
        case.report_path = str(build_report(case, text, llm_name=agent.llm_label))
        case.chat_log.append({"role": "system", "text": f"报告已由 {doctor} 医生复核签发"
                                                         + ("（修改了结论）" if edited else "")})
        return jsonify(_state(case, with_images=False))


def _sse(ev: dict) -> str:
    return "data: " + json.dumps(ev, ensure_ascii=False, default=str) + "\n\n"


@app.post("/api/chat_stream")
def chat_stream():
    """流式对话：边执行边推送 thinking / tool_start / tool_end 事件，最后推送 final。"""
    cid = _payload().get("case_id")
    text = _payload().get("message", "").strip()
    if not text:
        return jsonify({"error": "消息为空"}), 400
    q: queue.Queue = queue.Queue()

    def work():
        try:
            with LOCK:
                case = CASES.get(cid)
                if case is None:
                    case = Case()
                    CASES[case.case_id] = case
                res = agent.chat(case, text, listener=q.put)
                res["state"] = _state(case)
                q.put({"type": "final", **res})
        except Exception as e:  # noqa: BLE001  —— 任何异常都要通知前端，不能让界面一直转圈
            q.put({"type": "error", "message": f"{e.__class__.__name__}: {e}"})
        finally:
            q.put(None)

    threading.Thread(target=work, daemon=True).start()

    def gen():
        while True:
            ev = q.get()
            if ev is None:
                break
            yield _sse(ev)

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/reports/<name>")
def report(name):
    return send_file(ROOT / "reports" / Path(name).name)


@app.get("/api/config")
def get_config():
    cfg = load_config()
    key = cfg.get("api_key", "")
    return jsonify({"model": cfg["model"], "base_url": cfg["base_url"],
                    "key_set": key.startswith("sk-"), "key_tail": key[-4:] if key else ""})


@app.post("/api/config")
def set_config():
    d = _payload()
    p = CONFIG_DIR / "llm.local.json"
    cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if d.get("api_key"):
        cur["api_key"] = d["api_key"].strip()
    p.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    agent.reload_config()
    return get_config()


if __name__ == "__main__":
    print(f"[启动] 大模型：{agent.llm_label}", flush=True)
    print(f"[启动] 请在浏览器打开 http://127.0.0.1:{PORT}", flush=True)
    app.run(host="127.0.0.1", port=PORT, debug=False, threaded=True)
