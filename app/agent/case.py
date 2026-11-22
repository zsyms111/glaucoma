"""一次问诊会话的状态：图像、医生点击、分割/指标/风险结果、患者信息、对话历史。"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from PIL import Image


@dataclass
class Case:
    case_id: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4])
    image: Image.Image | None = None
    image_name: str = ""
    click: tuple | None = None
    click_source: str = ""              # "医生点击" / "自动建议"
    seg = None                          # engine.segmenter.SegResult
    metrics: dict | None = None
    risk: dict | None = None
    patient: dict = field(default_factory=dict)
    messages: list = field(default_factory=list)   # LLM 对话历史（含 reasoning_content）
    tool_log: list = field(default_factory=list)   # 全部工具调用记录，用于数值溯源
    chat_log: list = field(default_factory=list)   # 给界面/报告看的对话 [{role, text}]
    report_path: str | None = None
    quality: dict | None = None          # 图像质量检测结果
    conclusion: str = ""                 # 智能体撰写的结论（医生可修改）
    review: dict | None = None           # 医生复核签发 {"doctor", "time", "edited"}
    manual_update: bool = False          # 医生在界面上手动重新分析过，需告知大模型

    def reset_analysis(self):
        self.seg = None
        self.metrics = None
        self.risk = None
        self.report_path = None
        self.review = None
