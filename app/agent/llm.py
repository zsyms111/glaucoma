"""DeepSeek Chat Completions 客户端（OpenAI 兼容格式，只依赖 requests）。

注意（来自 DeepSeek 官方文档"思考模式-工具调用"）：请求携带 tools 参数时，
后续所有请求都必须把历史 assistant 消息里的 reasoning_content 原样回传，否则返回 400。
因此本客户端把 API 返回的 assistant 消息整体保存进对话历史。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def load_config() -> dict:
    cfg = {"base_url": "https://api.deepseek.com", "model": "deepseek-flash",
           "api_key": "", "timeout": 60, "reasoning_effort": "low"}
    for name in ("llm.json", "llm.local.json"):
        p = CONFIG_DIR / name
        if p.exists():
            cfg.update({k: v for k, v in json.loads(p.read_text(encoding="utf-8")).items() if v not in (None, "")})
    return cfg


class LLMError(RuntimeError):
    pass


class _Retryable(LLMError):
    """网络抖动、限流、服务端 5xx：值得重试一次。"""


RETRIES = 1
RETRY_WAIT_S = 1.5


class DeepSeekClient:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        # 不继承系统代理设置：部分电脑残留失效的系统代理会导致请求失败
        self.session = requests.Session()
        self.session.trust_env = False

    @property
    def available(self) -> bool:
        return bool(self.cfg.get("api_key", "").startswith("sk-"))

    @property
    def model_name(self) -> str:
        return self.cfg["model"]

    def chat(self, messages: list, tools: list | None = None, on_text=None, tool_choice: str | None = None) -> dict:
        """on_text(delta) 可选：流式接收正文增量（界面逐字显示）。
        网络异常 / 429 / 5xx 且尚未向界面输出任何文字时，自动重试一次。"""
        body = {"model": self.cfg["model"], "messages": messages, "stream": True,
                "stream_options": {"include_usage": True},
                "reasoning_effort": self.cfg.get("reasoning_effort", "low")}
        if tools:
            body["tools"] = tools
            if tool_choice:
                body["tool_choice"] = tool_choice
        emitted = [False]

        def _on_text(d):
            emitted[0] = True
            if on_text:
                on_text(d)

        last = None
        for attempt in range(1 + RETRIES):
            if attempt:
                time.sleep(RETRY_WAIT_S)
            try:
                return self._post_stream(body, _on_text)
            except _Retryable as e:
                last = e
                if emitted[0]:
                    break
        raise LLMError(str(last))

    def _post_stream(self, body: dict, on_text) -> dict:
        try:
            r = self.session.post(
                self.cfg["base_url"].rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {self.cfg['api_key']}",
                         "Content-Type": "application/json"},
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                timeout=self.cfg.get("timeout", 60), stream=True,
            )
        except requests.RequestException as e:
            raise _Retryable(f"网络不可用：{e.__class__.__name__}") from e
        if r.status_code != 200:
            msg = r.text[:300]
            if r.status_code == 401:
                raise LLMError("DeepSeek 返回 401：API Key 无效")
            if r.status_code == 402:
                raise LLMError("DeepSeek 返回 402：DeepSeek 账户余额不足")
            if r.status_code == 429 or r.status_code >= 500:
                raise _Retryable(f"DeepSeek 返回 {r.status_code}：{msg}")
            raise LLMError(f"DeepSeek 返回 {r.status_code}：{msg}")
        # 按 OpenAI 兼容的 SSE 增量格式拼装完整 assistant 消息
        msg = {"role": "assistant", "content": "", "reasoning_content": ""}
        calls: dict[int, dict] = {}
        usage = {}
        try:
            for line in r.iter_lines(decode_unicode=False):
                if not line or not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data.decode("utf-8"))
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("reasoning_content"):
                        msg["reasoning_content"] += d["reasoning_content"]
                    if d.get("content"):
                        msg["content"] += d["content"]
                        on_text(d["content"])
                    for tc in d.get("tool_calls") or []:
                        c = calls.setdefault(tc.get("index", 0), {"id": "", "type": "function",
                                                                  "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            c["id"] = tc["id"]
                        f = tc.get("function") or {}
                        c["function"]["name"] += f.get("name") or ""
                        c["function"]["arguments"] += f.get("arguments") or ""
        except requests.RequestException as e:
            raise _Retryable(f"网络中断：{e.__class__.__name__}") from e
        if calls:
            msg["tool_calls"] = [calls[i] for i in sorted(calls)]
        if not msg["reasoning_content"]:
            del msg["reasoning_content"]
        return {"message": msg, "usage": usage}
