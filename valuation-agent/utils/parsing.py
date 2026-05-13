"""LLM 输出解析相关的公共工具。

把 ``agents/`` 下重复出现的"从 ChatModel 回复中找 JSON 代码块 / 取最后一条 AIMessage 文本"
两段逻辑抽到这里，避免每个 Agent 自己写一遍。
"""

from __future__ import annotations

import json
import re
from typing import Any

JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json_block(text: str | None) -> dict[str, Any] | None:
    """从 LLM 回复中抽出最后一个可解析的 ```json``` 代码块。

    若没有匹配到代码块，则把整段文本当 JSON 再试一次。两种路径都失败时返回 ``None``。
    """
    if not text:
        return None
    matches = JSON_BLOCK_RE.findall(text)
    if not matches:
        try:
            return json.loads(text.strip())
        except Exception:
            return None
    for raw in reversed(matches):
        try:
            return json.loads(raw)
        except Exception:
            continue
    return None


def last_ai_text(agent_result: dict) -> str:
    """取 ReAct agent 返回结构中最后一条 AIMessage 的文本内容；找不到则返回空串。"""
    for m in reversed(agent_result.get("messages", [])):
        if getattr(m, "type", None) == "ai" and getattr(m, "content", None):
            content = m.content
            return content if isinstance(content, str) else str(content)
    return ""


__all__ = ["JSON_BLOCK_RE", "extract_json_block", "last_ai_text"]
