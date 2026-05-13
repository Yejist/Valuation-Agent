"""LLM 实例统一工厂。

所有 Agent 通过 ``get_llm()`` 获取 ChatOpenAI 实例，避免每个 Agent 重复配置
base_url / api_key。模型固定为 DeepSeek V4 Pro（兼容 OpenAI Chat Completions 协议）。
"""

from __future__ import annotations

import os

from langchain_openai import ChatOpenAI

DEFAULT_MODEL = "deepseek-v4-pro"
DEFAULT_BASE_URL = "https://api.deepseek.com"


def get_llm(temperature: float = 0.0, model: str | None = None) -> ChatOpenAI:
    """返回一个配置好的 DeepSeek ChatOpenAI 实例。

    Args:
        temperature: 估值场景默认 0，要求高度确定性输出；报告撰写可适当上调。
        model: 覆盖默认模型名（一般无需指定）。

    Raises:
        RuntimeError: 当 ``DEEPSEEK_API_KEY`` 未配置时（避免请求时才报 401）。
    """
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY 未设置。请在 .env 中配置后重试，参考 .env.example。"
        )
    return ChatOpenAI(
        model=model or DEFAULT_MODEL,
        base_url=DEFAULT_BASE_URL,
        api_key=api_key,
        temperature=temperature,
    )


__all__ = ["get_llm", "DEFAULT_MODEL", "DEFAULT_BASE_URL"]
