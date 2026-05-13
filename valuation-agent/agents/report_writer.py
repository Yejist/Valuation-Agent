"""Agent 4：报告撰写 Agent。

纯 LLM 任务，没有工具调用。把 state 中的所有结构化数据序列化为 JSON 后喂给 LLM，
让它按 prompt 中的章节模板输出 Markdown 报告。
"""

from __future__ import annotations

import datetime as dt
import json
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from prompts import REPORT_PROMPT
from schemas.state import AgentState
from utils.llm import get_llm


def _safe_json(obj: Any) -> str:
    """把 state 中可能含 numpy / 自定义对象的数据安全 dump 成 JSON 字符串。"""
    def default(o: Any):
        if hasattr(o, "item"):
            try:
                return o.item()
            except Exception:
                return str(o)
        if hasattr(o, "isoformat"):
            return o.isoformat()
        return str(o)
    return json.dumps(obj, ensure_ascii=False, indent=2, default=default)


def run_report_writer(state: AgentState) -> dict:
    """根据 state 中的全部数据生成 Markdown 研报。"""
    print("[ReportWriter] 开始执行...")
    t0 = time.time()

    error_log = list(state.get("error_log", []))

    payload = {
        "report_date": dt.date.today().isoformat(),
        "stock_code": state.get("stock_code"),
        "company_name": state.get("company_name"),
        "stock_info": state.get("stock_info") or {},
        "industry_data": state.get("industry_data") or {},
        "financial_metrics": state.get("financial_metrics") or {},
        "growth_assumptions": state.get("growth_assumptions") or {},
        "wacc_estimate": state.get("wacc_estimate"),
        "risk_factors": state.get("risk_factors") or [],
        "dcf_result": state.get("dcf_result") or {},
        "sensitivity_matrix": state.get("sensitivity_matrix") or {},
        "target_price_range": state.get("target_price_range") or {},
        "current_price": state.get("current_price"),
        "error_log": error_log,
    }

    user_message = (
        "请根据以下 JSON 数据撰写完整的估值研究报告 Markdown：\n\n"
        f"```json\n{_safe_json(payload)}\n```"
    )

    markdown = ""
    try:
        llm = get_llm(temperature=0.3)
        resp = llm.invoke(
            [
                SystemMessage(content=REPORT_PROMPT),
                HumanMessage(content=user_message),
            ]
        )
        markdown = resp.content if isinstance(resp.content, str) else str(resp.content)
    except Exception as exc:  # noqa: BLE001
        error_log.append(f"[ReportWriter] LLM 调用失败: {exc!s}")
        markdown = f"# 报告生成失败\n\n错误：{exc!s}\n\n```json\n{_safe_json(payload)}\n```"

    elapsed = time.time() - t0
    print(f"[ReportWriter] 完成，耗时 {elapsed:.1f}s | 报告长度 {len(markdown)} 字符")

    return {
        "report_markdown": markdown,
        "error_log": error_log,
        "current_step": "report_written",
    }
