"""Agent 1：数据采集 Agent。

设计要点：
- 用 ``create_react_agent`` 让 LLM 自主决定调用哪个工具，但工具内部会同时把结构化
  结果写进闭包捕获的 ``captured`` dict，避免依赖 LLM 在文本里如实回传 JSON。
- LLM 只承担意图理解（公司名 → 股票代码）和流程调度，所有数据来自工具。
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from prompts import DATA_COLLECTOR_PROMPT
from schemas.state import AgentState
from tools.stock_data import (
    get_financial_statements,
    get_industry_pe,
    get_stock_info,
)
from utils.llm import get_llm


def _build_agent(captured: dict[str, Any]):
    """构造一个数据采集 ReAct Agent，工具调用结果写入 ``captured``。"""

    @tool
    def fetch_financial_statements(stock_code: str) -> dict:
        """获取指定 A 股的近 5 年三大报表（利润表/资产负债表/现金流量表）。"""
        result = get_financial_statements(stock_code, years=5)
        captured["raw_financials"] = result
        return _summarize_financials(result)

    @tool
    def fetch_stock_info(stock_code: str) -> dict:
        """获取公司基本信息（名称、行业、总股本、当前股价）。"""
        result = get_stock_info(stock_code)
        captured["stock_info"] = result
        return result

    @tool
    def fetch_industry_pe(industry: str) -> dict:
        """根据行业名称获取行业平均 PE/PB 估值。"""
        result = get_industry_pe(industry)
        captured["industry_data"] = result
        return result

    llm = get_llm(temperature=0)
    return create_react_agent(
        llm,
        tools=[fetch_financial_statements, fetch_stock_info, fetch_industry_pe],
        prompt=DATA_COLLECTOR_PROMPT,
    )


def _summarize_financials(fs: dict) -> dict:
    """把三表压缩成精简版给 LLM（避免 prompt 爆掉），保留年份和关键字段。"""
    keep = lambda rows, fields: [{f: r.get(f) for f in fields if f in r} for r in rows]
    return {
        "stock_code": fs.get("stock_code"),
        "income_years": [r.get("报告日") for r in fs.get("income_statement", [])],
        "income_sample": keep(
            fs.get("income_statement", [])[:1],
            ["报告日", "营业总收入", "净利润"],
        ),
        "balance_sample": keep(
            fs.get("balance_sheet", [])[:1],
            ["报告日", "资产总计", "负债合计"],
        ),
        "cashflow_sample": keep(
            fs.get("cash_flow", [])[:1],
            ["报告日", "经营活动产生的现金流量净额"],
        ),
        "errors": fs.get("errors", []),
    }


def run_data_collector(state: AgentState) -> dict:
    """运行数据采集 Agent，返回需要更新到 state 的字段。"""
    stock_code = state["stock_code"]
    print(f"[DataCollector] 开始执行，stock_code={stock_code}")
    t0 = time.time()

    captured: dict[str, Any] = {}
    agent = _build_agent(captured)

    error_log = list(state.get("error_log", []))
    try:
        agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"请采集股票代码 {stock_code} 的财务数据、公司信息和行业 PE。"
                            "调用顺序：fetch_financial_statements → fetch_stock_info → "
                            "fetch_industry_pe（用 stock_info 中的行业字段做参数）。"
                        ),
                    }
                ]
            },
            config={"recursion_limit": 15},
        )
    except Exception as exc:  # noqa: BLE001
        error_log.append(f"[DataCollector] Agent 执行异常: {exc!s}")

    raw_financials = captured.get("raw_financials") or {}
    stock_info = captured.get("stock_info") or {}
    industry_data = captured.get("industry_data") or {}

    # 抽取错误到全局 error_log
    for src_name, src in (
        ("financials", raw_financials),
        ("stock_info", stock_info),
        ("industry", industry_data),
    ):
        if isinstance(src, dict):
            if src.get("error"):
                error_log.append(f"[DataCollector/{src_name}] {src['error']}")
            for e in src.get("errors", []):
                error_log.append(f"[DataCollector/{src_name}] {e}")

    elapsed = time.time() - t0
    print(
        f"[DataCollector] 完成，耗时 {elapsed:.1f}s | "
        f"company={stock_info.get('company_name')} industry={stock_info.get('industry')} "
        f"financial_years={[r.get('报告日') for r in raw_financials.get('income_statement', [])]}"
    )

    return {
        "raw_financials": raw_financials,
        "stock_info": stock_info,
        "industry_data": industry_data,
        "company_name": stock_info.get("company_name") or "",
        "current_price": stock_info.get("current_price") or 0.0,
        "error_log": error_log,
        "current_step": "data_collected",
    }
