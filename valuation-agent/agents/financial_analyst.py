"""Agent 2：财务分析 Agent。

职责：调用 financial_calc 工具算出所有指标 → LLM 做趋势分析 → 输出三档增长假设
和 WACC 估算（JSON 格式）。
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from prompts import ANALYST_PROMPT
from schemas.state import AgentState
from tools.financial_calc import (
    calc_cashflow_quality,
    calc_growth,
    calc_profitability,
    calc_solvency,
)
from utils.llm import get_llm
from utils.parsing import extract_json_block, last_ai_text

DEFAULT_WACC = 0.09


def _build_agent(captured: dict[str, Any], financials: dict):
    """LLM 通过 4 个工具触发计算；工具内部把结果写进 captured。"""

    @tool
    def compute_profitability() -> dict:
        """计算盈利能力指标（毛利率、净利率、ROE、ROA）。无需参数。"""
        res = calc_profitability(financials)
        captured["profitability"] = res
        return res

    @tool
    def compute_growth() -> dict:
        """计算成长性指标（YoY 增速、3 年 CAGR）。无需参数。"""
        res = calc_growth(financials)
        captured["growth"] = res
        return res

    @tool
    def compute_solvency() -> dict:
        """计算偿债能力指标（资产负债率、流动比率、利息保障倍数）。无需参数。"""
        res = calc_solvency(financials)
        captured["solvency"] = res
        return res

    @tool
    def compute_cashflow_quality() -> dict:
        """计算现金流质量（OCF / 净利润）。无需参数。"""
        res = calc_cashflow_quality(financials)
        captured["cashflow_quality"] = res
        return res

    llm = get_llm(temperature=0.1)
    return create_react_agent(
        llm,
        tools=[
            compute_profitability,
            compute_growth,
            compute_solvency,
            compute_cashflow_quality,
        ],
        prompt=ANALYST_PROMPT,
    )


def run_financial_analyst(state: AgentState) -> dict:
    """运行财务分析 Agent，输出指标 + 增长假设 + WACC + 风险列表。"""
    print("[Analyst] 开始执行...")
    t0 = time.time()

    error_log = list(state.get("error_log", []))
    financials = state.get("raw_financials") or {}
    stock_info = state.get("stock_info") or {}
    industry = state.get("industry_data") or {}
    review_feedback = state.get("review_feedback")

    if not financials.get("income_statement"):
        error_log.append("[Analyst] 缺少财务报表数据，无法分析")
        return {
            "financial_metrics": {},
            "growth_assumptions": {},
            "risk_factors": [],
            "wacc_estimate": DEFAULT_WACC,
            "error_log": error_log,
            "current_step": "financial_analyzed",
        }

    captured: dict[str, Any] = {}
    agent = _build_agent(captured, financials)

    # 给 LLM 提供任务上下文（含行业、当前股价、上一轮反馈）
    user_msg = {
        "role": "user",
        "content": (
            "请分析以下公司的财务状况，输出增长假设、WACC 和风险因素。\n\n"
            f"公司：{stock_info.get('company_name')} ({stock_info.get('stock_code')})\n"
            f"行业：{stock_info.get('industry')}\n"
            f"当前股价：{stock_info.get('current_price')} 元\n"
            f"行业平均 PE：{industry.get('pe_weighted')} (加权), {industry.get('pe_median')} (中位数)\n"
            f"近 5 年财报年份：{[r.get('报告日') for r in financials.get('income_statement', [])]}\n"
            + (f"\n⚠️ 上一轮估值审核反馈：{review_feedback}\n请重新评估假设！" if review_feedback else "")
        ),
    }

    final_text = ""
    try:
        result = agent.invoke({"messages": [user_msg]}, config={"recursion_limit": 25})
        final_text = last_ai_text(result)
    except Exception as exc:  # noqa: BLE001
        error_log.append(f"[Analyst] Agent 执行异常: {exc!s}")

    parsed = extract_json_block(final_text) or {}
    growth = parsed.get("growth_assumptions") or {}
    wacc = parsed.get("wacc_estimate")
    risks = parsed.get("risk_factors") or []

    if not growth:
        error_log.append("[Analyst] 未能从 LLM 输出中解析出 growth_assumptions JSON，使用默认假设")
        growth = {
            "bull": {"revenue_growth": 0.12, "gross_margin": 0.50, "capex_ratio": 0.05, "tax_rate": 0.20},
            "base": {"revenue_growth": 0.08, "gross_margin": 0.45, "capex_ratio": 0.05, "tax_rate": 0.20},
            "bear": {"revenue_growth": 0.03, "gross_margin": 0.40, "capex_ratio": 0.06, "tax_rate": 0.22},
        }
    if wacc is None or not isinstance(wacc, (int, float)):
        wacc = DEFAULT_WACC
        error_log.append(f"[Analyst] 未能解析 WACC，使用默认 {DEFAULT_WACC:.0%}")

    metric_calcs = {
        "profitability": calc_profitability,
        "growth": calc_growth,
        "solvency": calc_solvency,
        "cashflow_quality": calc_cashflow_quality,
    }
    metrics = {
        key: captured[key] if key in captured else fn(financials)
        for key, fn in metric_calcs.items()
    }

    elapsed = time.time() - t0
    print(
        f"[Analyst] 完成，耗时 {elapsed:.1f}s | "
        f"WACC={wacc} | base 增速={growth.get('base', {}).get('revenue_growth')} | "
        f"风险点={len(risks)}"
    )

    return {
        "financial_metrics": metrics,
        "growth_assumptions": growth,
        "wacc_estimate": float(wacc),
        "risk_factors": risks,
        "error_log": error_log,
        "current_step": "financial_analyzed",
        "review_feedback": "",  # 消费完反馈后清空，避免污染下游
    }
