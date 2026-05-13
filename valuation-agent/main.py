"""LangGraph 编排入口。

流程：
    collect_data → analyze_financials → run_valuation → review_valuation
                                              ↑              ↓
                                              └─ (重试) ─────┘
                                                             ↓ (通过/降级)
                                                       write_report → END

设计要点：
- 4 个 Agent 节点直接复用 ``agents/`` 中的 ``run_xxx`` 函数（签名都是 state→dict）。
- ``review_valuation`` 是一个轻量节点（不调 LLM），在 state 上写入 ``review_decision``
  字段，然后由后续条件边读取它做路由。
- 反思最多 2 次：超出后强制降级走 write_report，避免死循环。
"""

from __future__ import annotations

import datetime as dt
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from agents import (
    run_data_collector,
    run_financial_analyst,
    run_report_writer,
    run_valuation_modeler,
)
from schemas.state import AgentState

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "output"
MAX_RETRIES = 2

load_dotenv(PROJECT_ROOT / ".env")


def _build_initial_state(stock_code: str) -> AgentState:
    return {
        "stock_code": str(stock_code).strip(),
        "company_name": "",
        "error_log": [],
        "retry_count": 0,
        "current_step": "init",
    }


def save_report(stock_code: str, markdown: str) -> Path:
    """把 Markdown 报告写到 ``output/{stock_code}_{YYYYMMDD}.md`` 并返回路径。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().strftime("%Y%m%d")
    out_path = OUTPUT_DIR / f"{stock_code}_{today}.md"
    out_path.write_text(markdown, encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# 审核节点 + 路由
# ---------------------------------------------------------------------------
def review_valuation(state: AgentState) -> dict:
    """对估值结果做合理性审核，把决策写进 state['review_decision']。

    审核规则（任意一条不通过就视为不通过）：
    1. 每股价值偏离当前股价超过 200%
    2. 企业价值或股权价值为负
    3. error_log 中出现 ``[Valuation/Critical]`` 级别警告

    路由策略：
    - 通过：决策 = ``"pass"``，下一步 write_report
    - 不通过且 retry_count < MAX_RETRIES：决策 = ``"retry"``，回到 analyze_financials
    - 不通过但已达上限：决策 = ``"degraded"``，仍走 write_report，但报告里会带警告
    """
    print("[Reviewer] 开始执行审核...")
    dcf = state.get("dcf_result") or {}
    target = state.get("target_price_range") or {}
    current_price = float(state.get("current_price") or 0)
    error_log = list(state.get("error_log") or [])
    retry_count = int(state.get("retry_count") or 0)

    issues: list[str] = []

    vps = dcf.get("value_per_share")
    if isinstance(vps, (int, float)) and current_price > 0:
        deviation = abs(vps / current_price - 1)
        if deviation > 2.0:  # 200%
            issues.append(
                f"每股价值 {vps:.2f} 偏离当前股价 {current_price:.2f} 达 {deviation*100:.0f}%"
            )

    if isinstance(dcf.get("enterprise_value"), (int, float)) and dcf["enterprise_value"] < 0:
        issues.append("企业价值为负")
    if isinstance(dcf.get("equity_value"), (int, float)) and dcf["equity_value"] < 0:
        issues.append("股权价值为负")
    if any("[Valuation/Critical]" in msg for msg in error_log):
        issues.append("出现严重估值警告")

    if not issues:
        decision = "pass"
        print(f"[Reviewer] ✅ 审核通过 | mid={target.get('mid')} 当前价={current_price}")
    elif retry_count < MAX_RETRIES:
        decision = "retry"
        feedback = (
            "上一轮估值未通过审核，原因：" + "；".join(issues) + "。"
            "请重新评估增长假设是否过于激进或保守，并相应调整 WACC。"
        )
        error_log.append(f"[Reviewer] 第 {retry_count+1} 轮审核未通过，回退重试。问题：{issues}")
        print(f"[Reviewer] ⚠️ 审核未通过 (第 {retry_count+1}/{MAX_RETRIES} 次)，回到分析师重做")
        return {
            "review_decision": decision,
            "review_feedback": feedback,
            "retry_count": retry_count + 1,
            "error_log": error_log,
            "current_step": "reviewed",
        }
    else:
        decision = "degraded"
        error_log.append(
            f"[Reviewer/Degraded] 已达最大重试次数 {MAX_RETRIES}，强制进入报告生成。遗留问题：{issues}"
        )
        print(f"[Reviewer] 🚧 审核仍不通过但已达重试上限，降级处理")

    return {
        "review_decision": decision,
        "error_log": error_log,
        "current_step": "reviewed",
    }


def _route_after_review(state: AgentState) -> Literal["analyze_financials", "write_report"]:
    """读取 review_valuation 写入的 decision 字段做路由。"""
    decision = state.get("review_decision")
    if decision == "retry":
        return "analyze_financials"
    return "write_report"


# ---------------------------------------------------------------------------
# Graph 构建
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def build_graph():
    """组装并编译 LangGraph workflow（结果缓存，避免每次调用重建）。"""
    graph = StateGraph(AgentState)

    graph.add_node("collect_data", run_data_collector)
    graph.add_node("analyze_financials", run_financial_analyst)
    graph.add_node("run_valuation", run_valuation_modeler)
    graph.add_node("review_valuation", review_valuation)
    graph.add_node("write_report", run_report_writer)

    graph.add_edge(START, "collect_data")
    graph.add_edge("collect_data", "analyze_financials")
    graph.add_edge("analyze_financials", "run_valuation")
    graph.add_edge("run_valuation", "review_valuation")
    graph.add_conditional_edges(
        "review_valuation",
        _route_after_review,
        {
            "analyze_financials": "analyze_financials",
            "write_report": "write_report",
        },
    )
    graph.add_edge("write_report", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# 顶层入口
# ---------------------------------------------------------------------------
def stream_valuation_pipeline(stock_code: str):
    """流式版入口：每个节点完成时 ``yield`` 一个 ``(node_name, partial_state)`` 元组。

    便于前端（如 Streamlit）实时展示进度；最后一次 yield 的 partial_state 之并集
    即为最终 state。
    """
    workflow = build_graph()
    for chunk in workflow.stream(_build_initial_state(stock_code), config={"recursion_limit": 50}):
        for node_name, partial_state in chunk.items():
            yield node_name, partial_state


def run_valuation_pipeline(stock_code: str) -> str:
    """端到端跑完整流程，返回 Markdown 报告字符串，并落盘到 ``output/``。"""
    print(f"\n========== 估值流水线启动: {stock_code} ==========")
    workflow = build_graph()
    final_state = workflow.invoke(
        _build_initial_state(stock_code),
        config={"recursion_limit": 50},
    )

    markdown = final_state.get("report_markdown") or "# 报告生成失败\n\n未能生成有效报告。"
    out_path = save_report(stock_code, markdown)

    error_log = final_state.get("error_log") or []
    print(f"\n========== 流水线完成 ==========")
    print(f"报告保存至: {out_path}")
    if error_log:
        print(f"过程中累积 {len(error_log)} 条警告/错误：")
        for msg in error_log:
            print(f"  - {msg}")

    return markdown


def main():
    code = sys.argv[1] if len(sys.argv) > 1 else "603189"
    if not os.getenv("DEEPSEEK_API_KEY") and not (PROJECT_ROOT / ".env").exists():
        print("❌ 请先在 .env 中配置 DEEPSEEK_API_KEY（参考 .env.example）")
        sys.exit(1)
    run_valuation_pipeline(code)
    today = dt.date.today().strftime("%Y%m%d")
    print(f"\n✅ 报告已生成：output/{code}_{today}.md")


if __name__ == "__main__":
    main()
