"""LangGraph 全局共享状态定义。

四个 Agent 通过 ``AgentState`` 这个 TypedDict 单向传递结构化数据，避免用自由
文本传递造成歧义和幻觉。字段按生产者 → 消费者的顺序分组。
"""

from __future__ import annotations

from typing import TypedDict


class AgentState(TypedDict, total=False):
    # ---- 用户输入 ----
    stock_code: str            # 6 位 A 股代码
    company_name: str          # 公司名（数据采集后回填，可作为 LLM 上下文）

    # ---- Agent 1 (数据采集) → Agent 2 ----
    raw_financials: dict       # {income_statement, balance_sheet, cash_flow, errors}
    stock_info: dict           # {company_name, industry, total_shares, current_price, ...}
    industry_data: dict        # {industry, pe_weighted, pe_median, pe_avg, date}

    # ---- Agent 2 (财务分析) → Agent 3 ----
    financial_metrics: dict    # {profitability, growth, solvency, cashflow_quality}
    growth_assumptions: dict   # 三档情景：{bull|base|bear: {revenue_growth, gross_margin, capex_ratio, ...}}
    risk_factors: list[str]    # LLM 识别到的风险点
    wacc_estimate: float       # WACC 估算（小数，例如 0.09）

    # ---- Agent 3 (估值计算) → Agent 4 ----
    dcf_result: dict           # dcf_valuation 输出（base 情景）
    sensitivity_matrix: dict   # sensitivity_analysis 输出
    target_price_range: dict   # {"low": .., "mid": .., "high": ..}
    current_price: float       # 当前股价（冗余字段，方便报告引用）

    # ---- Agent 4 输出 ----
    report_markdown: str       # 最终 Markdown 研报

    # ---- 流程控制 ----
    error_log: list[str]       # 各 Agent 累积写入的错误/警告
    current_step: str          # 当前节点标识（便于日志）
    retry_count: int           # 反思循环计数
    review_feedback: str       # 反思节点写给下一轮分析师的提示
    review_decision: str       # 审核决策：pass | retry | degraded（路由用）
