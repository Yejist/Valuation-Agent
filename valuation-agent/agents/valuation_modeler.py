"""Agent 3：估值计算 Agent。

设计：FCF 推算和 DCF 计算都由 Python 工具完成，LLM 只做合理性审查与文字总结。
- 工具 ``run_dcf`` / ``run_sensitivity`` 直接调用 tools/dcf_model.py 中的纯函数，
  并把结果写入 captured；
- LLM 在 prompt 引导下输出一个 JSON 摘要（包含 valuation_warnings），主要是为了
  让审核节点能基于结构化字段路由。
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from prompts import VALUATION_PROMPT
from schemas.state import AgentState
from tools.dcf_model import dcf_valuation, sensitivity_analysis
from utils.llm import get_llm
from utils.parsing import extract_json_block, last_ai_text

DEFAULT_TERMINAL_GROWTH = 0.025
DEFAULT_WACC = 0.09


# ---------------------------------------------------------------------------
# FCF 推算（纯函数，独立于 LLM）
# ---------------------------------------------------------------------------
def _project_fcfs(
    financials: dict,
    revenue_growth: float,
    years: int = 5,
) -> list[float]:
    """根据近一年的「OCF - CapEx」做基数，按营收增速线性外推未来 5 年 FCF。

    简化处理：假设未来年份的 FCF/营收 比率与最近一年保持一致。
    """
    inc = financials.get("income_statement") or []
    cf = financials.get("cash_flow") or []
    if not inc or not cf:
        return [0.0] * years

    latest_inc = inc[0]
    latest_cf = cf[0]
    revenue = float(latest_inc.get("营业总收入") or latest_inc.get("营业收入") or 0)
    operating_cf = float(latest_cf.get("经营活动产生的现金流量净额") or 0)
    capex = float(latest_cf.get("购建固定资产、无形资产和其他长期资产所支付的现金") or 0)

    base_fcf = operating_cf - capex
    if revenue <= 0 or base_fcf == 0:
        return [base_fcf] * years if base_fcf else [0.0] * years

    # 用 base_fcf / revenue 作为「FCF 转化率」，未来逐年放大
    fcf_margin = base_fcf / revenue
    fcfs = []
    proj_rev = revenue
    for _ in range(years):
        proj_rev *= 1 + revenue_growth
        fcfs.append(round(proj_rev * fcf_margin, 2))
    return fcfs


def _net_debt(financials: dict) -> float:
    """净有息负债 = 短期借款 + 长期借款 + 应付债券 - 货币资金（缺失项按 0 处理）。"""
    bs = financials.get("balance_sheet") or []
    if not bs:
        return 0.0
    latest = bs[0]
    def _f(*keys):
        for k in keys:
            v = latest.get(k)
            if v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
        return 0.0
    short_debt = _f("短期借款")
    long_debt = _f("长期借款")
    bonds = _f("应付债券")
    cash = _f("货币资金")
    return short_debt + long_debt + bonds - cash


# ---------------------------------------------------------------------------
# Agent 构造
# ---------------------------------------------------------------------------
def _build_agent(captured: dict[str, Any], context: dict):
    """LLM 触发 run_dcf / run_sensitivity；FCF 序列由工具内的辅助函数生成。"""

    base_growth_assumption = float(
        context.get("growth_assumptions", {}).get("base", {}).get("revenue_growth", 0.05)
    )
    wacc = float(context.get("wacc_estimate") or DEFAULT_WACC)
    shares = float(context.get("shares_outstanding") or 1)
    financials = context.get("financials") or {}

    @tool
    def run_dcf(
        terminal_growth_rate: float = DEFAULT_TERMINAL_GROWTH,
        wacc_override: float | None = None,
    ) -> dict:
        """运行两阶段 DCF。FCF 序列、净债务、股本由系统自动从 state 推算，
        LLM 只需指定永续增长率（建议 2-3%），可选地覆盖 WACC。"""
        fcfs = _project_fcfs(financials, base_growth_assumption)
        nd = _net_debt(financials)
        # 先缓存输入，确保即便 dcf_valuation 抛 ValueError，外层兜底也能复用而不必重算
        captured["base_fcfs"] = fcfs
        captured["net_debt"] = nd
        used_wacc = float(wacc_override) if wacc_override is not None else wacc
        try:
            res = dcf_valuation(
                free_cash_flows=fcfs,
                terminal_growth_rate=terminal_growth_rate,
                wacc=used_wacc,
                net_debt=nd,
                shares_outstanding=shares,
            )
            captured["dcf_result"] = res
            return res
        except ValueError as exc:
            err = {"error": str(exc)}
            captured["dcf_error"] = err
            return err

    @tool
    def run_sensitivity(terminal_growth_center: float = DEFAULT_TERMINAL_GROWTH) -> dict:
        """运行 5x5 敏感性分析（WACC ±2pct × 永续增长率 ±1pct）。"""
        fcfs = captured.get("base_fcfs") or _project_fcfs(financials, base_growth_assumption)
        nd = captured.get("net_debt", _net_debt(financials))
        captured.setdefault("base_fcfs", fcfs)
        captured.setdefault("net_debt", nd)
        sa = sensitivity_analysis(
            base_fcfs=fcfs,
            net_debt=nd,
            shares=shares,
            base_wacc=wacc,
            base_growth=terminal_growth_center,
        )
        captured["sensitivity_matrix"] = sa
        return {
            "wacc_axis": sa["wacc_axis"],
            "growth_axis": sa["growth_axis"],
            "matrix_summary": {
                "min": min((v for row in sa["matrix"] for v in row if v is not None), default=None),
                "max": max((v for row in sa["matrix"] for v in row if v is not None), default=None),
            },
        }

    llm = get_llm(temperature=0)
    return create_react_agent(
        llm,
        tools=[run_dcf, run_sensitivity],
        prompt=VALUATION_PROMPT,
    )


def _percentile(values: list[float], q: float) -> float | None:
    """简单分位数实现，避免引入 numpy 依赖到这条路径。"""
    arr = sorted(v for v in values if v is not None)
    if not arr:
        return None
    k = (len(arr) - 1) * q
    f = int(k)
    c = min(f + 1, len(arr) - 1)
    if f == c:
        return arr[f]
    return arr[f] + (arr[c] - arr[f]) * (k - f)


def run_valuation_modeler(state: AgentState) -> dict:
    """运行估值计算 Agent，输出 DCF 结果 + 敏感性 + 目标价区间。"""
    print("[Valuation] 开始执行...")
    t0 = time.time()

    error_log = list(state.get("error_log", []))
    financials = state.get("raw_financials") or {}
    stock_info = state.get("stock_info") or {}
    growth = state.get("growth_assumptions") or {}
    wacc = state.get("wacc_estimate") or DEFAULT_WACC
    shares = stock_info.get("total_shares") or 0
    current_price = float(stock_info.get("current_price") or 0)

    if not financials.get("income_statement") or shares <= 0:
        error_log.append("[Valuation] 输入不完整（缺少财报或总股本），无法估值")
        return {
            "dcf_result": {},
            "sensitivity_matrix": {},
            "target_price_range": {},
            "current_price": current_price,
            "error_log": error_log,
            "current_step": "valued",
        }

    captured: dict[str, Any] = {}
    context = {
        "financials": financials,
        "growth_assumptions": growth,
        "wacc_estimate": wacc,
        "shares_outstanding": shares,
    }
    agent = _build_agent(captured, context)

    user_msg = {
        "role": "user",
        "content": (
            f"请对 {stock_info.get('company_name')} ({stock_info.get('stock_code')}) 进行 DCF 估值。\n"
            f"WACC={wacc}, 总股本={shares} 股, 当前股价={current_price} 元\n"
            f"base 情景营收增速={growth.get('base', {}).get('revenue_growth')}\n"
            "请：(1) 调用 run_dcf 计算 base 情景 DCF；"
            "(2) 调用 run_sensitivity 生成敏感性矩阵；"
            "(3) 输出合理性检查总结 + JSON 摘要。"
        ),
    }

    final_text = ""
    try:
        result = agent.invoke({"messages": [user_msg]}, config={"recursion_limit": 25})
        final_text = last_ai_text(result)
    except Exception as exc:  # noqa: BLE001
        error_log.append(f"[Valuation] Agent 执行异常: {exc!s}")

    # 兜底：如果 LLM 没调 run_dcf，就直接用 base 假设算一次
    if "dcf_result" not in captured:
        try:
            fcfs = captured.get("base_fcfs") or _project_fcfs(
                financials, float(growth.get("base", {}).get("revenue_growth", 0.05))
            )
            nd = captured.get("net_debt", _net_debt(financials))
            captured["base_fcfs"] = fcfs
            captured["net_debt"] = nd
            captured["dcf_result"] = dcf_valuation(
                free_cash_flows=fcfs,
                terminal_growth_rate=DEFAULT_TERMINAL_GROWTH,
                wacc=float(wacc),
                net_debt=nd,
                shares_outstanding=shares,
            )
            error_log.append("[Valuation] LLM 未调用 run_dcf，使用 base 假设兜底计算")
        except Exception as exc:  # noqa: BLE001
            error_log.append(f"[Valuation] 兜底 DCF 失败: {exc!s}")

    if "sensitivity_matrix" not in captured and "base_fcfs" in captured:
        try:
            captured["sensitivity_matrix"] = sensitivity_analysis(
                base_fcfs=captured["base_fcfs"],
                net_debt=captured.get("net_debt", 0.0),
                shares=shares,
                base_wacc=float(wacc),
                base_growth=DEFAULT_TERMINAL_GROWTH,
            )
        except Exception as exc:  # noqa: BLE001
            error_log.append(f"[Valuation] 兜底敏感性失败: {exc!s}")

    dcf_result = captured.get("dcf_result", {}) or {}
    sensitivity = captured.get("sensitivity_matrix", {}) or {}

    parsed = extract_json_block(final_text) or {}
    target = parsed.get("target_price_range") if isinstance(parsed, dict) else None
    if not (isinstance(target, dict) and {"low", "mid", "high"}.issubset(target)):
        flat = [v for row in sensitivity.get("matrix", []) for v in row if v is not None]
        target = {
            "low": _percentile(flat, 0.25),
            "mid": _percentile(flat, 0.50),
            "high": _percentile(flat, 0.75),
        }

    # 合理性检查（写入 error_log 供审核节点读取）
    vps = dcf_result.get("value_per_share")
    if isinstance(vps, (int, float)):
        if current_price > 0 and abs(vps / current_price - 1) > 1.0:
            error_log.append(
                f"[Valuation/Warning] 每股价值 {vps:.2f} 偏离当前股价 {current_price:.2f} 超过 100%"
            )
        if vps < 0:
            error_log.append(f"[Valuation/Critical] 每股价值为负 ({vps:.2f})，估值假设可能有问题")
    if isinstance(dcf_result.get("enterprise_value"), (int, float)) and dcf_result["enterprise_value"] < 0:
        error_log.append("[Valuation/Critical] 企业价值为负")

    elapsed = time.time() - t0
    print(
        f"[Valuation] 完成，耗时 {elapsed:.1f}s | "
        f"每股价值={vps} | 目标价 mid={target.get('mid') if target else None} | "
        f"当前股价={current_price}"
    )

    return {
        "dcf_result": dcf_result,
        "sensitivity_matrix": sensitivity,
        "target_price_range": target or {},
        "current_price": current_price,
        "error_log": error_log,
        "current_step": "valued",
    }
