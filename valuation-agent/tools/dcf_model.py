"""两阶段现金流折现（DCF）估值模型。

阶段 1：5 年（默认）显式预测期，使用调用方传入的逐年自由现金流。
阶段 2：永续增长模型计算终值（Gordon growth model）。

公式：
    EV  = Σ_{t=1..N} FCF_t / (1+WACC)^t  +  TV / (1+WACC)^N
    TV  = FCF_N * (1+g) / (WACC - g)
    Equity = EV - NetDebt
    每股价值 = Equity / SharesOutstanding
"""

from __future__ import annotations

from typing import Any


def dcf_valuation(
    free_cash_flows: list[float],
    terminal_growth_rate: float,
    wacc: float,
    net_debt: float,
    shares_outstanding: int | float,
) -> dict[str, Any]:
    """两阶段 DCF 估值。

    Args:
        free_cash_flows: 显式预测期内逐年自由现金流（通常 5 年），单位与 ``net_debt`` 保持一致。
        terminal_growth_rate: 永续增长率 g，需小于 ``wacc``。
        wacc: 加权平均资本成本，例如 ``0.09`` 表示 9%。
        net_debt: 净有息负债（有息负债 - 现金），用以从企业价值还原股权价值。
        shares_outstanding: 总股本，用于折算每股价值。

    Returns:
        ``{
            "enterprise_value":  企业价值,
            "equity_value":      股权价值,
            "value_per_share":   每股价值,
            "pv_fcfs":           [各年 FCF 的现值, ...],
            "pv_terminal_value": 终值现值,
            "terminal_value":    未折现的终值,
            "assumptions":       回显输入假设,
        }``

    Raises:
        ValueError: 当 ``wacc <= terminal_growth_rate``（永续增长公式发散）或股本 <= 0。
    """
    if wacc <= terminal_growth_rate:
        raise ValueError(
            f"WACC ({wacc}) 必须大于永续增长率 ({terminal_growth_rate})，否则终值发散"
        )
    if shares_outstanding is None or shares_outstanding <= 0:
        raise ValueError("shares_outstanding 必须为正数")
    if not free_cash_flows:
        raise ValueError("free_cash_flows 不能为空")

    pv_fcfs: list[float] = []
    for t, fcf in enumerate(free_cash_flows, start=1):
        pv_fcfs.append(fcf / (1 + wacc) ** t)

    n = len(free_cash_flows)
    terminal_value = free_cash_flows[-1] * (1 + terminal_growth_rate) / (wacc - terminal_growth_rate)
    pv_terminal_value = terminal_value / (1 + wacc) ** n

    enterprise_value = sum(pv_fcfs) + pv_terminal_value
    equity_value = enterprise_value - net_debt
    value_per_share = equity_value / shares_outstanding

    return {
        "enterprise_value": round(enterprise_value, 2),
        "equity_value": round(equity_value, 2),
        "value_per_share": round(value_per_share, 4),
        "pv_fcfs": [round(v, 2) for v in pv_fcfs],
        "pv_terminal_value": round(pv_terminal_value, 2),
        "terminal_value": round(terminal_value, 2),
        "assumptions": {
            "free_cash_flows": list(free_cash_flows),
            "terminal_growth_rate": terminal_growth_rate,
            "wacc": wacc,
            "net_debt": net_debt,
            "shares_outstanding": shares_outstanding,
        },
    }


def sensitivity_analysis(
    base_fcfs: list[float],
    wacc_range: tuple[float, float] | None = None,
    growth_range: tuple[float, float] | None = None,
    net_debt: float = 0.0,
    shares: int | float = 1,
    base_wacc: float = 0.09,
    base_growth: float = 0.025,
    grid_size: int = 5,
) -> dict[str, Any]:
    """生成 WACC × 永续增长率的二维敏感性矩阵。

    默认：WACC 在 base ± 2pct 范围内取 5 个值，永续增长率在 base ± 1pct 范围内取 5 个值。

    Args:
        base_fcfs: 基准 FCF 序列（同 dcf_valuation 的 free_cash_flows）。
        wacc_range: WACC 区间 (low, high)；为 None 时按 ``base_wacc ± 0.02`` 自动生成。
        growth_range: 永续增长率区间 (low, high)；为 None 时按 ``base_growth ± 0.01`` 自动生成。
        net_debt: 净债务，传给 DCF。
        shares: 总股本，传给 DCF。
        base_wacc / base_growth: 当未提供 range 时用作中心点。
        grid_size: 矩阵边长，默认 5。

    Returns:
        ``{
            "wacc_axis":    [...],
            "growth_axis":  [...],
            "matrix":       [[每股价值, ...], ...]   # rows=WACC, cols=growth
        }``
    """
    if wacc_range is None:
        wacc_range = (base_wacc - 0.02, base_wacc + 0.02)
    if growth_range is None:
        growth_range = (base_growth - 0.01, base_growth + 0.01)

    def _linspace(lo: float, hi: float, n: int) -> list[float]:
        if n == 1:
            return [(lo + hi) / 2]
        step = (hi - lo) / (n - 1)
        return [round(lo + i * step, 6) for i in range(n)]

    wacc_axis = _linspace(*wacc_range, grid_size)
    growth_axis = _linspace(*growth_range, grid_size)

    matrix: list[list[float | None]] = []
    for w in wacc_axis:
        row: list[float | None] = []
        for g in growth_axis:
            try:
                res = dcf_valuation(
                    free_cash_flows=base_fcfs,
                    terminal_growth_rate=g,
                    wacc=w,
                    net_debt=net_debt,
                    shares_outstanding=shares,
                )
                row.append(res["value_per_share"])
            except ValueError:
                # WACC <= g 的格子写 None，下游渲染时跳过
                row.append(None)
        matrix.append(row)

    return {
        "wacc_axis": wacc_axis,
        "growth_axis": growth_axis,
        "matrix": matrix,
    }


__all__ = ["dcf_valuation", "sensitivity_analysis"]
