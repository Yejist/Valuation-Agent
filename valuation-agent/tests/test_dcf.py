"""DCF 模型单元测试。"""

from __future__ import annotations

import math

import pytest

from tools.dcf_model import dcf_valuation, sensitivity_analysis


def test_dcf_textbook_example():
    """教科书算例：FCF=[100]*5, WACC=10%, g=2%, 净债务=0, 股本=1。

    手算：
      PV(FCF) = Σ_{t=1..5} 100/1.1^t
              = 100*(1/1.1+1/1.21+1/1.331+1/1.4641+1/1.61051)
              ≈ 90.9091+82.6446+75.1315+68.3013+62.0921
              ≈ 379.0787
      TV       = 100*1.02/(0.10-0.02) = 102/0.08 = 1275.0
      PV(TV)   = 1275.0 / 1.1^5 = 1275.0 / 1.61051 ≈ 791.6713
      EV       ≈ 379.0787 + 791.6713 ≈ 1170.75
    """
    result = dcf_valuation(
        free_cash_flows=[100.0] * 5,
        terminal_growth_rate=0.02,
        wacc=0.10,
        net_debt=0.0,
        shares_outstanding=1,
    )
    assert math.isclose(sum(result["pv_fcfs"]), 379.0787, abs_tol=1e-2)
    assert math.isclose(result["terminal_value"], 1275.0, abs_tol=1e-2)
    assert math.isclose(result["pv_terminal_value"], 791.6713, abs_tol=1e-2)
    assert math.isclose(result["enterprise_value"], 1170.75, abs_tol=1e-1)
    assert result["equity_value"] == result["enterprise_value"]
    assert math.isclose(result["value_per_share"], 1170.75, abs_tol=1e-1)


def test_dcf_with_net_debt_and_shares():
    """带净债务和股本的常规算例：股权价值 = EV - 净债务，每股 = 股权 / 股本。"""
    result = dcf_valuation(
        free_cash_flows=[50, 60, 70, 80, 90],
        terminal_growth_rate=0.03,
        wacc=0.12,
        net_debt=200.0,
        shares_outstanding=10,
    )
    # 手工核对核心关系
    assert math.isclose(
        result["equity_value"], result["enterprise_value"] - 200.0, abs_tol=1e-4
    )
    assert math.isclose(
        result["value_per_share"], result["equity_value"] / 10, abs_tol=1e-4
    )
    # PV(FCF) 数量应等于输入 FCF 的数量
    assert len(result["pv_fcfs"]) == 5


def test_dcf_rejects_invalid_wacc():
    """WACC <= 永续增长率时应抛 ValueError（终值发散）。"""
    with pytest.raises(ValueError):
        dcf_valuation([100] * 5, terminal_growth_rate=0.10, wacc=0.10, net_debt=0, shares_outstanding=1)
    with pytest.raises(ValueError):
        dcf_valuation([100] * 5, terminal_growth_rate=0.12, wacc=0.10, net_debt=0, shares_outstanding=1)


def test_dcf_rejects_zero_shares():
    with pytest.raises(ValueError):
        dcf_valuation([100], terminal_growth_rate=0.02, wacc=0.10, net_debt=0, shares_outstanding=0)


def test_dcf_rejects_empty_fcfs():
    with pytest.raises(ValueError):
        dcf_valuation([], terminal_growth_rate=0.02, wacc=0.10, net_debt=0, shares_outstanding=1)


def test_sensitivity_matrix_shape_and_monotonicity():
    """敏感性矩阵：形状正确，且 WACC↑ 时每股价值单调下降，g↑ 时单调上升。"""
    sa = sensitivity_analysis(
        base_fcfs=[100] * 5,
        net_debt=0,
        shares=1,
        base_wacc=0.10,
        base_growth=0.02,
    )
    assert len(sa["wacc_axis"]) == 5
    assert len(sa["growth_axis"]) == 5
    assert len(sa["matrix"]) == 5
    assert all(len(row) == 5 for row in sa["matrix"])

    # 固定 g（取列），WACC 增大 → 每股价值减小
    for col in range(5):
        col_vals = [sa["matrix"][r][col] for r in range(5) if sa["matrix"][r][col] is not None]
        assert col_vals == sorted(col_vals, reverse=True), f"WACC 单调性失败 col={col}"

    # 固定 WACC（取行），g 增大 → 每股价值增大
    for row in range(5):
        row_vals = [sa["matrix"][row][c] for c in range(5) if sa["matrix"][row][c] is not None]
        assert row_vals == sorted(row_vals), f"g 单调性失败 row={row}"


def test_sensitivity_handles_invalid_cells():
    """当矩阵中某些单元格 WACC <= g 时应填 None 而不崩溃。"""
    sa = sensitivity_analysis(
        base_fcfs=[100] * 5,
        wacc_range=(0.03, 0.05),
        growth_range=(0.04, 0.06),
        net_debt=0,
        shares=1,
    )
    flat = [v for row in sa["matrix"] for v in row]
    assert any(v is None for v in flat)
