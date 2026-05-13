"""tools/financial_calc.py + tools/stock_data.py 的单元测试。

财务计算用合成数据测试，避免依赖网络；akshare 接口测试用 ``@pytest.mark.network``
标记，未联网时可用 ``-m 'not network'`` 跳过。
"""

from __future__ import annotations

import math

import pytest

from tools.financial_calc import (
    calc_cashflow_quality,
    calc_growth,
    calc_profitability,
    calc_solvency,
)


# ---------------------------------------------------------------------------
# 合成财务数据：构造 4 年简单算例，便于手算核对
# ---------------------------------------------------------------------------
def _fixture_financials() -> dict:
    """生成 4 年合成财务数据（按报告日倒序，最新在前）。

    设计：营收逐年 100→110→121→133.1（每年 +10%），便于核对 CAGR 和 YoY。
    """
    income = []
    balance = []
    cashflow = []
    revenues = [133.1, 121.0, 110.0, 100.0]
    profits = [20.0, 15.0, 11.0, 8.0]
    dates = ["20251231", "20241231", "20231231", "20221231"]

    for date, rev, np in zip(dates, revenues, profits):
        income.append(
            {
                "报告日": date,
                "营业总收入": rev,
                "营业收入": rev,
                "营业成本": rev * 0.6,  # 毛利率 40%
                "营业利润": np * 1.3,
                "净利润": np,
                "归属于母公司所有者的净利润": np,
                "利息支出": 1.0,
            }
        )
        balance.append(
            {
                "报告日": date,
                "资产总计": 1000.0,
                "负债合计": 400.0,
                "所有者权益(或股东权益)合计": 600.0,
                "流动资产合计": 300.0,
                "流动负债合计": 200.0,
            }
        )
        cashflow.append(
            {
                "报告日": date,
                "经营活动产生的现金流量净额": np * 1.2,  # OCF/NP = 1.2
            }
        )

    return {
        "income_statement": income,
        "balance_sheet": balance,
        "cash_flow": cashflow,
    }


# ---------------------------------------------------------------------------
# 财务计算器
# ---------------------------------------------------------------------------
def test_profitability_basic():
    res = calc_profitability(_fixture_financials())
    assert res["years"][0] == "20251231"
    # 毛利率：(100% - 60%) = 40%
    assert all(math.isclose(g, 0.4, abs_tol=1e-4) for g in res["gross_margin"])
    # 净利率最新：20 / 133.1 ≈ 0.1503
    assert math.isclose(res["net_margin"][0], round(20 / 133.1, 4), abs_tol=1e-4)
    # ROE 最新：20 / 600 ≈ 0.0333
    assert math.isclose(res["roe"][0], round(20 / 600, 4), abs_tol=1e-4)
    # ROA 最新：20 / 1000 = 0.02
    assert math.isclose(res["roa"][0], 0.02, abs_tol=1e-4)


def test_growth_yoy_and_cagr():
    res = calc_growth(_fixture_financials())
    # 营收 YoY：133.1/121-1 = 0.10
    assert math.isclose(res["revenue_yoy"][0], 0.10, abs_tol=1e-4)
    # 最旧一年 YoY 应为 None（无前一期数据）
    assert res["revenue_yoy"][-1] is None
    # 3 年营收 CAGR：(133.1/100)^(1/3)-1 = 0.10
    assert math.isclose(res["revenue_cagr_3y"], 0.10, abs_tol=1e-4)


def test_solvency_basic():
    res = calc_solvency(_fixture_financials())
    # 资产负债率：400/1000 = 0.4
    assert math.isclose(res["debt_to_asset"][0], 0.4, abs_tol=1e-4)
    # 流动比率：300/200 = 1.5
    assert math.isclose(res["current_ratio"][0], 1.5, abs_tol=1e-4)


def test_cashflow_quality_basic():
    res = calc_cashflow_quality(_fixture_financials())
    # OCF / NP = 1.2
    assert all(math.isclose(r, 1.2, abs_tol=1e-4) for r in res["ocf_to_net_profit"])


def test_handles_empty_input():
    """空输入应返回空结构而不是报错。"""
    empty = {"income_statement": [], "balance_sheet": [], "cash_flow": []}
    for fn in (calc_profitability, calc_growth, calc_solvency, calc_cashflow_quality):
        res = fn(empty)
        assert "years" in res
        assert res["years"] == []


def test_handles_missing_fields():
    """缺失关键字段时对应指标为 None，但不抛异常。"""
    bad = {
        "income_statement": [{"报告日": "20251231"}],  # 没有营收/利润
        "balance_sheet": [{"报告日": "20251231"}],
        "cash_flow": [{"报告日": "20251231"}],
    }
    prof = calc_profitability(bad)
    assert prof["gross_margin"] == [None]
    assert prof["roe"] == [None]
    grow = calc_growth(bad)
    assert grow["revenue_yoy"] == [None]


def test_handles_zero_division():
    """分母为 0 时返回 None。"""
    bad = {
        "income_statement": [{"报告日": "20251231", "营业总收入": 0, "营业成本": 0, "净利润": 10}],
        "balance_sheet": [
            {"报告日": "20251231", "资产总计": 0, "负债合计": 0, "所有者权益(或股东权益)合计": 0,
             "流动资产合计": 0, "流动负债合计": 0}
        ],
        "cash_flow": [{"报告日": "20251231", "经营活动产生的现金流量净额": 5}],
    }
    prof = calc_profitability(bad)
    assert prof["net_margin"][0] is None  # 分母为 0
    assert prof["roe"][0] is None
    cf = calc_cashflow_quality(bad)
    # OCF/NP = 5/10 = 0.5
    assert cf["ocf_to_net_profit"][0] == 0.5


# ---------------------------------------------------------------------------
# akshare 接口（需要外网，标记为 network 测试）
# ---------------------------------------------------------------------------
@pytest.mark.network
def test_get_financial_statements_real():
    """用茅台 600519 验证真实接口。需要外网。"""
    from tools.stock_data import get_financial_statements

    fs = get_financial_statements("600519", years=3)
    assert fs["stock_code"] == "600519"
    # 至少能拿到利润表
    assert len(fs["income_statement"]) >= 1
    latest = fs["income_statement"][0]
    assert "报告日" in latest
    assert latest.get("营业总收入") is not None and latest["营业总收入"] > 0
