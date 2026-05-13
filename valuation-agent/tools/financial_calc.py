"""财务指标计算（纯函数，不依赖 LLM 与外部 API）。

输入约定：``financials`` 是 ``tools.stock_data.get_financial_statements`` 的返回值，
即包含 ``income_statement`` / ``balance_sheet`` / ``cash_flow`` 三张表的 dict，每张
表是「按报告日倒序排列」的 list[dict]（最新年报在 0）。

所有比率结果保留 4 位小数；任何缺失或除零情况返回 ``None``，避免污染下游。
"""

from __future__ import annotations

from typing import Any, Iterable

# ---------------------------------------------------------------------------
# 通用辅助
# ---------------------------------------------------------------------------
ROUND_DIGITS = 4


def _num(d: dict | None, *keys: str) -> float | None:
    """从 dict 中按多个候选键名顺序取第一个非空数值。"""
    if not d:
        return None
    for k in keys:
        if k in d and d[k] is not None:
            try:
                v = float(d[k])
            except (TypeError, ValueError):
                continue
            return v
    return None


def _safe_div(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den == 0:
        return None
    return round(num / den, ROUND_DIGITS)


def _by_year(rows: Iterable[dict]) -> list[tuple[str, dict]]:
    """返回 [(报告日, row), ...]，按报告日倒序（最新在前）。"""
    out = []
    for r in rows or []:
        date = str(r.get("报告日", ""))
        if date:
            out.append((date, r))
    out.sort(key=lambda x: x[0], reverse=True)
    return out


# ---------------------------------------------------------------------------
# 公开函数
# ---------------------------------------------------------------------------
def calc_profitability(financials: dict) -> dict[str, Any]:
    """计算盈利能力指标：毛利率、净利率、ROE、ROA。

    返回结构：
    ``{
        "years": ["20251231", ...],
        "gross_margin":  [...],   # 毛利率 = (营收 - 营业成本) / 营收
        "net_margin":    [...],   # 净利率 = 净利润 / 营业总收入
        "roe":           [...],   # 净利润 / 股东权益
        "roa":           [...],   # 净利润 / 总资产
    }``
    """
    inc_rows = _by_year(financials.get("income_statement", []))
    bs_rows = dict(_by_year(financials.get("balance_sheet", [])))

    years, gm, nm, roe, roa = [], [], [], [], []
    for date, inc in inc_rows:
        rev = _num(inc, "营业总收入", "营业收入")
        cost = _num(inc, "营业成本")
        net_profit = _num(inc, "净利润", "归属于母公司所有者的净利润")

        bs = bs_rows.get(date, {})
        equity = _num(
            bs,
            "所有者权益(或股东权益)合计",
            "归属于母公司股东权益合计",
            "股东权益合计",
        )
        assets = _num(bs, "资产总计")

        years.append(date)
        gm.append(_safe_div((rev - cost) if (rev is not None and cost is not None) else None, rev))
        nm.append(_safe_div(net_profit, rev))
        roe.append(_safe_div(net_profit, equity))
        roa.append(_safe_div(net_profit, assets))

    return {
        "years": years,
        "gross_margin": gm,
        "net_margin": nm,
        "roe": roe,
        "roa": roa,
    }


def calc_growth(financials: dict) -> dict[str, Any]:
    """计算成长性指标：YoY 营收/净利润增速 + 3 年 CAGR。"""
    inc_rows = _by_year(financials.get("income_statement", []))

    years = [d for d, _ in inc_rows]
    revenues = [_num(r, "营业总收入", "营业收入") for _, r in inc_rows]
    profits = [
        _num(r, "净利润", "归属于母公司所有者的净利润") for _, r in inc_rows
    ]

    def _yoy(series: list[float | None]) -> list[float | None]:
        out: list[float | None] = []
        for i, v in enumerate(series):
            prev = series[i + 1] if i + 1 < len(series) else None
            if v is None or prev is None or prev == 0:
                out.append(None)
            else:
                out.append(round((v - prev) / abs(prev), ROUND_DIGITS))
        return out

    def _cagr(series: list[float | None], n: int = 3) -> float | None:
        # series 是「最新在前」，CAGR_n = (latest / latest_n_periods_ago) ** (1/n) - 1
        if len(series) <= n:
            return None
        latest, base = series[0], series[n]
        if latest is None or base is None or base <= 0:
            return None
        return round((latest / base) ** (1 / n) - 1, ROUND_DIGITS)

    return {
        "years": years,
        "revenue_yoy": _yoy(revenues),
        "net_profit_yoy": _yoy(profits),
        "revenue_cagr_3y": _cagr(revenues, 3),
        "net_profit_cagr_3y": _cagr(profits, 3),
    }


def calc_solvency(financials: dict) -> dict[str, Any]:
    """计算偿债能力指标：资产负债率、流动比率、利息保障倍数。"""
    bs_rows = _by_year(financials.get("balance_sheet", []))
    inc_rows = dict(_by_year(financials.get("income_statement", [])))

    years, debt_ratio, current_ratio, interest_cov = [], [], [], []
    for date, bs in bs_rows:
        assets = _num(bs, "资产总计")
        liab = _num(bs, "负债合计")
        cur_a = _num(bs, "流动资产合计", "流动资产")
        cur_l = _num(bs, "流动负债合计", "流动负债")

        inc = inc_rows.get(date, {})
        ebit = _num(inc, "营业利润")
        # 利息支出口径：sina 利润表里通常叫「利息费用」或「财务费用」中的子项；这里
        # 简单用「利息支出」字段，缺失则 None
        interest = _num(inc, "利息支出", "财务费用-利息支出")

        years.append(date)
        debt_ratio.append(_safe_div(liab, assets))
        current_ratio.append(_safe_div(cur_a, cur_l))
        interest_cov.append(_safe_div(ebit, interest))

    return {
        "years": years,
        "debt_to_asset": debt_ratio,
        "current_ratio": current_ratio,
        "interest_coverage": interest_cov,
    }


def calc_cashflow_quality(financials: dict) -> dict[str, Any]:
    """计算现金流质量：经营现金流 / 净利润 比率。

    >1 表示现金流强于账面利润，是质量较好的信号；<0 通常意味着公司「赚利润不赚钱」。
    """
    cf_rows = _by_year(financials.get("cash_flow", []))
    inc_rows = dict(_by_year(financials.get("income_statement", [])))

    years, ratio, ocf, np_list = [], [], [], []
    for date, cf in cf_rows:
        operating = _num(cf, "经营活动产生的现金流量净额")
        inc = inc_rows.get(date, {})
        net_profit = _num(inc, "净利润", "归属于母公司所有者的净利润")

        years.append(date)
        ocf.append(operating)
        np_list.append(net_profit)
        ratio.append(_safe_div(operating, net_profit))

    return {
        "years": years,
        "operating_cf": ocf,
        "net_profit": np_list,
        "ocf_to_net_profit": ratio,
    }


__all__ = [
    "calc_profitability",
    "calc_growth",
    "calc_solvency",
    "calc_cashflow_quality",
]
