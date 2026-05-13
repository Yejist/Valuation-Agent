"""A 股财务与行情数据采集封装（基于 akshare 免费接口）。

所有函数遵循统一约定：
- 失败时返回 ``{"error": <message>, ...}``，不向上抛异常；
- 数值统一转换为 Python 原生 ``float`` / ``int``，避免下游 JSON 序列化时遇到
  ``numpy`` / ``pandas`` 特殊类型。
"""

from __future__ import annotations

import datetime as dt
import math
import time
from typing import Any, Callable

import akshare as ak
import pandas as pd


# 重试外部 API 调用：A 股数据接口（尤其是 EastMoney 系列）经常出现瞬时
# 网络抖动或 502，简单的指数退避能显著提高成功率。
def _retry(func: Callable, *, attempts: int = 3, delay: float = 1.0):
    last_exc: Exception | None = None
    for i in range(attempts):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if i < attempts - 1:
                time.sleep(delay * (2 ** i))
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _normalize_code(stock_code: str) -> tuple[str, str]:
    """将 6 位股票代码拆解为 ``(纯代码, 带交易所前缀代码)``。

    sina 的财报接口要求传入形如 ``sh600519`` / ``sz000858`` 的代码。
    """
    code = str(stock_code).strip().lower().replace("sh", "").replace("sz", "")
    code = code.zfill(6)
    if code.startswith(("60", "68", "9")):
        prefix = "sh"
    elif code.startswith(("0", "2", "3")):
        prefix = "sz"
    else:
        prefix = "sh"
    return code, f"{prefix}{code}"


def _to_native(value: Any) -> Any:
    """把 numpy / pandas 数值转成 Python 原生类型，NaN 转 None。"""
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):
        try:
            v = value.item()
        except Exception:
            return value
        if isinstance(v, float) and math.isnan(v):
            return None
        return v
    return value


def _filter_annual(df: pd.DataFrame, date_col: str = "报告日", years: int = 5) -> pd.DataFrame:
    """从季度财报中筛出最近 ``years`` 个年报（报告日期以 1231 结尾）。"""
    if df is None or df.empty or date_col not in df.columns:
        return pd.DataFrame()
    annual = df[df[date_col].astype(str).str.endswith("1231")].copy()
    annual = annual.sort_values(date_col, ascending=False).head(years)
    return annual


def _row_to_dict(row: pd.Series) -> dict[str, Any]:
    return {str(k): _to_native(v) for k, v in row.items()}


def _recent_quarter_ends(n: int, today: dt.date | None = None) -> list[str]:
    """生成最近 n 个已过去的季度末日期（YYYYMMDD），按时间倒序。"""
    today = today or dt.date.today()
    quarter_ends = ((3, 31), (6, 30), (9, 30), (12, 31))
    year, quarter_idx = today.year, (today.month - 1) // 3
    # 跳过尚未结束的当前季度
    m, d = quarter_ends[quarter_idx]
    if dt.date(year, m, d) > today:
        quarter_idx -= 1
        if quarter_idx < 0:
            quarter_idx = 3
            year -= 1
    out: list[str] = []
    for _ in range(n):
        m, d = quarter_ends[quarter_idx]
        out.append(f"{year:04d}{m:02d}{d:02d}")
        quarter_idx -= 1
        if quarter_idx < 0:
            quarter_idx = 3
            year -= 1
    return out


# ---------------------------------------------------------------------------
# 公共接口
# ---------------------------------------------------------------------------
def get_financial_statements(stock_code: str, years: int = 5) -> dict[str, Any]:
    """获取最近 ``years`` 年的三大财务报表（年报）。

    Args:
        stock_code: 6 位 A 股代码，例如 ``"600519"``。
        years: 取最近多少年的年报，默认 5 年。

    Returns:
        ``{
            "stock_code": "600519",
            "income_statement": [...]  # list of dict, 按年份倒序
            "balance_sheet":   [...],
            "cash_flow":       [...],
            "errors":          [...],   # 单表失败时记录原因
        }``

        若三张表全部失败，会额外携带 ``"error"`` 字段。
    """
    code, sina_code = _normalize_code(stock_code)
    result: dict[str, Any] = {
        "stock_code": code,
        "income_statement": [],
        "balance_sheet": [],
        "cash_flow": [],
        "errors": [],
    }

    statement_specs = [
        ("income_statement", "利润表"),
        ("balance_sheet", "资产负债表"),
        ("cash_flow", "现金流量表"),
    ]
    for key, sina_name in statement_specs:
        try:
            df = ak.stock_financial_report_sina(stock=sina_code, symbol=sina_name)
            annual = _filter_annual(df, "报告日", years)
            if annual.empty:
                result["errors"].append(f"{sina_name}: 未取到年报数据")
                continue
            result[key] = [_row_to_dict(r) for _, r in annual.iterrows()]
        except Exception as exc:  # noqa: BLE001 - 外部 API 异常需广捕
            result["errors"].append(f"{sina_name}: {exc!s}")

    if not any(result[k] for k in ("income_statement", "balance_sheet", "cash_flow")):
        result["error"] = "三张财务报表全部获取失败"
    return result


def get_stock_info(stock_code: str) -> dict[str, Any]:
    """获取公司基本信息（名称、行业、总股本、当前股价等）。"""
    code, _ = _normalize_code(stock_code)
    info: dict[str, Any] = {"stock_code": code, "errors": []}

    # 主路径：东方财富个股资料（一次 HTTP 拿全所有字段）
    try:
        df = _retry(lambda: ak.stock_individual_info_em(symbol=code))
        kv = {str(r["item"]): _to_native(r["value"]) for _, r in df.iterrows()}
        info.update(
            {
                "company_name": kv.get("股票简称"),
                "industry": kv.get("行业"),
                "total_shares": kv.get("总股本"),
                "float_shares": kv.get("流通股"),
                "total_market_cap": kv.get("总市值"),
                "float_market_cap": kv.get("流通市值"),
                "current_price": kv.get("最新"),
                "listing_date": kv.get("上市时间"),
            }
        )
    except Exception as exc:  # noqa: BLE001
        info["errors"].append(f"东方财富个股信息失败: {exc!s}")

    # 兜底：当主接口失败时，用雪球 basic_info 补全 name/industry/shares
    if not info.get("company_name"):
        try:
            df = _retry(lambda: ak.stock_individual_basic_info_xq(symbol=code))
            if df is not None and not df.empty and {"item", "value"}.issubset(df.columns):
                kv = {str(r["item"]): _to_native(r["value"]) for _, r in df.iterrows()}
                info.setdefault("company_name", kv.get("org_short_name_cn") or kv.get("name"))
                info.setdefault("industry", kv.get("classi_name") or kv.get("affiliate_industry"))
                info.setdefault("total_shares", kv.get("total_shares"))
                info.setdefault("float_shares", kv.get("float_shares"))
        except Exception as exc:  # noqa: BLE001
            info["errors"].append(f"雪球基础信息失败: {exc!s}")

    # 兜底：用 sina 实时行情补 current_price
    if not info.get("current_price"):
        try:
            _, sina_code = _normalize_code(stock_code)
            df = _retry(lambda: ak.stock_zh_a_daily(symbol=sina_code, adjust=""))
            if df is not None and not df.empty and "close" in df.columns:
                info["current_price"] = _to_native(df.iloc[-1]["close"])
        except Exception as exc:  # noqa: BLE001
            info["errors"].append(f"sina 行情失败: {exc!s}")

    if not info.get("company_name") and not info.get("current_price"):
        info["error"] = "公司信息全部数据源均失败"
    return info


def get_industry_pe(industry: str) -> dict[str, Any]:
    """获取行业平均估值（PE/PB）。

    依赖 ``stock_industry_pe_ratio_cninfo`` 接口（巨潮资讯）。该接口按日期返回
    多行业截面数据，本函数对名称做模糊匹配（包含子串即视为命中）。

    Args:
        industry: 行业名称关键字，如 ``"白酒"``、``"白酒Ⅱ"``、``"软件"``。

    Returns:
        ``{"industry": <匹配到的行业名>, "pe_weighted": .., "pe_median": ..,
            "pe_avg": .., "date": ..}``；未命中时返回 ``{"error": ...}``。
    """
    if not industry:
        return {"error": "未提供行业名称"}

    keyword = industry.replace("Ⅰ", "").replace("Ⅱ", "").replace("Ⅲ", "").strip()
    last_err = None
    # 兜底：从今天往回回溯最近 4 个季度末，避免因日期太新尚未发布数据
    for date_str in _recent_quarter_ends(4):
        try:
            df = _retry(
                lambda d=date_str: ak.stock_industry_pe_ratio_cninfo(
                    symbol="证监会行业分类", date=d
                ),
                attempts=2,
            )
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            continue
        if df is None or df.empty:
            continue
        name_col = "行业名称" if "行业名称" in df.columns else None
        if name_col is None:
            for c in df.columns:
                if "行业" in c and "名称" in c:
                    name_col = c
                    break
        if name_col is None:
            continue
        hit = df[df[name_col].astype(str).str.contains(keyword, na=False)]
        if hit.empty:
            continue
        row = hit.iloc[0]
        return {
            "industry": _to_native(row[name_col]),
            "pe_weighted": _to_native(row.get("静态市盈率-加权平均")),
            "pe_median": _to_native(row.get("静态市盈率-中位数")),
            "pe_avg": _to_native(row.get("静态市盈率-算术平均")),
            "date": date_str,
        }
    return {
        "error": f"未匹配到行业「{industry}」的估值数据"
        + (f"（最后一次接口错误: {last_err}）" if last_err else "")
    }


__all__ = [
    "get_financial_statements",
    "get_stock_info",
    "get_industry_pe",
]
