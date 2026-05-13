"""端到端流水线 + 审核节点的单元测试（不依赖 LLM）。"""

from __future__ import annotations

import os

import pytest

# 给 utils.llm 提供假 API key，避免 import 期 / build 期误抛
os.environ.setdefault("DEEPSEEK_API_KEY", "test-dummy")

from main import _route_after_review, build_graph, review_valuation


# ---------------------------------------------------------------------------
# review_valuation 节点
# ---------------------------------------------------------------------------
def test_review_pass_when_valuation_reasonable():
    """每股价值与现价偏离 < 200% + 没有 critical 警告 → pass。"""
    state = {
        "dcf_result": {"value_per_share": 100.0, "enterprise_value": 1e9, "equity_value": 8e8},
        "current_price": 80.0,
        "error_log": [],
        "retry_count": 0,
    }
    out = review_valuation(state)
    assert out["review_decision"] == "pass"
    assert _route_after_review({**state, **out}) == "write_report"


def test_review_retry_when_deviation_too_large():
    """每股价值偏离 > 200% 且尚未达重试上限 → retry。"""
    state = {
        "dcf_result": {"value_per_share": 1000.0, "enterprise_value": 1e9, "equity_value": 8e8},
        "current_price": 100.0,
        "error_log": [],
        "retry_count": 0,
    }
    out = review_valuation(state)
    assert out["review_decision"] == "retry"
    assert out["retry_count"] == 1
    assert "review_feedback" in out and out["review_feedback"]
    assert _route_after_review({**state, **out}) == "analyze_financials"


def test_review_retry_when_negative_enterprise_value():
    state = {
        "dcf_result": {"value_per_share": 50.0, "enterprise_value": -1.0, "equity_value": -1.0},
        "current_price": 50.0,
        "error_log": [],
        "retry_count": 0,
    }
    out = review_valuation(state)
    assert out["review_decision"] == "retry"


def test_review_degraded_when_max_retries_reached():
    """已达 MAX_RETRIES 即使有问题也强制走 write_report。"""
    state = {
        "dcf_result": {"value_per_share": 9999.0, "enterprise_value": 1e9, "equity_value": 8e8},
        "current_price": 100.0,
        "error_log": [],
        "retry_count": 2,  # MAX_RETRIES
    }
    out = review_valuation(state)
    assert out["review_decision"] == "degraded"
    # 路由仍然走 write_report
    assert _route_after_review({**state, **out}) == "write_report"
    # error_log 中应记录降级原因
    assert any("Degraded" in m for m in out["error_log"])


def test_review_critical_warning_triggers_retry():
    """error_log 中有 [Valuation/Critical] → 视为审核不通过。"""
    state = {
        "dcf_result": {"value_per_share": 100.0, "enterprise_value": 1e9, "equity_value": 8e8},
        "current_price": 100.0,
        "error_log": ["[Valuation/Critical] 每股价值为负"],
        "retry_count": 0,
    }
    out = review_valuation(state)
    assert out["review_decision"] == "retry"


# ---------------------------------------------------------------------------
# Graph 编译
# ---------------------------------------------------------------------------
def test_graph_compiles_and_has_expected_nodes():
    g = build_graph()
    nodes = set(g.get_graph().nodes.keys())
    expected = {
        "collect_data",
        "analyze_financials",
        "run_valuation",
        "review_valuation",
        "write_report",
    }
    assert expected.issubset(nodes)


def test_graph_has_reflection_loop():
    """验证 review_valuation 同时存在到 analyze_financials 和 write_report 的边。"""
    g = build_graph()
    edges = g.get_graph().edges
    pairs = {(e.source, e.target) for e in edges}
    assert ("review_valuation", "analyze_financials") in pairs, "缺少反思回边"
    assert ("review_valuation", "write_report") in pairs, "缺少正常出边"
