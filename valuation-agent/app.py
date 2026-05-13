"""Streamlit 前端：多 Agent 估值研报生成器。

启动：
    streamlit run app.py

设计：
- 用 ``stream_valuation_pipeline`` 流式驱动 LangGraph，每完成一个节点就刷新进度条
  和耗时表，让用户感知到 4 个 Agent 的协作过程；
- 报告完成后渲染 Markdown，并提供下载按钮；
- 侧边栏展示项目简介、技术架构和过程错误日志。
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

# 延迟导入，避免缺少 API key 时整个 app 起不来
from main import save_report, stream_valuation_pipeline  # noqa: E402

# ---------------------------------------------------------------------------
# 节点元数据
# ---------------------------------------------------------------------------
NODE_LABELS = {
    "collect_data": ("📊 Agent 1：数据采集", "拉取三表 / 公司信息 / 行业 PE"),
    "analyze_financials": ("🧮 Agent 2：财务分析", "计算指标、识别风险、生成增长假设"),
    "run_valuation": ("💰 Agent 3：估值计算", "DCF + 敏感性分析"),
    "review_valuation": ("🔍 审核节点", "合理性检查与反思路由"),
    "write_report": ("✍️ Agent 4：报告撰写", "整合数据生成 Markdown 研报"),
}
NODE_ORDER = ["collect_data", "analyze_financials", "run_valuation", "review_valuation", "write_report"]


# ---------------------------------------------------------------------------
# 页面布局
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="多 Agent 自动估值报告系统",
    page_icon="📈",
    layout="wide",
)

# ---- 侧边栏 ----
with st.sidebar:
    st.title("📈 估值 Agent")
    st.markdown(
        "基于 **LangGraph** 的多 Agent 协作系统，输入 A 股代码即可自动生成 DCF 估值研报。"
    )

    st.subheader("🏗️ 技术架构")
    st.markdown(
        """
```
用户输入股票代码
      ↓
Agent 1 数据采集（akshare）
      ↓
Agent 2 财务分析
      ↓
Agent 3 DCF 估值
      ↓
   审核节点 ──┐
      ↓      │ retry (最多 2 次)
   通过      ↑
      ↓      │
Agent 4 报告撰写
      ↓
Markdown 研报
```
"""
    )
    st.subheader("⚙️ 技术栈")
    st.markdown(
        """
- LangGraph + LangChain
- DeepSeek V4 Pro
- akshare（A 股数据）
- Streamlit
"""
    )

    if not os.getenv("DEEPSEEK_API_KEY"):
        st.error("未检测到 DEEPSEEK_API_KEY，请在 `.env` 中配置后重启。")

    error_log_placeholder = st.empty()


# ---- 主区域 ----
st.title("多 Agent 自动估值报告系统")
st.caption("输入 A 股股票代码，系统会自动调用 4 个 Agent 协作生成完整的 DCF 估值研报。")

col_input, col_button = st.columns([3, 1])
with col_input:
    stock_code = st.text_input(
        "股票代码", value="603189", placeholder="例如 600519 / 603189 / 300750"
    ).strip()
with col_button:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    run_btn = st.button("🚀 生成估值报告", type="primary", use_container_width=True)


def _format_seconds(s: float) -> str:
    return f"{s:.1f}s"


# ---------------------------------------------------------------------------
# 执行
# ---------------------------------------------------------------------------
if run_btn:
    if not stock_code:
        st.warning("请先输入股票代码")
        st.stop()
    if not os.getenv("DEEPSEEK_API_KEY"):
        st.error("DEEPSEEK_API_KEY 未配置，无法调用 LLM。")
        st.stop()

    progress_bar = st.progress(0, text="初始化中...")
    status_area = st.container()
    with status_area:
        st.subheader("📋 执行进度")
        timing_table = st.empty()

    # 收集每个节点的耗时
    node_timings: dict[str, float] = {}
    last_tick = time.time()
    final_state: dict = {}

    try:
        for node_name, partial_state in stream_valuation_pipeline(stock_code):
            now = time.time()
            elapsed = now - last_tick
            last_tick = now

            # 累加同名节点（重试场景下 analyze_financials/run_valuation/review 会重复出现）
            node_timings[node_name] = node_timings.get(node_name, 0.0) + elapsed

            label = NODE_LABELS.get(node_name, (node_name, ""))[0]
            done_idx = NODE_ORDER.index(node_name) if node_name in NODE_ORDER else 0
            progress_bar.progress(
                min((done_idx + 1) / len(NODE_ORDER), 1.0),
                text=f"刚完成：{label}（{_format_seconds(elapsed)}）",
            )

            # 更新耗时表
            rows = []
            for n in NODE_ORDER:
                lbl, desc = NODE_LABELS[n]
                if n in node_timings:
                    rows.append({"节点": lbl, "状态": "✅ 完成", "累计耗时": _format_seconds(node_timings[n]), "说明": desc})
                else:
                    rows.append({"节点": lbl, "状态": "⏳ 等待", "累计耗时": "-", "说明": desc})
            timing_table.table(rows)

            # 把每一轮的 partial_state 合并为最终 state
            if isinstance(partial_state, dict):
                final_state.update(partial_state)

            # 实时刷新错误日志
            if final_state.get("error_log"):
                with error_log_placeholder.container():
                    st.subheader("⚠️ 过程日志")
                    for msg in final_state["error_log"][-10:]:
                        st.text(msg)

        progress_bar.progress(1.0, text="全部完成！")
    except Exception as exc:  # noqa: BLE001
        progress_bar.empty()
        st.error(f"流水线执行失败：{exc!s}")
        st.stop()

    # ---- 报告展示 ----
    markdown = final_state.get("report_markdown") or ""
    if not markdown:
        st.error("未能生成报告，请查看侧边栏的错误日志。")
        st.stop()

    st.divider()
    st.subheader("📄 估值研究报告")
    st.markdown(markdown)

    # 下载按钮 + 落盘
    out_path = save_report(stock_code, markdown)

    st.download_button(
        label="⬇️ 下载报告 (.md)",
        data=markdown.encode("utf-8"),
        file_name=out_path.name,
        mime="text/markdown",
    )
    st.success(f"报告已保存至 `output/{out_path.name}`")
else:
    st.info("👆 输入股票代码后点击「生成估值报告」开始。")
    st.markdown(
        """
**测试推荐**

- `600519` 贵州茅台（大盘蓝筹）
- `603189` 网达软件（中小盘）
- `300750` 宁德时代（创业板）
"""
    )
