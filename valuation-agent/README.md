# Valuation Agent · 多 Agent 自动估值研报系统

> 输入一个 A 股代码，4 个专职 Agent 协作产出一份结构化的 DCF 估值研究报告。

基于 **LangGraph** 编排的金融多 Agent 系统：数据采集 → 财务分析 → 估值计算 → 报告撰写，全流程自动完成，并配有反思循环保证估值结果的合理性。

---

## 项目架构

```mermaid
graph TD
    A[用户输入股票代码] --> B[Agent 1: 数据采集<br/>akshare 三表 / 公司信息 / 行业 PE]
    B --> C[Agent 2: 财务分析<br/>盈利/成长/偿债/现金流 + 增长假设 + WACC]
    C --> D[Agent 3: 估值计算<br/>5 年 DCF + 5×5 敏感性矩阵]
    D --> E{审核节点<br/>偏离/EV/Critical 检查}
    E -->|通过 pass| F[Agent 4: 报告撰写<br/>整合数据生成 Markdown]
    E -->|不通过 retry<br/>≤2 次| C
    E -->|超出重试上限<br/>degraded| F
    F --> G[输出 Markdown 估值研报]
```

---

## 技术选型与理由

| 选择 | 候选 | 决策原因 |
|---|---|---|
| **LangGraph** | CrewAI / AutoGen | 显式 StateGraph + 条件边，反思循环表达直观；状态用 TypedDict 强约束，避免 Agent 间靠自由文本传递结构化数据 |
| **DeepSeek V4 Pro** | GPT-4 / Claude | 中文金融语料表现优秀；兼容 OpenAI 协议，LangChain 直接接 `ChatOpenAI` 即可；成本远低于头部闭源模型 |
| **akshare** | tushare / Wind | 完全免费、无需 API Key、覆盖 A 股全市场；缺点是接口偶发抖动，已用「重试 + 多源 fallback」缓解 |
| **Streamlit** | Gradio / FastAPI | 流式渲染 LangGraph 节点进度最自然；前端代码量极小，演示门槛低 |

### 一条核心原则：LLM 与确定性计算的严格分工

| 任务类型 | 由谁负责 | 原因 |
|---|---|---|
| 财务指标计算（毛利率 / ROE / DCF / 敏感性矩阵） | **Python 工具** | 数值计算容不得幻觉；纯函数易测、可复现 |
| 趋势判断、风险识别、增长假设推断 | **LLM** | 需要模式识别和定性判断 |
| 文本生成（研报撰写） | **LLM** | 这是 LLM 的本职工作 |
| 数据获取 | **Python 工具** | LLM 不直接接外部 API，避免乱编 URL |

工具内部用闭包捕获结果（`captured` dict），`run_xxx_agent` 函数从 `captured` 读取 ground truth，**不依赖 LLM 在文本里如实回传 JSON** —— 这是抗幻觉的关键设计。

---

## 核心设计决策

1. **TypedDict 状态而非自由文本**
   `schemas/state.py` 定义的 [`AgentState`](schemas/state.py) 把每个 Agent 的输入/输出字段显式声明，类型可静态检查，下游消费时不会因字段缺失或命名漂移而崩。

2. **反思循环（review_valuation）**
   估值完成后由一个**纯函数节点**做合理性审查（不调 LLM），按规则给出 `pass / retry / degraded` 三档决策；`retry` 时把具体问题写入 `review_feedback`，分析师在下一轮 prompt 中能感知并调整假设。最多重试 2 次，超出后强制降级，保证流程不会死循环。

3. **多源数据兜底**
   `get_stock_info` 主路径走东方财富，失败时自动 fallback 到雪球 + sina 行情。akshare 接口的瞬时抖动通过指数退避重试处理。

4. **流式前端**
   `main.stream_valuation_pipeline()` 用 `workflow.stream()` 逐节点 yield，Streamlit 侧实时刷新进度条 + 耗时表 + 错误日志，避免「点完等 60 秒无反馈」的黑盒体验。

---

## Quick Start

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置 LLM API key
cp .env.example .env
# 编辑 .env 填入 DEEPSEEK_API_KEY

# 3. 运行
python main.py 600519           # CLI：生成贵州茅台估值报告
streamlit run app.py            # Web UI（默认 http://localhost:8501）
```

报告输出至 `output/{股票代码}_{YYYYMMDD}.md`。

---

## 项目结构

```
valuation-agent/
├── main.py                     # LangGraph workflow + CLI 入口
├── app.py                      # Streamlit 前端
├── conftest.py                 # pytest 配置（network marker）
├── requirements.txt
├── .env.example
│
├── agents/                     # 4 个 Agent，每个文件一个 run_xxx(state) -> dict
│   ├── data_collector.py
│   ├── financial_analyst.py
│   ├── valuation_modeler.py
│   └── report_writer.py
│
├── tools/                      # 纯 Python 工具（不依赖 LLM）
│   ├── stock_data.py           # akshare 封装：三表 / 个股信息 / 行业 PE
│   ├── financial_calc.py       # 盈利 / 成长 / 偿债 / 现金流质量 4 类指标
│   └── dcf_model.py            # 两阶段 DCF + 敏感性矩阵
│
├── schemas/
│   └── state.py                # AgentState TypedDict
│
├── prompts/                    # 4 个 Agent 的 System Prompt
├── utils/
│   └── llm.py                  # DeepSeek V4 Pro 工厂
│
├── output/                     # 生成的报告
└── tests/                      # 21 个单测，全部不依赖 LLM
    ├── test_dcf.py             # DCF 教科书算例验证 + 单调性
    ├── test_tools.py           # 财务计算 + akshare 集成测试（network 标记）
    └── test_pipeline.py        # 审核节点 5 种决策分支 + 拓扑校验
```

---

## 示例输出片段

```markdown
# 贵州茅台（600519）估值研究报告

## 一、公司概况
- **所属行业**：白酒Ⅱ
- **总股本**：1,252,270,215 股
- **当前股价**：1353.01 元
- **总市值**：16,944.79 亿元

## 二、财务分析

### 2.1 盈利能力
| 年份 | 毛利率 | 净利率 | ROE | ROA |
|---|---|---|---|---|
| 2025 | 91.78% | 49.58% | 33.59% | 28.07% |
| 2024 | 91.91% | 51.30% | 36.91% | 29.88% |
| ... |

### 3.2 DCF 估值结果
- 企业价值：12,627.61 亿元
- 股权价值：13,144.52 亿元
- 每股内在价值：1,049.66 元

### 3.3 敏感性分析
|             | g=1.5% | g=2.0% | g=2.5% | g=3.0% | g=3.5% |
|---|---|---|---|---|---|
| WACC=6.5%   | 1182   | 1234   | 1299   | 1383   | 1497   |
| WACC=7.5%   | 1042   | 1078   | 1120   | 1170   | 1232   |
| ...

## 五、投资建议与目标价
- 目标价区间：880 - 1300 元（中枢 1050 元）
- 当前股价：1353 元
- 隐含下行空间：-22.4%
- 投资评级：中性
```

---

## 测试与验证

```bash
pytest -m 'not network'        # 21 个本地单测，<1 秒跑完
pytest                         # 加上联网测试（akshare 真实拉数据）
```

测试覆盖：
- DCF 教科书算例（EV ≈ 1170.75，与手算一致）
- 敏感性矩阵单调性（WACC↑→价值↓，g↑→价值↑）
- 财务计算的边界场景（除零、缺失字段、空输入）
- 审核节点 5 种决策分支（pass / 偏离 retry / 负值 retry / Critical retry / 超限 degraded）
- LangGraph 拓扑（含反思回边）

**已测试股票**：

| 代码 | 名称 | 板块 | 备注 |
|---|---|---|---|
| 600519 | 贵州茅台 | 大盘蓝筹（沪市主板） | 高 ROE 低负债，DCF 收敛快 |
| 603189 | 网达软件 | 中小盘（沪市主板） | 软件服务行业，FCF 波动较大 |
| 300750 | 宁德时代 | 创业板 | 高 CapEx，需要适当上调 capex_ratio |

---

## 局限性与改进方向

| 当前局限 | 改进方向 |
|---|---|
| 仅支持 DCF 单一估值方法 | 接入可比公司法（PE / PB / EV/EBITDA），多模型加权 |
| 数据源依赖 akshare 免费接口，时效性和质量有限 | 可接入 tushare Pro / Wind 等付费数据源 |
| FCF 推算用「OCF - CapEx」简化口径，缺 D&A 和营运资本变动 | 接入更细粒度的财报字段（同花顺/巨潮全口径） |
| 行业对比维度单一（只有 PE） | 接入 RAG 知识库，引入研报、年报、产业链分析 |
| 4 个 Agent 是固定流水线 | 演进为动态路由（Router + Specialist Agents），按公司类型分流到不同分析模板 |
| 反思只发生在估值环节 | 引入财务分析→估值的双向反思（如果数据质量太差直接驳回到数据采集） |
| 没有持久化对话状态 | 接入 LangGraph checkpointer（PostgreSQL/Redis），支持断点续跑 |

---

## 免责声明

本系统由 AI Agent 自动生成估值报告，**仅供学习和研究用途，不构成任何投资建议**。A 股市场有风险，投资需谨慎。
