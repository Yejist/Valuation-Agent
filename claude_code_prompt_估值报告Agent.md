# Claude Code 项目提示词：金融多 Agent 自动估值报告系统

> 使用方式：将本文件放在项目根目录，在 Claude Code 中用 `cat claude_code_prompt_估值报告Agent.md` 让 Claude 阅读后开始执行。
> 建议逐阶段执行，每完成一个阶段先测试验证，再进入下一阶段。

---

## 项目概述

构建一个基于 LangGraph 的多 Agent 自动估值报告生成系统。用户输入 A 股股票代码或公司名称，系统通过 4 个专职 Agent 协作，自动完成数据采集 → 财务分析 → DCF 估值 → 研报撰写的全流程，最终输出一份结构化的 Markdown 估值研报。

## 技术栈

- Python 3.11+
- LangGraph（多 Agent 编排）
- LangChain（Agent 框架 + Tool 封装）
- DeepSeek V4 Pro API（LLM 推理引擎，模型名 deepseek-v4-pro，兼容 OpenAI API 格式）
- akshare（A 股财务数据获取，免费无需 API Key）
- pandas / numpy（财务计算）
- Streamlit（前端 Demo UI）
- python-dotenv（环境变量管理）

## 目录结构

请严格按照以下结构创建项目：

```
valuation-agent/
├── main.py                     # 入口：LangGraph workflow 定义与执行
├── app.py                      # Streamlit 前端界面
├── .env.example                # 环境变量模板
├── requirements.txt            # 依赖清单
├── README.md                   # 项目说明文档
│
├── agents/                     # 4 个专职 Agent
│   ├── __init__.py
│   ├── data_collector.py       # Agent 1: 数据采集
│   ├── financial_analyst.py    # Agent 2: 财务分析
│   ├── valuation_modeler.py    # Agent 3: 估值计算
│   └── report_writer.py        # Agent 4: 报告撰写
│
├── tools/                      # Agent 可调用的工具函数
│   ├── __init__.py
│   ├── stock_data.py           # akshare 数据接口封装
│   ├── financial_calc.py       # 财务指标计算
│   └── dcf_model.py            # DCF 估值模型
│
├── schemas/                    # 数据结构定义
│   ├── __init__.py
│   └── state.py                # AgentState（全局共享状态）
│
├── utils/                      # 工具类
│   ├── __init__.py
│   └── llm.py                  # LLM 实例统一初始化（DeepSeek V4 Pro）
│
├── prompts/                    # 各 Agent 的 System Prompt
│   ├── __init__.py
│   ├── data_collector_prompt.py
│   ├── analyst_prompt.py
│   ├── valuation_prompt.py
│   └── report_prompt.py
│
├── output/                     # 生成的报告输出目录
│   └── .gitkeep
│
└── tests/                      # 测试
    ├── __init__.py
    ├── test_tools.py           # 工具函数单元测试
    ├── test_dcf.py             # DCF 模型验证
    └── test_pipeline.py        # 端到端流水线测试
```

---

## 分阶段实现指令

### 阶段 1：项目初始化与数据层

**目标**：搭建项目骨架，实现数据获取工具，确保能成功拉取 A 股财务数据。

请完成以下任务：

1. 按照上面的目录结构创建所有文件和文件夹。

2. 创建 `requirements.txt`，包含以下依赖：
   ```
   langgraph>=0.2.0
   langchain>=0.3.0
   langchain-openai>=0.3.0
   langchain-core>=0.3.0
   openai>=1.30.0
   akshare>=1.14.0
   pandas>=2.0.0
   numpy>=1.24.0
   streamlit>=1.30.0
   python-dotenv>=1.0.0
   ```

3. 创建 `.env.example`：
   ```
   DEEPSEEK_API_KEY=your_api_key_here
   ```

4. 实现 `tools/stock_data.py`，封装以下 akshare 接口：
   - `get_financial_statements(stock_code: str) -> dict`：获取利润表、资产负债表、现金流量表（最近 5 年数据）
   - `get_stock_info(stock_code: str) -> dict`：获取公司基本信息（名称、行业、总股本、当前股价）
   - `get_industry_pe(industry: str) -> dict`：获取行业平均 PE/PB 数据
   - 每个函数必须有完善的错误处理（try-except），数据获取失败时返回明确的错误信息而不是抛异常
   - 返回的 dict 中数值类型统一转为 Python 原生 float/int（不要留 numpy/pandas 特殊类型），确保下游可 JSON 序列化
   - 注意：akshare 接口可能会变动，请查阅最新文档确认函数名和参数。如果某个接口不可用，用备选方案或 mock 数据标注 TODO

5. 实现 `tools/financial_calc.py`，包含以下纯计算函数（不依赖 LLM）：
   - `calc_profitability(financials: dict) -> dict`：计算毛利率、净利率、ROE、ROA（近 5 年序列）
   - `calc_growth(financials: dict) -> dict`：计算营收增速、净利润增速、3 年 CAGR
   - `calc_solvency(financials: dict) -> dict`：计算资产负债率、流动比率、利息保障倍数
   - `calc_cashflow_quality(financials: dict) -> dict`：计算经营现金流/净利润比率
   - 所有计算结果保留 4 位小数，返回 dict 格式

6. 实现 `tools/dcf_model.py`：
   - `dcf_valuation(free_cash_flows: list[float], terminal_growth_rate: float, wacc: float, net_debt: float, shares_outstanding: int) -> dict`
   - 两阶段 DCF 模型：5 年显式预测期 + 永续期终值
   - 返回值包含：企业价值、股权价值、每股价值、各年 FCF 现值、终值现值
   - `sensitivity_analysis(base_fcfs, wacc_range, growth_range, net_debt, shares) -> dict`
   - WACC 在 ±2% 范围内取 5 个值，永续增长率在 ±1% 范围内取 5 个值，生成 5×5 敏感性矩阵

7. 在 `tests/test_tools.py` 和 `tests/test_dcf.py` 中编写单元测试：
   - 用一个已知案例（比如教科书上的 DCF 例题）验证 dcf_valuation 的计算结果
   - 测试 financial_calc 中各函数的边界情况（除零、缺失数据）
   - 测试 stock_data 的接口能否正常返回数据（可以用一只常见股票如 600519 茅台测试）

**验证标准**：
- `python -m pytest tests/test_tools.py tests/test_dcf.py -v` 全部通过
- `python -c "from tools.stock_data import get_financial_statements; print(get_financial_statements('600519'))"` 能返回数据

---

### 阶段 2：定义全局状态与各Agent分工

**目标**：定义 Agent 之间的共享状态，实现 4 个 Agent 的核心逻辑。

1. 实现 `schemas/state.py`，定义 `AgentState`（使用 TypedDict）：

```python
class AgentState(TypedDict):
    # 用户输入
    stock_code: str
    company_name: str

    # Agent 1 → Agent 2
    raw_financials: dict          # 原始三表数据
    stock_info: dict              # 公司基本信息
    industry_data: dict           # 行业估值数据

    # Agent 2 → Agent 3
    financial_metrics: dict       # 计算好的财务指标
    growth_assumptions: dict      # 增长率假设（高/中/低三种情景）
    risk_factors: list[str]       # 识别到的风险点
    wacc_estimate: float          # WACC 估算值

    # Agent 3 → Agent 4
    dcf_result: dict              # DCF 估值结果
    sensitivity_matrix: dict      # 敏感性分析
    target_price_range: dict      # 目标价区间 {low, mid, high}
    current_price: float          # 当前股价（用于对比）

    # Agent 4 输出
    report_markdown: str          # 最终报告

    # 流程控制
    error_log: list[str]          # 错误记录
    current_step: str             # 当前步骤标记
    retry_count: int              # 重试计数
```

2. 实现各 Agent 的 System Prompt（放在 `prompts/` 目录下）：

   **data_collector_prompt.py** — 数据采集 Agent 的 Prompt：
   - 角色：金融数据采集助手
   - 任务：根据输入的公司名/代码，调用工具获取三表数据、公司信息、行业数据
   - 强调：只负责数据采集，不做任何分析和计算
   - 错误处理：如果某个数据源失败，记录到 error_log 并继续获取其他数据

   **analyst_prompt.py** — 财务分析 Agent 的 Prompt：
   - 角色：资深财务分析师
   - 任务：(1) 调用 financial_calc 工具计算所有财务指标 (2) 分析指标趋势 (3) 与行业对比 (4) 给出未来 3-5 年增长假设（分高/中/低三种情景）(5) 估算 WACC
   - 强调：所有数值计算必须通过工具完成，禁止自行心算；趋势判断和假设推断由 LLM 完成
   - 增长假设的输出格式要严格为 JSON，包含 revenue_growth、gross_margin、capex_ratio、分三种情景

   **valuation_prompt.py** — 估值计算 Agent 的 Prompt：
   - 角色：估值模型专家
   - 任务：(1) 根据增长假设计算未来 5 年 FCF 序列 (2) 调用 DCF 工具计算估值 (3) 调用敏感性分析 (4) 对结果做合理性检查
   - 合理性检查规则：如果目标价偏离当前股价超过 100%，或者企业价值为负，在 error_log 中记录警告
   - FCF 计算公式：FCF = EBIT × (1 - 税率) + 折旧摊销 - 资本支出 - 营运资本变动

   **report_prompt.py** — 报告撰写 Agent 的 Prompt：
   - 角色：证券分析师报告撰写者
   - 任务：将所有 Agent 的输出整合为一份完整的 Markdown 估值研报
   - 报告结构：公司概况 → 财务分析（盈利能力/成长性/偿债能力） → 估值分析（DCF/敏感性分析表格） → 风险提示 → 投资建议与目标价
   - 要求：不编造任何数据，所有数字必须来自 state 中的数据；敏感性分析用 Markdown 表格呈现；语言风格专业客观

3. 实现 4 个 Agent（`agents/` 目录）：
   - 每个 Agent 使用 `create_react_agent`（来自 langgraph.prebuilt）
   - 使用 `ChatOpenAI(model="deepseek-v4-pro", base_url="https://api.deepseek.com", api_key=os.getenv("DEEPSEEK_API_KEY"))` 作为 LLM
   - 建议在项目中创建一个 `utils/llm.py` 统一初始化 LLM 实例，避免每个 Agent 重复配置：
     ```python
     # utils/llm.py
     import os
     from langchain_openai import ChatOpenAI

     def get_llm(temperature: float = 0) -> ChatOpenAI:
         return ChatOpenAI(
             model="deepseek-v4-pro",
             base_url="https://api.deepseek.com",
             api_key=os.getenv("DEEPSEEK_API_KEY"),
             temperature=temperature,
         )
     ```
   - 每个 Agent 注册自己需要的 Tools（用 `@tool` 装饰器封装 tools/ 中的函数）
   - Agent 函数签名统一为 `def run_xxx_agent(state: AgentState) -> dict`，返回需要更新到 state 中的字段

**关键设计原则（请严格遵守）**：
- Agent 1（数据采集）：LLM 只做意图理解（公司名→股票代码），数据获取完全由工具代码完成
- Agent 2（财务分析）：数值计算由工具完成，趋势判断和假设推断由 LLM 完成
- Agent 3（估值计算）：FCF 预测逻辑和 DCF 计算全部由工具/代码完成，LLM 只做结果审查
- Agent 4（报告撰写）：纯 LLM 任务，没有工具调用，只消费 state 中的数据生成文本

**验证标准**：
- 每个 Agent 可以独立测试：给它一个 mock 的 state 输入，检查输出格式是否符合预期
- `python -c "from agents.data_collector import run_data_collector; ..."` 能正常执行

---

### 阶段 3：LangGraph 编排与反思循环

**目标**：用 LangGraph 将 4 个 Agent 串联成完整 workflow，加入审核与反思机制。

1. 实现 `main.py`，包含：

   a) LangGraph StateGraph 定义：
   ```
   collect_data → analyze_financials → run_valuation → review_valuation
                                                          ↓ (通过) → write_report → END
                                                          ↓ (不通过) → analyze_financials（重试，最多 2 次）
   ```

   b) `review_valuation` 节点（条件路由）：
   - 检查目标价是否偏离当前股价超过 200%（可能假设有问题）
   - 检查企业价值是否为负
   - 检查 error_log 中是否有严重错误
   - 检查 retry_count 是否超过 2 次
   - 如果不通过且未超重试上限：在 state 中附加反馈信息，路由回 analyze_financials
   - 如果不通过但已达上限：在 state 中标记警告，继续到 write_report（降级处理）
   - 如果通过：继续到 write_report

   c) 入口函数 `run_valuation_pipeline(stock_code: str) -> str`：
   - 初始化 AgentState
   - 编译并执行 workflow
   - 将生成的报告保存到 `output/{stock_code}_{date}.md`
   - 返回报告内容

   d) CLI 入口：
   ```python
   if __name__ == "__main__":
       import sys
       code = sys.argv[1] if len(sys.argv) > 1 else "603189"
       report = run_valuation_pipeline(code)
       print(f"报告已生成：output/{code}_xxx.md")
   ```

2. 在每个 Agent 节点的执行函数中加入日志打印：
   - 进入节点时打印 `[Agent 名] 开始执行...`
   - 完成时打印 `[Agent 名] 完成，耗时 X 秒`
   - 出错时打印完整错误信息并写入 error_log

**验证标准**：
- `python main.py 603189` 能跑完全流程，在 output/ 目录下生成 Markdown 报告
- 终端输出能看到 4 个 Agent 的执行顺序和耗时
- 报告内容包含：公司概况、财务指标表格、DCF 估值结果、敏感性分析矩阵、风险提示、目标价

---

### 阶段 4：Streamlit 前端

**目标**：搭建一个简单但专业的 Web 界面，方便演示。

实现 `app.py`，功能包括：

1. **输入区域**：
   - 股票代码输入框（默认值 603189）
   - "生成估值报告" 按钮

2. **执行状态展示**：
   - 显示当前正在执行哪个 Agent（进度条或状态文本）
   - 显示每个 Agent 的执行耗时

3. **报告展示区域**：
   - 用 `st.markdown()` 渲染生成的 Markdown 报告
   - 提供 "下载报告" 按钮（下载 .md 文件）

4. **侧边栏**：
   - 显示项目简介
   - 显示技术架构简图（用文字描述即可）
   - 显示 error_log（如果有）

运行命令：`streamlit run app.py`

---

### 阶段 5：README 与项目打磨

**目标**：写一份高质量的 README，让 GitHub 上的项目看起来专业。

编写 `README.md`，包含以下内容：

1. **项目标题 + 一句话描述**

2. **项目架构图**（用 Mermaid 语法画流程图）：
   ```mermaid
   graph TD
     A[用户输入股票代码] --> B[Agent 1: 数据采集]
     B --> C[Agent 2: 财务分析]
     C --> D[Agent 3: 估值计算]
     D --> E{审核节点}
     E -->|通过| F[Agent 4: 报告撰写]
     E -->|不通过| C
     F --> G[输出估值研报]
   ```

3. **技术选型与理由**：
   - 为什么用 LangGraph（vs CrewAI / AutoGen）
   - 为什么用 akshare（vs tushare / Wind）
   - LLM 与确定性计算的分工原则

4. **核心设计决策**：
   - Agent 间通过 TypedDict State 传递结构化数据，而非自由文本
   - 数值计算由 Python 工具完成，LLM 不参与计算（避免幻觉）
   - 反思循环机制的设计思路

5. **Quick Start**（安装 + 配置 + 运行 3 步走）

6. **示例输出**：贴一个生成的报告截图或片段

7. **项目结构说明**

8. **局限性与改进方向**（展示你的思考深度）：
   - 当前只支持 DCF 单一估值方法，可扩展可比公司法
   - 数据源依赖 akshare 免费接口，数据质量和时效性有限
   - 可接入 RAG 知识库增强行业分析能力
   - 可演进为动态路由的多 Agent 投研系统（Router + Specialist Agents）

---

## 全局注意事项

### 代码风格
- 使用 Python type hints
- 每个函数写 docstring（Google 风格）
- 关键逻辑加注释解释 why，不只是 what
- 变量和函数命名用英文，注释和 Prompt 用中文

### 错误处理
- 所有外部 API 调用（akshare、DeepSeek）都要 try-except
- 不要让单个 Agent 的失败导致整个流程崩溃
- error_log 要记录足够的上下文信息用于调试

### LLM 调用
- 使用 DeepSeek V4 Pro API（兼容 OpenAI 格式），模型名 `deepseek-v4-pro`，base_url 为 `https://api.deepseek.com`
- LangChain 中使用 `ChatOpenAI` 类接入，不要用 `ChatAnthropic`
- 需要设置 temperature=0 保证输出稳定性（估值计算场景）
- DeepSeek V4 Pro 支持 1M context window，但日常调用注意控制 token 用量以节约成本
- 每个 Agent 的 Prompt 要明确输出格式要求（JSON schema），减少解析失败
- 注意：DeepSeek API 的 tool calling / function calling 与 OpenAI 格式一致，LangChain 的 `@tool` 装饰器可直接使用

### 可复现性
- 在 README 中记录测试过的股票代码（至少 3 只：一只大盘蓝筹如 600519、一只中小盘如 603189、一只创业板）
- 记录已知的 akshare 接口变动问题和 workaround
