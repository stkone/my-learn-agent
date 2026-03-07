# AI Agent 学习工程

本工程是一个系统性的 AI Agent 学习项目，涵盖从基础概念到高级框架、从理论到实践的完整知识体系。项目采用渐进式学习路径，结合 LangChain 0.3 与 1.0 双版本实现对比，帮助学习者深入理解 Agent 技术的核心原理与工程实践。

---

## 目录结构

```
my-agent-learn/
├── 01_agent/                    # Agent 基础入门
├── 02_function_calling/         # 函数调用与工具使用
├── 03_agent_demo/               # Agent 实战案例
├── 04_agent_cognitive_framework/ # Agent 认知框架
├── 05_agent_project/            # 完整项目实战
├── 06_multi_agent/              # 多智能体系统
└── common_agent/                # 公共组件
```

---

## 章节说明

### 01_agent - Agent 基础入门

**核心内容**：
- 第一个 Agent 的构建流程（提示模板 → LLM → 工具 → Agent → 执行器）
- 带记忆功能的 Agent 实现（ConversationBufferMemory、多轮对话上下文保持）
- LangChain 0.3 与 1.0 的核心架构差异对比

**关键技术点**：
- `create_tool_calling_agent` 工具调用型 Agent 创建
- `agent_scratchpad` 推理链占位符机制
- `AgentExecutor` 执行引擎配置
- 记忆组件参数与最佳实践

---

### 02_function_calling - 函数调用与工具使用

**核心内容**：
- 原生 Function Calling 双阶段执行机制（模型决策 → 本地执行 → 结果反馈）
- 函数名解耦架构设计（业务术语与技术实现分离）
- 纵深安全防护体系（白名单机制、参数双重校验）
- LangChain 0.3 `@tool` 装饰器与原生实现对比

**关键技术点**：
- OpenAI Function Calling 标准流程
- 函数仓库（Function Repository）安全设计
- 映射层设计模式与工程价值
- 原生实现 vs LangChain 0.3 的选型决策

---

### 03_agent_demo - Agent 实战案例

#### 01_dynamic_sql - 动态 SQL 查询 Agent

**核心内容**：
- 原生双阶段 Function Calling 实现自然语言转 SQL
- 数据库 Schema 注入与 DDL 硬编码策略
- 工具调用解析与结果反馈完整流程
- 与 LangChain 1.0 `create_tool_calling_agent` 架构级对比

**关键技术点**：
- Schema 注入与字段语义注释
- Tool Call 解析与 `tool_call_id` 匹配
- SQL 执行安全与权限控制
- 命令式编程 vs 声明式编程范式对比

#### 02_ticket_12306 - 12306 火车票查询 Agent

**核心内容**：
- 多工具 Function Calling 实现方案
- 工具解耦原则与动态函数路由
- 参数自适应机制（`inspect.signature` 动态匹配）
- 工具链式调用与多轮协作

**关键技术点**：
- `function_map` 动态函数路由表
- 双工具互补设计（`check_date` + `check_tick`）
- 参数缺失默认值与类型自动转换
- 显式 `while` 循环流程控制

---

### 04_agent_cognitive_framework - Agent 认知框架

**核心内容**：
四大 Agent 认知框架的深度解析与 LangChain 双版本实现：

1. **ReAct (Reasoning + Acting)**
   - 推理与行动相结合的交互循环
   - Thought → Action → Observation 标准格式
   - 与 Chain-of-Thought (CoT) 的深度对比

2. **Plan-and-Execute**
   - 先规划后执行的两阶段架构
   - Planner（做什么）与 Executor（怎么做）职责分离
   - 关注点分离与软件工程原则应用

3. **Self-Ask**
   - 自问自答的迭代推理机制
   - Follow up → Intermediate answer 认知循环
   - Few-shot 示例设计与格式约束

4. **Thinking-and-Self-Reflection**
   - 显式思考与批判性反思阶段
   - 五阶段认知循环（思考→反思→行动→评估→迭代）
   - 元认知能力模拟与错误预防机制

**关键技术点**：
- LangChain 0.3 专用 Agent 类（`create_react_agent`、`create_self_ask_with_search_agent`）
- LangChain 1.0 通用 Agent 接口（`create_agent`）
- 提示词工程与格式约束设计
- 框架选型决策树与生产环境建议

---

### 05_agent_project - 完整项目实战

**核心内容**：
基于 **LangChain + FastAPI + RAG** 的命理机器人系统，展示生产级垂直领域 AI Agent 的完整工程实践：

- **角色化 Agent 设计**：陈玉楼大师人设、情绪状态机、动态提示词注入
- **多工具编排**：5 个专业工具（搜索、RAG、八字、解梦、摇卦）动态调度
- **RAG 知识增强**：Qdrant 向量库 + MMR 检索策略
- **会话状态管理**：Redis 持久化 + ConversationBufferMemory

**项目结构**：
- `01_numerology_langchain0.3/` - LangChain 0.3 版本实现
- `02_numerology_langchain1.0/` - LangChain 1.0 版本实现

**关键技术点**：
- `create_tool_calling_agent` + `AgentExecutor` 架构
- 情绪识别链（`emotion_chain`）与 MOODS 状态机
- LLM 参数抽取 + 外部 API 调用模式
- Docker 多方案部署（独立容器/一体化容器）

---

### 06_multi_agent - 多智能体系统

**核心内容**：
多智能体系统（MAS）框架选型与 LangGraph 深度解析：

- **MAS 核心特性**：涌现智能、鲁棒容错、动态适应、知识异构
- **四大框架对比**：AutoGen、CrewAI、LangGraph、Swarm
- **LangGraph 架构突破**：状态图模型、显式状态管理、条件路由、循环支持

**关键技术点**：
- `StateGraph` 有向图编排
- 全局状态字典与节点状态流转
- 条件边（Conditional Edges）动态路由
- 框架选型决策树与混合架构趋势

---

### common_agent - 公共组件

**核心内容**：
- 共享的模型定义与工具函数
- 跨模块复用的 LLM 客户端配置
- 公共工具类与辅助函数

---

## 学习路径建议

### 初级路径（1-2 周）
1. `01_agent` → 理解 Agent 基础概念与记忆机制
2. `02_function_calling` → 掌握 Function Calling 原理与工具定义
3. `03_agent_demo/01_dynamic_sql` → 实践原生 Function Calling 流程

### 中级路径（2-3 周）
4. `03_agent_demo/02_ticket_12306` → 多工具协作与链式调用
5. `04_agent_cognitive_framework` → 深入四大认知框架原理与实现
6. `05_agent_project` → 完整项目实战与生产级部署

### 高级路径（3-4 周）
7. `06_multi_agent` → 多智能体系统设计与框架选型
8. 对比分析 LangChain 0.3 与 1.0 的架构演进
9. 基于 LangGraph 构建自定义多 Agent 工作流

---

## 技术栈

- **核心框架**：LangChain 0.3 / LangChain 1.0
- **LLM 提供商**：OpenAI、阿里云百炼
- **Web 框架**：FastAPI
- **向量数据库**：Qdrant
- **缓存/会话**：Redis
- **部署**：Docker、Docker Compose

---

## 版本说明

本工程同时提供 **LangChain 0.3** 与 **LangChain 1.0** 的双版本实现，便于学习者：
- 理解框架架构演进趋势
- 对比不同版本的 API 差异
- 为存量项目迁移提供参考

---

## 贡献与反馈

欢迎通过 Issue 或 PR 提交改进建议，共同完善这个 AI Agent 学习工程。
