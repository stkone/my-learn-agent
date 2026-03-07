# AI Agent 认知框架深度解析与 LangChain 双版本实现对比

## 目录

1. [引言：AI Agent 认知框架的演进](#一引言ai-agent-认知框架的演进)
2. [四大认知框架核心原理解析](#二四大认知框架核心原理解析)
   - 2.1 [ReAct (Reasoning + Acting)](#21-react-reasoning--acting)
   - 2.2 [Plan-and-Execute](#22-plan-and-execute)
   - 2.3 [Self-Ask](#23-self-ask)
   - 2.4 [Thinking-and-Self-Reflection](#24-thinking-and-self-reflection)
3. [各框架双版本实现详解](#三各框架双版本实现详解)
4. [实际选型指南与生产环境建议](#四实际选型指南与生产环境建议)
5. [总结与展望](#五总结与展望)

---

## 一、引言：AI Agent 认知框架的演进

### 1.1 从简单提示到认知架构

大型语言模型（LLM）的出现彻底改变了人工智能应用的开发范式。然而，早期的 LLM 应用主要依赖简单的提示词工程（Prompt Engineering），通过精心设计的输入文本引导模型生成期望的输出。这种方式虽然简单直接，但在面对复杂任务时暴露出明显的局限性：

**单轮推理的局限性**：
- 无法处理需要多步推理的复杂问题
- 缺乏与外部世界的交互能力
- 难以进行自我修正和迭代改进
- 推理过程黑盒化，可解释性差

**工具使用的困境**：
- 无法自主决定何时调用外部工具
- 难以处理工具返回的中间结果
- 缺乏将多个工具组合使用的规划能力

为了解决这些问题，研究人员和工程师们开始探索更复杂的 Agent 认知框架。这些框架试图模拟人类解决问题的认知过程，赋予 LLM 更强大的推理、规划和执行能力。

### 1.2 Agent 认知框架的核心价值

Agent 认知框架的核心价值在于将 LLM 从单纯的文本生成器提升为能够自主思考、规划和行动的"智能体"。这种转变带来了以下关键能力的提升：

| 能力维度 | 传统 LLM 应用 | Agent 认知框架 |
|---------|--------------|---------------|
| **推理能力** | 单轮推理 | 多轮迭代推理 |
| **工具使用** | 被动调用 | 主动决策调用 |
| **规划能力** | 无 | 任务分解与规划 |
| **自我修正** | 无 | 反思与迭代改进 |
| **可解释性** | 低 | 高（可追溯推理过程）|
| **外部交互** | 有限 | 丰富的工具生态 |

### 1.3 LangChain 在 Agent 生态中的地位

LangChain 作为当前最流行的 LLM 应用开发框架，为 Agent 认知框架的实现提供了完整的基础设施支持。其核心价值体现在：

**统一的抽象层**：
- 标准化的工具（Tool）接口定义
- 统一的链（Chain）和 Agent 抽象
- 一致的提示词模板管理

**丰富的集成生态**：
- 支持主流 LLM 提供商（OpenAI、Anthropic、Google、阿里云等）
- 内置大量预置工具（搜索、数据库、API 调用等）
- 与向量数据库、嵌入模型的深度集成

**灵活的扩展机制**：
- 支持自定义工具和链
- 可插拔的回调系统
- 完善的可观测性支持（LangSmith）

### 1.4 版本演进：从 0.3 到 1.0 的范式转变

LangChain 从 0.3 版本到 1.0 版本的演进，代表了 LLM 应用开发范式的重要转变。理解这种转变对于正确选择和实施 Agent 认知框架至关重要。

**LangChain 0.3/Classic 的设计哲学**：
- **约定优于配置**：为常见模式提供专用实现
- **显式控制**：开发者完全掌控每个环节
- **模板驱动**：通过 PromptTemplate 精确定义输出格式
- **命令式编程**：代码直接描述执行流程

**LangChain 1.0 的设计哲学**：
- **显式优于隐式**：通用接口，行为由提示词控制
- **声明式图编排**：基于 LangGraph 的状态机模型
- **简化 API**：减少样板代码，聚焦业务逻辑
- **生产就绪**：内置可观测性、流式处理等企业级特性

这种范式转变不仅仅是 API 的变化，更反映了框架设计者对 LLM 能力演进趋势的判断：随着模型能力的提升，框架应该越来越"薄"，将更多的智能交给 LLM 本身，而框架只负责提供基础的编排能力。

---

## 二、四大认知框架核心原理解析

### 2.1 ReAct (Reasoning + Acting)

#### 2.1.1 框架起源与核心思想

ReAct（Reasoning + Acting）框架由普林斯顿大学和 Google Research 的研究人员在 2022 年提出，是 Agent 认知框架领域的奠基性工作之一。该框架的核心思想是将**推理（Reasoning）**与**行动（Acting）**相结合，通过交替进行思考和行动来解决复杂问题。

**人类认知过程的模拟**：
ReAct 的设计灵感直接来源于人类解决问题的认知过程。当人类面对复杂问题时，通常会经历以下阶段：
1. **思考（Thought）**：分析问题，理解需求，规划解决路径
2. **行动（Action）**：执行具体的操作（如搜索、计算、询问等）
3. **观察（Observation）**：获取行动的结果，理解其含义
4. **循环**：基于观察结果进行新一轮思考，重复上述过程

这种认知模式被形式化为 LLM 的提示词工程范式，使 LLM 能够模拟人类的推理-行动循环。

#### 2.1.2 ReAct 认知循环详解

ReAct 框架定义了一个标准化的思考-行动循环，包含三个核心步骤：

```
┌─────────────────────────────────────────────────────────────────┐
│                      ReAct 认知循环                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   ┌──────────┐      ┌──────────┐      ┌──────────┐             │
│   │ Thought  │ ---> │  Action  │ ---> │Observation│             │
│   │  思考    │      │  行动    │      │  观察    │             │
│   └──────────┘      └──────────┘      └──────────┘             │
│         ↑                                    │                  │
│         └────────────────────────────────────┘                  │
│                        (循环直到获得答案)                        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**Thought（思考阶段）**：
- 分析当前问题状态，理解用户意图
- 评估已有信息，识别信息缺口
- 决定是否需要使用工具获取外部信息
- 规划下一步的行动策略

思考阶段是 ReAct 的核心，它使 LLM 能够显式地展示其推理过程。这种显式推理不仅提高了答案质量，还增强了系统的可解释性。

**Action（行动阶段）**：
- 基于思考结果，选择并执行具体的行动
- 在 Agent 场景中，行动通常表现为调用某个工具
- 行动的选择需要与思考阶段的结论一致

**Observation（观察阶段）**：
- 接收并理解行动的结果
- 将观察结果添加到上下文中
- 为下一轮思考提供新的信息

#### 2.1.3 ReAct 与 Chain-of-Thought (CoT) 的对比

ReAct 与 Chain-of-Thought（思维链）都是提升 LLM 推理能力的重要技术，但它们在核心能力上存在显著差异：

| 维度 | Chain-of-Thought (CoT) | ReAct |
|------|------------------------|-------|
| **核心能力** | 仅推理 | 推理 + 行动 |
| **外部交互** | 无 | 有（工具调用） |
| **信息获取** | 依赖训练数据 | 可实时获取外部信息 |
| **适用场景** | 纯逻辑推理问题 | 需要外部知识的复杂问题 |
| **可解释性** | 中等（可见推理过程） | 高（可见推理+行动全过程） |
| **中间结果** | 仅文本推理 | 可包含工具返回的结构化数据 |

**ReAct 的核心优势**：
1. **实时信息获取**：通过与外部世界的交互补充知识，突破训练数据的时间限制
2. **精确计算能力**：将数学计算等精确任务外包给专门工具，避免 LLM 的计算错误
3. **可解释性增强**：每个决策都有明确的推理过程记录，便于审计和调试
4. **错误恢复能力**：当某一步行动失败时，可以在后续思考中调整策略

#### 2.1.4 ReAct 的标准格式与提示词工程

ReAct 框架定义了一套严格的提示词格式，LLM 需要按照这个格式输出其思考过程：

```
Question: [用户输入的问题]
Thought: [LLM 的思考过程]
Action: [要使用的工具名称]
Action Input: [工具的输入参数]
Observation: [工具返回的结果]
... (Thought/Action/Action Input/Observation 可以重复 N 次)
Thought: [最终思考]
Final Answer: [最终答案]
```

这种格式的设计有几个关键考量：

**结构化输出**：通过预定义的关键字（Thought/Action/Observation），可以方便地用正则表达式解析 LLM 的输出，实现自动化的工具调用和结果处理。

**强制推理**：要求 LLM 在每次行动前都必须显式输出思考过程，这提高了决策的透明度，也使得错误的推理更容易被发现和纠正。

**可追溯性**：完整的执行轨迹（scratchpad）可以被记录和分析，便于调试、优化和审计。

**与工具生态的集成**：标准化的格式使得 ReAct 可以与各种外部工具无缝集成，形成强大的 Agent 能力。

### 2.2 Plan-and-Execute

#### 2.2.1 框架设计理念

Plan-and-Execute（规划-执行）是一种"先规划后执行"的 Agent 架构，将复杂任务的处理过程明确划分为两个核心阶段。这种设计理念来源于软件工程中的"关注点分离"原则，将"做什么"（规划）与"怎么做"（执行）解耦。

**与 ReAct 的本质区别**：

| 特性 | ReAct (Reason-Act) | Plan-and-Execute |
|------|-------------------|------------------|
| **决策方式** | 单步思考-行动循环 | 先全局规划，后执行 |
| **计划可见性** | 隐式（在思考中） | 显式（结构化计划） |
| **执行顺序** | 动态决定下一步 | 按计划顺序执行 |
| **适用场景** | 探索性任务 | 目标明确的复杂任务 |
| **可解释性** | 中等 | 高（计划可审查） |
| **灵活性** | 高（可中途改变） | 中等（计划可调整） |

**Plan-and-Execute 的核心优势**：

1. **清晰的任务分解**：将复杂问题转化为可管理的步骤，降低认知负荷
2. **可预测的执行流程**：计划提供了执行的路线图，便于预估执行时间和资源消耗
3. **更好的可解释性**：用户可以审查和修改计划，理解 Agent 的决策逻辑
4. **中间结果可追溯**：每个步骤的输出都被记录，便于问题排查
5. **错误隔离**：单个步骤失败不影响整体框架，支持重试和降级策略

#### 2.2.2 两阶段架构详解

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Plan-and-Execute 架构                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   用户输入                                                          │
│      │                                                              │
│      ▼                                                              │
│   ┌──────────────────────┐                                          │
│   │   Planning Phase     │  ◄── 规划阶段：将复杂任务分解为步骤序列    │
│   │   (任务规划)          │                                          │
│   │                      │                                          │
│   │  • 目标理解           │                                          │
│   │  • 任务分解           │                                          │
│   │  • 依赖分析           │                                          │
│   │  • 计划生成           │                                          │
│   └──────────┬───────────┘                                          │
│              │                                                      │
│              ▼ Plan (步骤列表)                                       │
│   ┌──────────────────────┐                                          │
│   │   Execution Phase    │  ◄── 执行阶段：按序执行并收集结果          │
│   │   (步骤执行)          │                                          │
│   │                      │                                          │
│   │  • 工具调用           │                                          │
│   │  • 上下文管理         │                                          │
│   │  • 结果收集           │                                          │
│   │  • 错误处理           │                                          │
│   └──────────┬───────────┘                                          │
│              │                                                      │
│              ▼                                                      │
│   最终答案                                                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

**规划阶段（Planning Phase）**：

规划阶段是整个框架的"大脑"，负责将用户的复杂请求转化为可执行的计划。这个阶段通常由专门的 Planner 组件完成：

- **目标理解**：分析用户输入，提取核心意图和约束条件
- **任务分解**：将复杂任务拆分为一系列有序的、可独立执行的子任务
- **依赖分析**：识别子任务之间的依赖关系，确定执行顺序
- **计划生成**：输出结构化的计划，通常包含步骤 ID、描述、预期输出等信息

规划阶段的质量直接决定了整个 Agent 的执行效果。一个好的规划应该满足：
- 步骤粒度适中（既不过于宏观也不过于琐碎）
- 依赖关系清晰（避免循环依赖和遗漏依赖）
- 可执行性强（每个步骤都有明确的执行方式和成功标准）

**执行阶段（Execution Phase）**：

执行阶段负责按照计划逐步完成各个步骤。这个阶段通常由 Executor 组件完成：

- **步骤执行**：按照计划顺序，逐个执行每个步骤
- **上下文管理**：维护步骤间的状态传递，确保后续步骤可以访问前面步骤的结果
- **结果收集**：记录每个步骤的执行结果，用于最终答案的生成
- **错误处理**：处理步骤执行中的异常情况，支持重试、跳过或终止策略

执行阶段需要处理的关键挑战包括：
- **上下文传递**：如何将前面步骤的结果有效传递给后续步骤
- **错误恢复**：当某个步骤失败时，如何最小化影响并继续执行
- **动态调整**：当执行过程中发现计划不合理时，如何进行调整

#### 2.2.3 设计模式与软件工程原则

Plan-and-Execute 架构体现了多个重要的软件工程原则：

**关注点分离（Separation of Concerns）**：
```
┌─────────────────────────────────────────────────────────┐
│              单一职责原则 (SRP) 应用                     │
├─────────────────────────────────────────────────────────┤
│                                                         │
│   Planner                    Executor                   │
│   ───────                    ───────                    │
│   负责: 做什么 (What)        负责: 怎么做 (How)          │
│                                                         │
│   • 任务分解                 • 工具选择                  │
│   • 步骤排序                 • 参数构造                  │
│   • 依赖识别                 • 结果解析                  │
│                                                         │
│   优势:                                                     │
│   • 独立测试和优化                                          │
│   • 可替换的实现                                           │
│   • 清晰的接口边界                                          │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

**开闭原则（Open/Closed Principle）**：
- 对扩展开放：可以添加新的 Planner 或 Executor 实现，支持不同的规划策略和执行策略
- 对修改封闭：核心流程不需要修改即可支持新功能

**设计模式应用**：

| 设计模式 | 应用场景 | 实现位置 |
|---------|---------|---------|
| **策略模式** | 不同的规划/执行策略 | Planner/Executor 类层次 |
| **模板方法** | 定义执行流程骨架 | PlanAndExecuteAgent.run() |
| **工厂模式** | 创建 Agent 实例 | create_plan_and_execute_agent() |
| **责任链** | 步骤间的结果传递 | context 累积机制 |

### 2.3 Self-Ask

#### 2.3.1 框架核心思想

Self-Ask（自问自答）是一种通过迭代提问来解决复杂问题的 Agent 认知架构。其核心思想是：当面对复杂问题时，LLM 主动提出中间问题（Follow-up Questions），通过回答这些问题来逐步逼近最终答案。

这种设计灵感来源于人类的自我解释（Self-Explanation）学习策略——当我们试图理解复杂概念时，通过向自己提问并回答，可以加深理解并发现知识盲点。

**Self-Ask 的典型执行流程**：

```
用户问题: "《大白鲨》和《皇家赌场》的导演都来自同一个国家吗？"
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ 第1轮思考                                                       │
│ "Are follow up questions needed here: Yes"                      │
│ "Follow up: Who directed Jaws?"                                 │
└─────────────────────────────────────────────────────────────────┘
│
▼ 工具调用: TavilySearch("Who directed Jaws?")
│
┌─────────────────────────────────────────────────────────────────┐
│ 中间答案: "Steven Spielberg"                                    │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ 第2轮思考                                                       │
│ "Intermediate answer: Steven Spielberg"                         │
│ "Follow up: Where is Steven Spielberg from?"                    │
└─────────────────────────────────────────────────────────────────┘
│
▼ 工具调用: TavilySearch("Where is Steven Spielberg from?")
│
┌─────────────────────────────────────────────────────────────────┐
│ 中间答案: "United States"                                       │
└─────────────────────────────────────────────────────────────────┘
│
▼ (继续追问 Casino Royale 导演信息...)
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ 最终答案                                                        │
│ "So the final answer is: No"                                    │
│ (斯皮尔伯格来自美国，马丁·坎贝尔来自新西兰)                      │
└─────────────────────────────────────────────────────────────────┘
```

#### 2.3.2 自问自答的认知机制

Self-Ask 框架模拟了人类的以下认知过程：

**问题分解（Problem Decomposition）**：
当面对复杂问题时，人类会下意识地将问题分解为更小的、更容易回答的子问题。Self-Ask 将这种分解过程显式化，通过"Follow up"机制引导 LLM 生成子问题。

**知识检索（Knowledge Retrieval）**：
对于每个子问题，LLM 首先尝试从内部知识库中检索答案。如果内部知识不足或不确定，则通过工具调用获取外部信息。

**答案整合（Answer Integration）**：
当所有子问题都得到回答后，LLM 整合这些中间答案，形成对原始问题的最终回答。

**自我验证（Self-Verification）**：
在给出最终答案前，LLM 会评估答案的完整性和准确性，必要时提出更多的验证性问题。

#### 2.3.3 提示词工程核心

Self-Ask 的效果高度依赖于精心设计的提示词模板：

```
提示词结构
═══════════

┌─────────────────────────────────────────────────────────────┐
│ 系统指令                                                     │
│ "Answer the following question..."                          │
│ "When needed, you can ask follow-up questions..."           │
├─────────────────────────────────────────────────────────────┤
│ Few-shot 示例 (3个完整案例)                                   │
│                                                             │
│ Example 1: 比较类问题                                        │
│   Question → Follow up → Intermediate answer → ...          │
│                                                             │
│ Example 2: 链式推理问题                                      │
│   Question → Follow up → Intermediate answer → ...          │
│                                                             │
│ Example 3: 关系追溯问题                                      │
│   Question → Follow up → Intermediate answer → ...          │
├─────────────────────────────────────────────────────────────┤
│ 格式约束                                                     │
│ "Are follow up questions needed here: Yes/No"               │
│ "Follow up: [问题]"                                          │
│ "Intermediate answer: [答案]"                                │
│ "So the final answer is: [最终答案]"                         │
└─────────────────────────────────────────────────────────────┘
```

**Few-shot 示例的重要性**：
通过提供多个完整的问答示例，向 LLM 展示 Self-Ask 的标准流程。示例应该覆盖不同类型的问题（比较类、链式推理、关系追溯等），帮助 LLM 理解何时需要追问、如何构造追问、如何整合答案。

**格式约束的必要性**：
严格的格式要求确保输出可被正确解析：
- `"Are follow up questions needed here: Yes/No"` —— 判断是否需要继续追问
- `"Follow up: [问题]"` —— 提出中间问题，触发工具搜索
- `"Intermediate answer: [答案]"` —— 记录中间答案
- `"So the final answer is: [答案]"` —— 标记流程结束

### 2.4 Thinking-and-Self-Reflection

#### 2.4.1 框架设计理念

Thinking-and-Self-Reflection（思考与自我反思）是一种增强型 Agent 认知框架，它在传统 ReAct 模式基础上增加了显式的"思考"和"反思"阶段，使 Agent 能够进行深度分析和自我改进。

**元认知能力的模拟**：
该框架的设计灵感来源于人类的元认知（Meta-cognition）能力——人类在解决问题时，不仅思考答案本身，还会思考"我是如何思考的"，并在执行后反思"我的方法是否有效"。

**核心流程**：
```
观察(Observation) → 思考(Thinking) → 反思(Reflection) → 行动(Action) → 评估(Evaluation)
         ↑                                                                            │
         └────────────────────────── 循环改进 ←───────────────────────────────────────┘
```

#### 2.4.2 五阶段认知循环详解

**Phase 1: 深度思考（Deep Thinking）**：
在行动前进行多维度分析，评估不同策略：
- 问题的本质是什么？
- 需要哪些信息？
- 有哪些潜在的解决路径？
- 我正在做哪些假设？

**Phase 2: 批判性反思（Critical Reflection）**：
批判性评估思考过程的合理性：
- 我对问题的理解是否正确和完整？
- 有哪些隐藏复杂性我应该考虑？
- 我计划的方法可能出现什么问题？
- 是否有更高效或更准确的解决方式？

**Phase 3: 行动（Action）**：
基于反思结果执行具体行动：
- 选择最合适的工具
- 构造清晰具体的工具输入
- 执行并获取结果

**Phase 4: 评估（Evaluation）**：
检验行动结果的有效性：
- 这个结果是否直接回答了我的问题？
- 信息是否可靠和充分？
- 我是否需要用其他来源验证？
- 基于这个新信息，我是否应该调整方法？

**Phase 5: 迭代改进（Iteration）**：
重复思考-反思-行动-评估循环，直到：
- 收集了足够可靠的证据
- 通过反思验证了推理过程
- 得出有充分支持的结论

#### 2.4.3 与 ReAct 的深度对比

| 维度 | ReAct | Thinking-and-Self-Reflection |
|------|-------|------------------------------|
| **思考深度** | 单维度思考 | 多维度深度思考 |
| **自我监控** | 无 | 显式反思阶段 |
| **错误预防** | 被动（通过观察） | 主动（通过反思） |
| **策略调整** | 基于观察 | 基于反思和评估 |
| **可解释性** | 中等 | 高（完整的心路历程）|
| **适用场景** | 一般复杂问题 | 高风险、高复杂度问题 |

**Thinking-and-Self-Reflection 的独特价值**：

1. **深度分析能力**：通过显式思考阶段，Agent 能够从多角度分析问题，而非仅依赖单一线性推理
2. **错误预防机制**：反思阶段帮助识别潜在问题和错误假设，在执行前进行风险预判
3. **过程透明度**：每个决策都有明确的 reasoning 和 reflection 记录，便于审计和调试
4. **可解释性增强**：用户可以理解 Agent 的决策过程和依据，提升对系统的信任度
5. **持续改进能力**：评估阶段支持迭代优化策略，使 Agent 具备自我学习和改进的潜力

---

## 三、各框架双版本实现详解

### 4.1 ReAct 框架双版本实现对比

#### 4.1.1 LangChain 0.3/Classic 实现

**核心代码结构**：

```python
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool

# 1. 定义工具
@tool
def calculator(expression: str) -> str:
    """执行数学表达式计算"""
    return str(numexpr.evaluate(expression))

# 2. 配置工具列表
tools = [calculator, TavilySearch(max_results=3)]

# 3. 定义 ReAct 提示词模板
template = '''
Answer the following questions as best you can. You can use the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: Now I know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}'''

prompt = PromptTemplate.from_template(template)

# 4. 创建 Agent
agent = create_react_agent(llm, tools, prompt)

# 5. 创建 AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    handle_parsing_errors=True,
    verbose=True
)

# 6. 执行
result = agent_executor.invoke({"input": "问题内容"})
```

**关键实现要点**：

1. **工具定义**：使用 `@tool` 装饰器将普通函数转换为 Agent 可调用的工具，工具函数需要包含清晰的 docstring 描述
2. **提示词模板**：必须包含 `{tools}`、`{tool_names}`、`{agent_scratchpad}`、`{input}` 四个变量，ReAct 格式关键字必须使用英文
3. **Agent 创建**：`create_react_agent` 是专用工厂函数，内部使用 `ReActSingleInputOutputParser` 解析 LLM 输出
4. **执行器配置**：`AgentExecutor` 负责管理 ReAct 循环，关键参数包括 `handle_parsing_errors`（解析错误时自动重试）和 `verbose`（输出详细日志）

#### 4.1.2 LangChain 1.0 实现

**核心代码结构**：

```python
from langchain.agents import create_agent
from langchain_core.tools import tool

# 1. 定义工具（与 0.3 完全一致）
@tool
def calculator(expression: str) -> str:
    """执行数学表达式计算"""
    return str(numexpr.evaluate(expression))

# 2. 配置工具列表
tools = [calculator, TavilySearch(max_results=3)]

# 3. 定义系统提示词（无需 ReAct 格式模板）
system_prompt = "尽你所能回答以下问题。如果能力不够你可以使用以下工具:"

# 4. 创建 Agent（统一接口）
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt
)

# 5. 执行（messages 格式）
result = agent.invoke({
    "messages": [
        {"role": "user", "content": "问题内容"}
    ]
})

# 6. 提取结果
final_answer = result['messages'][-1].content
```

**关键实现要点**：

1. **统一接口**：使用 `create_agent` 替代专用的 `create_react_agent`，这是 LangChain 1.0 最核心的变化
2. **简化提示词**：只需提供 `system_prompt`，无需定义完整的 ReAct 格式模板，框架内部自动处理 ReAct 逻辑
3. **消息格式**：输入输出都使用标准的 OpenAI 风格消息格式，天然支持多轮对话历史
4. **结果提取**：返回结果包含完整的消息历史，需要从 `result['messages'][-1].content` 提取最终答案

#### 4.1.3 双版本差异总结

| 对比维度 | LangChain 0.3 | LangChain 1.0 |
|---------|---------------|---------------|
| **导入路径** | `langchain_classic.agents` | `langchain.agents` |
| **Agent 创建** | `create_react_agent(llm, tools, prompt)` | `create_agent(model, tools, system_prompt)` |
| **提示词控制** | 需完整 ReAct 模板 | 只需 system_prompt |
| **执行器** | 需显式 `AgentExecutor` | 内部封装 |
| **输入格式** | `{"input": "..."}` | `{"messages": [...]}` |
| **输出格式** | `{"output": "..."}` | `{"messages": [...]}` |
| **架构范式** | 命令式编程 | 声明式状态机 |
| **底层实现** | LLMChain + OutputParser | LangGraph StateGraph |

**迁移要点**：

1. 修改导入路径：`langchain_classic.agents` → `langchain.agents`
2. 调整 Agent 创建：使用 `create_agent` 替代 `create_react_agent`
3. 简化提示词：移除显式 ReAct 模板，改为 `system_prompt`
4. 调整输入输出格式：`{"input": ...}` → `{"messages": [...]}`
5. 结果提取方式：`result["output"]` → `result['messages'][-1].content`

### 4.2 Plan-and-Execute 框架双版本实现对比

#### 4.2.1 LangChain 0.3/Classic 实现

**核心代码结构**：

```python
from langchain_experimental.plan_and_execute import (
    PlanAndExecute, 
    load_agent_executor, 
    load_chat_planner
)
from langchain import SerpAPIWrapper, LLMMathChain
from langchain.agents import Tool

# 1. 创建工具
search = SerpAPIWrapper()
llm_math_chain = LLMMathChain(llm=llm, verbose=True)

tools = [
    Tool(name="Search", func=search.run, description="用于回答关于当前事件的问题"),
    Tool(name="Calculator", func=llm_math_chain.run, description="用于计算")
]

# 2. 创建 Planner（实验性 API）
planner = load_chat_planner(llm)

# 3. 创建 Executor（实验性 API）
executor = load_agent_executor(llm, tools, verbose=True)

# 4. 组装 Plan-and-Execute Agent
agent = PlanAndExecute(planner=planner, executor=executor, verbose=True)

# 5. 执行
result = agent.invoke({"input": "问题内容"})
```

**关键实现要点**：

1. **实验性模块**：Plan-and-Execute 功能位于 `langchain_experimental` 模块，API 稳定性较低
2. **黑盒组件**：`load_chat_planner` 和 `load_agent_executor` 是黑盒函数，内部实现不可见
3. **简单组装**：`PlanAndExecute` 类负责协调 Planner 和 Executor 的工作
4. **快速上手**：代码量少，适合快速原型开发

**⚠️ 重要提示**：这些实验性 API 在 LangChain 1.0 中已被移除，需要使用自定义实现。

#### 4.2.2 LangChain 1.0 实现（自定义）

由于 LangChain 1.0 移除了 Plan-and-Execute 的实验性实现，需要基于核心组件自定义实现：

**核心代码结构**：

```python
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List, Dict, Any

# 1. 定义数据模型
class Step(BaseModel):
    id: int = Field(..., description="步骤的ID")
    description: str = Field(..., description="步骤的描述")
    status: str = Field("pending", description="步骤的状态")

class Plan(BaseModel):
    steps: List[Step] = Field(default_factory=list, description="计划中的步骤列表")

# 2. 实现 Planner 类
class Planner:
    def __init__(self, llm):
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个专业的任务规划师..."),
            ("human", "请为以下任务制定一个详细的执行计划:\n{input}")
        ])
        self.chain = self.prompt | self.llm

    def plan(self, input_str: str) -> Plan:
        response = self.chain.invoke({"input": input_str})
        # 解析 JSON 响应为 Plan 对象
        plan_data = json.loads(response.content)
        steps = [Step(**step) for step in plan_data.get("steps", [])]
        return Plan(steps=steps)

# 3. 实现 Executor 类
class Executor:
    def __init__(self, llm, tools):
        self.llm = llm
        self.tools = tools
        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt="你是一个执行代理人..."
        )

    def execute_step(self, step_description: str, context: str = "") -> str:
        input_message = f"请执行以下步骤:\n{step_description}\n\n这是之前步骤的结果:\n{context}"
        result = self.agent.invoke({
            "messages": [{"role": "user", "content": input_message}]
        })
        return result['messages'][-1].content

# 4. 实现 PlanAndExecuteAgent 类
class PlanAndExecuteAgent:
    def __init__(self, planner: Planner, executor: Executor):
        self.planner = planner
        self.executor = executor

    def run(self, input_str: str) -> Dict[str, Any]:
        # Phase 1: 制定计划
        plan = self.planner.plan(input_str)
        
        # Phase 2: 依次执行步骤
        context = ""
        results = []
        for step in plan.steps:
            result = self.executor.execute_step(step.description, context)
            results.append(result)
            context += f"\n步骤 {step.id} 的结果: {result}"
        
        # Phase 3: 生成最终答案
        final_answer = self._generate_final_answer(input_str, context)
        
        return {
            "input": input_str,
            "plan": plan,
            "intermediate_steps": results,
            "final_answer": final_answer
        }

# 5. 使用
planner = Planner(llm)
executor = Executor(llm, tools)
agent = PlanAndExecuteAgent(planner, executor)
result = agent.run("问题内容")
```

**关键实现要点**：

1. **数据模型**：使用 Pydantic 定义 `Step` 和 `Plan` 模型，确保类型安全和数据验证
2. **Planner 实现**：使用 `ChatPromptTemplate` 和管道操作符构建 LLM 链，输出 JSON 格式的计划
3. **Executor 实现**：内部封装 `create_agent`，负责单个步骤的执行和工具调用
4. **协调器**：`PlanAndExecuteAgent` 类协调 Planner 和 Executor，实现完整的三阶段流程

#### 4.2.3 双版本差异总结

| 特性 | LangChain 0.3 (实验性) | LangChain 1.0 (自定义) |
|------|------------------------|------------------------|
| **代码透明度** | 黑盒封装 | 完全可控，源码可见 |
| **自定义能力** | 有限 | 高度可扩展 |
| **错误处理** | 内置 | 可自定义策略 |
| **中间结果访问** | 受限 | 完全开放 |
| **执行流程控制** | 固定 | 可插拔、可重写 |
| **类型安全** | 较弱 | Pydantic 强类型 |
| **代码量** | 少 | 较多 |
| **学习曲线** | 平缓 | 较陡 |

### 4.3 Self-Ask 框架双版本实现对比

#### 4.3.1 LangChain 0.3/Classic 实现

**核心代码结构**：

```python
from langchain_classic.agents import create_self_ask_with_search_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate

# 1. 定义 Self-Ask 提示词模板
template = '''
Answer the following question. When needed, you can ask follow-up questions...

Examples:
Question: Who lived longer, Muhammad Ali or Alan Turing?
Are follow up questions needed here: Yes.
Follow up: How old was Muhammad Ali when he died?
Intermediate answer: Muhammad Ali was 74 years old when he died.
...

Question: {input}
Are follow up questions needed here: {agent_scratchpad}'''

prompt = PromptTemplate.from_template(template)

# 2. 配置工具
tools = [TavilySearch(
    max_results=1, 
    include_raw_content=True,
    name="Intermediate Answer"
)]

# 3. 创建 Self-Ask Agent（专用函数）
agent = create_self_ask_with_search_agent(llm, tools, prompt)

# 4. 创建 AgentExecutor
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True,
    handle_parsing_errors=True
)

# 5. 执行
result = agent_executor.invoke({"input": "问题内容"})
```

**关键实现要点**：

1. **专用函数**：使用 `create_self_ask_with_search_agent` 创建 Self-Ask Agent，内部硬编码了 Self-Ask 的输出解析逻辑
2. **模板变量**：必须包含 `{input}` 和 `{agent_scratchpad}` 占位符
3. **格式约束**：提示词中的格式关键字（Follow up/Intermediate answer）必须使用英文，这是解析器的硬编码要求
4. **工具命名**：工具名称 `"Intermediate Answer"` 与提示词中的格式呼应

#### 4.3.2 LangChain 1.0 实现

**核心代码结构**：

```python
from langchain.agents import create_agent

# 1. 定义系统提示词（纯字符串）
system_prompt = '''
Answer the following question. When needed, you can ask follow-up questions...

Examples:
Question: Who lived longer, Muhammad Ali or Alan Turing?
Are follow up questions needed here: Yes.
Follow up: How old was Muhammad Ali when he died?
Intermediate answer: Muhammad Ali was 74 years old when he died.
...

IMPORTANT: 
1. ONLY use the exact format shown above
2. DO NOT include any explanations or extra text
3. End your response with "So the final answer is: [answer]"
4. For questions you don't know, you can use tools to get answers to them.
'''

# 2. 配置工具
tools = [TavilySearch(
    max_results=1, 
    include_raw_content=True,
    name="Intermediate Answer"
)]

# 3. 创建 Agent（通用函数）
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    debug=True
)

# 4. 执行（messages 格式）
result = agent.invoke({
    "messages": [
        {"role": "user", "content": "问题内容"}
    ]
})

# 5. 提取结果
final_answer = result['messages'][-1].content
```

**关键实现要点**：

1. **通用接口**：使用 `create_agent` 替代专用的 `create_self_ask_with_search_agent`，Self-Ask 行为完全由 `system_prompt` 定义
2. **提示词工程**：需要在 `system_prompt` 中提供充分的 few-shot 示例和格式约束
3. **无模板变量**：不再需要 `{input}` 和 `{agent_scratchpad}` 占位符
4. **调试模式**：使用 `debug=True` 参数启用调试，替代 `langchain.debug = True`

#### 4.3.3 双版本差异总结

| 维度 | LangChain 0.3 | LangChain 1.0 |
|------|---------------|---------------|
| **Agent 创建** | `create_self_ask_with_search_agent()` + `AgentExecutor` | `create_agent()` |
| **专用性** | 专用 Self-Ask Agent 类 | 通用 Agent，行为由提示词控制 |
| **状态管理** | `intermediate_steps` 列表 | `messages` 列表 |
| **提示词** | `PromptTemplate` + `{agent_scratchpad}` | `system_prompt` 字符串 |
| **输出解析** | 框架硬编码正则解析 | LLM 按提示词格式输出 |
| **调试** | `langchain.debug = True` | `debug=True` 参数 |
| **调用方式** | `invoke({"input": "..."})` | `invoke({"messages": [...]})` |
| **结果结构** | `{"input", "output", "intermediate_steps"}` | `{"messages": [...]}` |

### 4.4 Thinking-and-Self-Reflection 框架双版本实现对比

#### 4.4.1 LangChain 0.3/Classic 实现

**核心代码结构**：

```python
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate

# 1. 定义 Thinking-and-Self-Reflection 提示词模板
template = '''
Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format, which includes explicit thinking and reflection stages:

Question: the input question you must answer

Thought: Analyze the problem and think about what needs to be done...

Reflection: Critically evaluate your thinking process...
- Is my understanding of the problem correct?
- Are there any assumptions I should verify?
...

Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action

Observation: the result of the action

Evaluation: Evaluate the observation...
- Does this result answer my question?
- Is the result reliable and accurate?
...

... (this Thought/Reflection/Action/Action Input/Observation/Evaluation can repeat N times)

Thought: Now I have gathered enough information...
Reflection: Review the entire process to ensure the conclusion is sound...
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}'''

prompt = PromptTemplate.from_template(template)

# 2. 创建 Agent
agent = create_react_agent(llm, tools, prompt)

# 3. 创建 AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    handle_parsing_errors=True,
    verbose=True,
    max_iterations=10
)

# 4. 执行
result = agent_executor.invoke({"input": "问题内容"})
```

**关键实现要点**：

1. **扩展 ReAct 模板**：在标准 ReAct 模板基础上增加 Reflection 和 Evaluation 阶段
2. **阶段定义**：通过提示词明确定义 Thinking、Reflection、Action、Observation、Evaluation 五个阶段
3. **引导性问题**：在 Reflection 和 Evaluation 阶段使用引导性问题帮助 LLM 进行深入思考
4. **循环控制**：使用 `max_iterations` 限制最大迭代次数，防止无限循环

#### 4.4.2 LangChain 1.0 实现

**核心代码结构**：

```python
from langchain.agents import create_agent

# 1. 定义系统提示词
system_prompt = """You are an AI assistant with advanced meta-cognitive capabilities...

When solving problems, follow this structured thinking process:

## Phase 1: Deep Thinking
Analyze the problem from multiple angles:
- What is the core question being asked?
- What information do I need to gather?
- What are the potential approaches to solve this?
...

## Phase 2: Critical Reflection
Before taking action, critically evaluate your thinking:
- Is my understanding of the problem correct and complete?
- Are there any hidden complexities I should consider?
- What could go wrong with my planned approach?
...

## Phase 3: Action
Based on your reflection, decide on the best action:
- Use available tools when you need external information...
- Choose the most appropriate tool for the task
...

## Phase 4: Evaluation
After receiving results, evaluate them critically:
- Does this result directly answer my question?
- Is the information reliable and sufficient?
...

## Phase 5: Iteration
Repeat the thinking-reflection-action-evaluation cycle until you have:
- Gathered sufficient reliable information
- Verified your reasoning through reflection
- Reached a well-supported conclusion

## Final Answer
When you have completed your analysis:
- Summarize your findings clearly
- Explain your reasoning process
...

Remember: Quality thinking is more important than speed. Take time to reflect deeply.
"""

# 2. 创建 Agent
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    debug=True
)

# 3. 执行
result = agent.invoke({
    "messages": [
        {"role": "user", "content": "问题内容"}
    ]
})

# 4. 提取结果
final_answer = result['messages'][-1].content
```

**关键实现要点**：

1. **阶段化提示词**：使用 Markdown 标题清晰划分五个阶段，每个阶段包含具体的引导性问题
2. **角色定义**：明确定义 AI 助手为具有元认知能力的助手，强调深度思考和反思
3. **迭代机制**：明确说明需要重复思考-反思-行动-评估循环，直到满足结束条件
4. **质量导向**：强调"质量思考比速度更重要"，引导 LLM 进行更深入的思考

#### 4.4.3 双版本差异总结

| 对比维度 | LangChain 0.3/Classic | LangChain 1.0 |
|----------|----------------------|---------------|
| **导入路径** | `langchain_classic.agents` | `langchain.agents` |
| **Agent 创建** | `create_react_agent(llm, tools, prompt)` | `create_agent(model, tools, system_prompt)` |
| **执行器** | 显式 `AgentExecutor` | 内部封装 |
| **架构范式** | 命令式编程 | 声明式图编排 |
| **提示词管理** | `PromptTemplate` + 变量插值 | `system_prompt` 字符串 |
| **输入格式** | `{"input": "..."}` | `{"messages": [...]}` |
| **输出格式** | `{"output": "...", "intermediate_steps": [...]}` | `{"messages": [...]}` |
| **状态管理** | 隐式 `agent_scratchpad` | 显式 `messages` 列表 |
| **可视化** | 不支持 | 支持 LangGraph 可视化 |

---

## 五、实际选型指南与生产环境建议

### 5.1 框架选型决策树

在面对具体的业务需求时，如何选择合适的认知框架？以下决策树可以帮助你做出正确的选择：

```
任务复杂度评估
│
├─ 简单任务（单步可完成）
│  └─ 直接使用 LLM，无需 Agent 框架
│
├─ 中等复杂度（需要多步推理）
│  ├─ 需要实时信息？
│  │  ├─ 是 → ReAct
│  │  └─ 否 → Chain-of-Thought
│  │
│  └─ 需要分解为明确步骤？
│     ├─ 是 → Plan-and-Execute
│     └─ 否 → ReAct
│
└─ 高复杂度（需要深度推理和自我修正）
   ├─ 需要自问自答式的探索？
   │  ├─ 是 → Self-Ask
   │  └─ 否 → Thinking-and-Self-Reflection
   │
   └─ 需要显式反思和评估？
      ├─ 是 → Thinking-and-Self-Reflection
      └─ 否 → ReAct
```

### 5.2 四大框架适用场景对比

| 框架 | 最佳适用场景 | 不适用场景 | 理由 |
|------|-------------|-----------|------|
| **ReAct** | 需要实时信息的问答、多步骤工具调用、探索性任务 | 目标非常明确的固定流程任务 | ReAct 的动态决策能力适合探索性任务，但对于固定流程可能过于灵活 |
| **Plan-and-Execute** | 复杂数据分析、研究报告生成、明确的多步骤任务 | 需要频繁调整策略的探索性任务 | 先规划后执行的模式适合目标明确的任务，但缺乏 ReAct 的灵活性 |
| **Self-Ask** | 多跳推理问题、比较类问题、关系追溯问题 | 单步可回答的简单问题 | 自问自答的机制适合需要分解的复杂问题，但对于简单问题过于繁琐 |
| **Thinking-and-Self-Reflection** | 高风险决策、复杂推理任务、需要自我修正的场景 | 实时性要求高的简单任务 | 深度思考和反思带来更高的准确性，但也增加了延迟 |

### 5.3 LangChain 版本选型建议

#### 5.3.1 选择 LangChain 0.3/Classic 的场景

**推荐场景**：

1. **存量项目维护**：已有项目基于 Classic 版本构建，迁移成本较高
2. **快速原型开发**：需要快速验证想法，Classic 的学习曲线更平缓
3. **教学和学习**：概念清晰，便于理解 Agent 框架的底层原理
4. **完全控制需求**：需要精细控制提示词模板和执行流程的每个细节
5. **第三方集成**：依赖的第三方库仅支持 Classic 版本

**具体建议**：

```python
# 适合使用 Classic 的典型场景

# 场景1：需要完全控制提示词模板
template = '''
# 自定义的、非标准的提示词格式
# 需要精细控制每个细节
'''
prompt = PromptTemplate.from_template(template)

# 场景2：需要兼容旧代码
from langchain_classic.agents import create_react_agent
agent = create_react_agent(llm, tools, prompt)  # 与旧项目保持一致

# 场景3：教学演示
# Classic 的命令式编程风格更易于理解执行流程
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
```

#### 5.3.2 选择 LangChain 1.0 的场景

**推荐场景**：

1. **新建项目**：没有历史包袱，可以直接采用最新架构
2. **生产环境部署**：需要更好的可观测性、错误处理和性能优化
3. **复杂工作流**：需要条件分支、并行执行、人工介入等高级特性
4. **团队协作**：更简洁的 API 和更好的类型提示，有利于团队协作
5. **长期技术储备**：官方主推方向，新特性优先在 1.0 中发布

**具体建议**：

```python
# 适合使用 1.0 的典型场景

# 场景1：生产环境部署
from langchain.agents import create_agent
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    debug=True  # 更好的可观测性
)

# 场景2：复杂工作流（基于 LangGraph）
# 可以添加自定义状态节点，如人工审核、缓存层等

# 场景3：流式处理
# 1.0 原生支持流式输出，适合实时交互场景
```

### 5.4 生产环境部署建议

#### 5.4.1 可观测性建设

**LangChain 0.3/Classic**：

```python
# 1. 启用详细日志
import langchain
langchain.debug = True

# 2. 使用回调函数监控执行
from langchain.callbacks import FileCallbackHandler
callback = FileCallbackHandler("agent.log")

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    callbacks=[callback],
    verbose=True
)

# 3. 记录中间步骤
result = agent_executor.invoke({"input": "问题"})
print(f"执行步骤数: {len(result['intermediate_steps'])}")
```

**LangChain 1.0**：

```python
# 1. 启用调试模式
agent = create_agent(..., debug=True)

# 2. 使用 LangSmith 进行生产环境追踪
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your-api-key"

# 3. 分析 messages 列表获取完整执行轨迹
result = agent.invoke({"messages": [...]})
for msg in result['messages']:
    print(f"{msg['role']}: {msg['content'][:100]}...")
```

#### 5.4.2 错误处理与容错策略

**通用建议**：

1. **设置最大迭代次数**：防止无限循环
2. **启用解析错误处理**：自动重试解析失败的响应
3. **实现降级策略**：当 Agent 失败时，回退到简单策略
4. **监控关键指标**：成功率、平均迭代次数、平均延迟等

**代码示例**：

```python
# LangChain 0.3/Classic
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=10,  # 限制最大迭代次数
    handle_parsing_errors=True,  # 解析错误时自动重试
    early_stopping_method="generate",  # 提前停止策略
    verbose=True
)

# LangChain 1.0
# 使用 try-except 包装调用
try:
    result = agent.invoke({"messages": [...]})
except Exception as e:
    # 降级到直接 LLM 调用
    result = llm.invoke("问题内容")
```

#### 5.4.3 性能优化策略

| 优化点 | 策略 | 预期效果 |
|-------|------|---------|
| **工具结果缓存** | 对重复性查询（如天气、汇率）缓存结果 | 减少 API 调用，降低延迟和成本 |
| **并行工具执行** | 当多个工具调用之间没有依赖关系时并行执行 | 缩短总执行时间 |
| **上下文压缩** | 对历史结果进行摘要，减少 token 消耗 | 降低成本，提高响应速度 |
| **模型选择** | 简单任务使用轻量级模型，复杂任务使用强模型 | 平衡成本和性能 |
| **流式输出** | 对长回复使用流式输出 | 提升用户体验 |

### 5.5 提示词工程最佳实践

#### 5.5.1 Few-shot 示例设计

无论使用哪个版本，Few-shot 示例都是提升 Agent 效果的关键：

```python
# 有效的 Few-shot 示例设计原则

system_prompt = '''
Answer the following question...

Examples:

# 示例1：展示标准流程
Question: 示例问题1
Thought: 思考过程...
Action: 工具名称
Action Input: 工具输入
Observation: 工具结果
...
Final Answer: 最终答案

# 示例2：展示错误恢复
Question: 示例问题2
Thought: 思考过程...
Action: 工具名称
Action Input: 工具输入
Observation: 错误结果
Thought: 发现错误，调整策略...
Action: 另一个工具
...
Final Answer: 最终答案

# 示例3：展示边界情况
...

IMPORTANT:
1. ONLY use the exact format shown above
2. DO NOT include any explanations or extra text
3. End your response with "Final Answer: [answer]"
'''
```

**设计原则**：
1. **覆盖典型场景**：示例应该覆盖常见的任务类型
2. **展示错误恢复**：包含展示如何从错误中恢复的示例
3. **格式一致性**：所有示例使用完全相同的格式
4. **数量适中**：通常 2-4 个示例效果最佳

#### 5.5.2 格式约束设计

```python
# 有效的格式约束示例

format_constraints = '''
IMPORTANT: 
1. ONLY use the exact format shown above
2. DO NOT include any explanations or extra text
3. DO NOT use markdown formatting like **bold**
4. ONLY output in the specified format
5. End your response with "Final Answer: [answer]"
6. For questions you don't know, you can use tools to get answers to them.
'''
```

**设计原则**：
1. **明确禁止**：明确说明不允许的行为
2. **正面引导**：说明期望的输出格式
3. **负面强化**：使用"否则将受到惩罚"等语句增强约束力
4. **结束标记**：明确指定结束标记，便于解析

### 5.6 迁移路径与风险评估

#### 5.6.1 从 0.3 迁移到 1.0 的步骤

**阶段1：评估与准备**
1. 识别当前使用的实验性功能（如 Plan-and-Execute）
2. 分析自定义需求，确定需要自定义实现的组件
3. 制定详细的迁移计划和时间表

**阶段2：依赖升级**
1. 升级依赖到 LangChain 1.0
2. 更新导入路径
3. 实现自定义组件替代实验性功能

**阶段3：代码迁移**
1. 逐步替换 `create_react_agent` 为 `create_agent`
2. 转换提示词模板为 `system_prompt`
3. 调整输入输出格式

**阶段4：测试验证**
1. 编写单元测试确保功能一致性
2. 并行运行新旧系统对比结果
3. 性能测试和稳定性测试

#### 5.6.2 风险评估与缓解策略

| 风险 | 影响 | 缓解策略 |
|------|------|---------|
| API 破坏性变更 | 高 | 关注官方迁移指南，使用版本锁定 |
| 性能回归 | 中 | 充分的性能测试，设置性能基线 |
| 提示词效果下降 | 中 | A/B 测试，逐步切换流量 |
| 生态兼容性 | 中 | 验证所有第三方依赖的兼容性 |
| 团队学习成本 | 低 | 提前培训，准备文档和示例 |

---

## 六、总结与展望

### 6.1 四大认知框架核心要点回顾

```
AI Agent 认知框架对比总结
═══════════════════════════

1. ReAct (Reasoning + Acting)
   ├── 核心思想：推理与行动相结合
   ├── 认知循环：Thought -> Action -> Observation
   ├── 最佳场景：需要实时信息的探索性任务
   └── 版本差异：0.3需完整模板，1.0只需system_prompt

2. Plan-and-Execute
   ├── 核心思想：先规划后执行
   ├── 架构分离：Planner(做什么) + Executor(怎么做)
   ├── 最佳场景：目标明确的多步骤任务
   └── 版本差异：0.3有实验性API，1.0需自定义实现

3. Self-Ask
   ├── 核心思想：自问自答的迭代推理
   ├── 认知机制：Follow up -> Intermediate answer
   ├── 最佳场景：多跳推理、比较类问题
   └── 版本差异：0.3有专用Agent类，1.0用通用create_agent

4. Thinking-and-Self-Reflection
   ├── 核心思想：显式思考与反思
   ├── 认知循环：思考->反思->行动->评估
   ├── 最佳场景：高风险、高复杂度任务
   └── 版本差异：0.3扩展ReAct模板，1.0用阶段化system_prompt
```

### 6.2 LangChain 版本演进趋势

**从 0.3 到 1.0 的范式转变**：

```
LangChain 演进路线
═══════════════════

LangChain 0.x                    LangChain 1.0
─────────────                    ─────────────

专用 Agent 类                     通用 Agent 创建
├─ SelfAskAgent                   └─ create_agent()
├─ ReActAgent                          ↑
├─ PlanAndExecuteAgent                 │
└─ ...                          行为由提示词定义
       │                              │
       ▼                              ▼
框架硬编码逻辑 ◄─────────────────► 提示词工程
       │                              │
       ▼                              ▼
黑盒、难调试 ◄──────────────────► 透明、可控
       │                              │
       ▼                              ▼
快速上手 ◄──────────────────────► 深度定制

趋势: 从"框架智能"向"LLM 智能"转移
      框架越来越薄，LLM 能力越来越核心
```

**这种转变的深层含义**：

1. **LLM 能力的信任**：随着 LLM 能力的提升，框架设计者越来越信任模型本身的能力，将更多的决策权交给模型
2. **提示词工程的重要性**：在 1.0 版本中，提示词工程成为决定 Agent 效果的关键因素
3. **开发者的责任转移**：从学习框架 API 转向理解 LLM 能力和设计有效的提示词

### 6.3 生产环境选型建议

**短期（0-6个月）**：
- 存量项目继续维护在 Classic 版本，风险最低
- 新项目可以评估 1.0 版本，但需充分测试
- 关注 LangChain 官方的最新动态和迁移指南

**中期（6-12个月）**：
- 逐步将核心项目迁移到 1.0 版本
- 建立内部的提示词工程最佳实践
- 培养团队的 LangGraph 能力

**长期（12个月以上）**：
- 全面采用 1.0 版本作为标准技术栈
- 探索 LangGraph 的高级特性（并行执行、人工介入等）
- 构建领域特定的 Agent 框架

### 6.4 未来发展趋势

**认知框架的演进方向**：

1. **自适应框架**：根据任务复杂度自动选择合适的认知框架
2. **混合架构**：结合多种框架的优势，如 ReAct + Plan-and-Execute
3. **多 Agent 协作**：多个 Agent 之间相互协作、相互反思
4. **人机协同**：引入人类反馈，指导 Agent 改进决策策略
5. **自学习机制**：从成功和失败的案例中学习，自动优化提示词和策略

**LangChain 生态的发展方向**：

1. **LangGraph 的成熟**：更强大的状态管理和可视化能力
2. **与模型能力的深度集成**：更好地利用新模型的能力（如 o1 的推理能力）
3. **企业级特性的完善**：更好的安全性、合规性、可观测性支持
4. **垂直领域解决方案**：针对特定行业（金融、医疗、法律等）的预置解决方案

### 6.5 给开发者的建议

**对于初学者**：
1. 从 Classic 版本入手，理解 Agent 框架的基本概念
2. 深入理解 ReAct 框架，这是其他框架的基础
3. 掌握提示词工程的基本技巧

**对于有经验的开发者**：
1. 学习 LangChain 1.0 的新架构，特别是 LangGraph
2. 深入研究提示词工程，这是 1.0 版本的核心技能
3. 关注 LLM 能力的演进，及时调整 Agent 设计策略

**对于团队负责人**：
1. 制定清晰的技术演进路线图
2. 平衡技术先进性和项目稳定性
3. 投资团队的能力建设，特别是提示词工程能力

---

## 附录

### A. 代码文件索引

| 文件路径 | 说明 | 适用版本 |
|---------|------|---------|
| `01_reason_act/01_reAct_langchain0.3.py` | ReAct Classic 实现 | LangChain 0.3 |
| `01_reason_act/02_reAct_langchain1.0.py` | ReAct 1.0 实现 | LangChain 1.0 |
| `02_plan_and_execute/01_plan_and_execute_langchain0.3.py` | Plan-and-Execute 实验性实现 | LangChain 0.3 |
| `02_plan_and_execute/02_plan_and_execute_langchain1.0.py` | Plan-and-Execute 1.0 入口 | LangChain 1.0 |
| `02_plan_and_execute/plan_and_execute_langchain1_0_self_define.py` | Plan-and-Execute 自定义实现 | LangChain 1.0 |
| `03_self_ask/01_self_ask_langchain0.3.py` | Self-Ask Classic 实现 | LangChain 0.3 |
| `03_self_ask/02_self_ask_langchain1.0.py` | Self-Ask 1.0 实现 | LangChain 1.0 |
| `04_thinking_and_self-Reflection/01_thinking_and_reflection_langchain0.3.py` | Thinking-and-Reflection Classic 实现 | LangChain 0.3 |
| `04_thinking_and_self-Reflection/02_thinking_and_reflection_langchain1.0.py` | Thinking-and-Reflection 1.0 实现 | LangChain 1.0 |

### B. 快速参考卡片

#### B.1 ReAct 框架快速参考

```python
# LangChain 0.3/Classic
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate

template = '''Answer the following questions...
Question: {input}
Thought: {agent_scratchpad}'''
prompt = PromptTemplate.from_template(template)

agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
result = agent_executor.invoke({"input": "问题"})

# LangChain 1.0
from langchain.agents import create_agent

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="尽你所能回答问题..."
)
result = agent.invoke({"messages": [{"role": "user", "content": "问题"}]})
final_answer = result['messages'][-1].content
```

#### B.2 Plan-and-Execute 框架快速参考

```python
# LangChain 0.3/Classic
from langchain_experimental.plan_and_execute import (
    PlanAndExecute, load_agent_executor, load_chat_planner
)

planner = load_chat_planner(llm)
executor = load_agent_executor(llm, tools, verbose=True)
agent = PlanAndExecute(planner=planner, executor=executor)
result = agent.invoke({"input": "问题"})

# LangChain 1.0（需自定义实现）
# 参考 plan_and_execute_langchain1_0_self_define.py
```

#### B.3 Self-Ask 框架快速参考

```python
# LangChain 0.3/Classic
from langchain_classic.agents import create_self_ask_with_search_agent, AgentExecutor

template = '''Answer the following question...
Question: {input}
Are follow up questions needed here: {agent_scratchpad}'''
prompt = PromptTemplate.from_template(template)

agent = create_self_ask_with_search_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
result = agent_executor.invoke({"input": "问题"})

# LangChain 1.0
from langchain.agents import create_agent

system_prompt = '''Answer the following question...
IMPORTANT: End with "So the final answer is: [answer]"'''

agent = create_agent(model=llm, tools=tools, system_prompt=system_prompt)
result = agent.invoke({"messages": [{"role": "user", "content": "问题"}]})
```

#### B.4 Thinking-and-Self-Reflection 框架快速参考

```python
# LangChain 0.3/Classic
from langchain_classic.agents import create_react_agent, AgentExecutor

template = '''Use the following format:
Thought: Analyze the problem...
Reflection: Critically evaluate...
Action: the action to take...
Observation: the result...
Evaluation: Evaluate the observation...
Final Answer: the final answer

Question: {input}
Thought: {agent_scratchpad}'''

prompt = PromptTemplate.from_template(template)
agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# LangChain 1.0
from langchain.agents import create_agent

system_prompt = '''## Phase 1: Deep Thinking
Analyze the problem from multiple angles...

## Phase 2: Critical Reflection
Before taking action, critically evaluate...

## Phase 3: Action
Based on your reflection...

## Phase 4: Evaluation
After receiving results...

## Phase 5: Iteration
Repeat until...'''

agent = create_agent(model=llm, tools=tools, system_prompt=system_prompt)
```

### C. 常见错误与解决方案

| 错误 | 原因 | 解决方案 |
|------|------|---------|
| `Could not parse LLM output` | LLM 输出格式不符合预期 | 增加格式约束提示，启用 `handle_parsing_errors=True` |
| 工具不被调用 | 工具名称与提示词不匹配 | 确保工具名称与提示词中的 Action 名称一致 |
| 无限循环 | 缺乏停止条件或模型陷入循环 | 设置 `max_iterations`，在提示词中明确结束标记 |
| 结果为空 | 结果提取方式错误 | 0.3 使用 `result["output"]`，1.0 使用 `result['messages'][-1].content` |
| 中文格式解析失败 | LangChain 解析器要求英文关键字 | 使用英文关键字（Thought/Action/Observation） |

### D. 性能基准参考

基于典型任务的性能对比（仅供参考，实际性能取决于具体模型和任务）：

| 框架 | 平均迭代次数 | 平均 Token 消耗 | 平均延迟 | 准确率 |
|------|-------------|----------------|---------|-------|
| ReAct | 3-5 | 中等 | 中等 | 85-90% |
| Plan-and-Execute | 2-4（规划）+ 步骤数 | 较高 | 较高 | 88-92% |
| Self-Ask | 4-8 | 较高 | 较高 | 87-91% |
| Thinking-and-Self-Reflection | 5-10 | 高 | 高 | 90-95% |

---

*文档生成时间: 2026年3月*
*基于 LangChain 0.3 和 1.0 版本*
*作者: AI Agent 技术团队*

---

**免责声明**：本文档基于 LangChain 0.3 和 1.0 版本的代码分析和实践经验编写。由于 LangChain 框架仍在快速演进中，部分 API 可能会发生变化。建议读者在实际使用时参考官方最新文档，并进行充分的测试验证。文档中的代码示例仅供参考，生产环境使用前请进行安全审查和性能测试。