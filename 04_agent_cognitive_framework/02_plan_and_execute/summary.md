# Plan-and-Execute 智能体认知框架深度解析

## 目录

1. [框架概述](#一框架概述)
2. [设计原理与理论基础](#二设计原理与理论基础)
3. [架构设计详解](#三架构设计详解)
4. [LangChain 0.3 vs 1.0 实现对比](#四langchain-03-vs-10-实现对比)
5. [核心组件实现分析](#五核心组件实现分析)
6. [工作流程详解](#六工作流程详解)
7. [最佳实践与优化建议](#七最佳实践与优化建议)
8. [总结与展望](#八总结与展望)

---

## 一、框架概述

### 1.1 什么是 Plan-and-Execute？

**Plan-and-Execute（规划-执行）** 是一种先进的智能体（Agent）认知架构，它将复杂任务的处理过程明确划分为两个核心阶段：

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

### 1.2 与 ReAct 框架的区别

| 特性 | ReAct (Reason-Act) | Plan-and-Execute |
|------|-------------------|------------------|
| **决策方式** | 单步思考-行动循环 | 先全局规划，后执行 |
| **计划可见性** | 隐式（在思考中） | 显式（结构化计划） |
| **执行顺序** | 动态决定下一步 | 按计划顺序执行 |
| **适用场景** | 探索性任务 | 目标明确的复杂任务 |
| **可解释性** | 中等 | 高（计划可审查） |
| **灵活性** | 高（可中途改变） | 中等（计划可调整） |

### 1.3 核心优势

1. **清晰的任务分解**：将复杂问题转化为可管理的步骤
2. **可预测的执行流程**：计划提供了执行的路线图
3. **更好的可解释性**：用户可以审查和修改计划
4. **中间结果可追溯**：每个步骤的输出都被记录
5. **错误隔离**：单个步骤失败不影响整体框架

---

## 二、设计原理与理论基础

### 2.1 认知科学基础

Plan-and-Execute 架构的设计灵感来源于人类解决问题的认知过程：

```
人类问题解决模型 (Newell & Simon, 1972)
═══════════════════════════════════════════════

问题空间理论:
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  初始状态    │ ──► │  操作算子    │ ──► │  目标状态    │
│  (问题)     │     │  (步骤)     │     │  (答案)     │
└─────────────┘     └─────────────┘     └─────────────┘

Plan-and-Execute 映射:
• 初始状态 → 用户输入
• 操作算子 → Plan中的步骤
• 目标状态 → 最终答案
```

### 2.2 软件工程原则

**关注点分离 (Separation of Concerns)**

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

**开闭原则 (Open/Closed Principle)**

- 对扩展开放：可以添加新的Planner或Executor实现
- 对修改封闭：核心流程不需要修改即可支持新功能

### 2.3 设计模式应用

| 设计模式 | 应用场景 | 实现位置 |
|---------|---------|---------|
| **策略模式** | 不同的规划/执行策略 | Planner/Executor 类层次 |
| **模板方法** | 定义执行流程骨架 | PlanAndExecuteAgent.run() |
| **工厂模式** | 创建Agent实例 | create_plan_and_execute_agent() |
| **责任链** | 步骤间的结果传递 | context 累积机制 |

---

## 三、架构设计详解

### 3.1 整体架构图

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                        Plan-and-Execute 系统架构                              │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                    PlanAndExecuteAgent (协调器)                       │   │
│  │  ┌────────────────────────────────────────────────────────────────┐  │   │
│  │  │  run(input)                                                     │  │   │
│  │  │    ├── 1. plan = planner.plan(input)                           │  │   │
│  │  │    ├── 2. for step in plan:                                    │  │   │
│  │  │    │      result = executor.execute_step(step, context)        │  │   │
│  │  │    │      context += result                                    │  │   │
│  │  │    └── 3. final_answer = summarize(context)                    │  │   │
│  │  └────────────────────────────────────────────────────────────────┘  │   │
│  └──────────────────────┬──────────────────────┬────────────────────────┘   │
│                         │                      │                             │
│              ┌──────────┘                      └──────────┐                  │
│              ▼                                           ▼                  │
│  ┌──────────────────────────┐              ┌──────────────────────────┐     │
│  │       Planner            │              │       Executor           │     │
│  │  ┌────────────────────┐  │              │  ┌────────────────────┐  │     │
│  │  │ LLM Chain          │  │              │  │ Agent (create_agent)│  │     │
│  │  │ ┌────────────────┐ │  │              │  │ ┌────────────────┐ │  │     │
│  │  │ │ System Prompt  │ │  │              │  │ │ System Prompt  │ │  │     │
│  │  │ │ Human Prompt   │ │  │              │  │ │ Tools          │ │  │     │
│  │  │ └────────────────┘ │  │              │  │ └────────────────┘ │  │     │
│  │  └────────────────────┘  │              │  └────────────────────┘  │     │
│  │           │              │              │           │              │     │
│  │           ▼              │              │           ▼              │     │
│  │  ┌────────────────────┐  │              │  ┌────────────────────┐  │     │
│  │  │ Plan (Pydantic)    │  │              │  │ Step Result        │  │     │
│  │  │ - List[Step]       │  │              │  │ - String           │  │     │
│  │  └────────────────────┘  │              │  └────────────────────┘  │     │
│  └──────────────────────────┘              └──────────────────────────┘     │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 数据流图

```
用户输入: "100元能买几束玫瑰花？"
│
▼
┌────────────────────────────────────────────────────────────────┐
│ Planner.plan()                                                  │
│ 提示词: "将以下任务分解为执行步骤..."                              │
└────────────────────────────────────────────────────────────────┘
│
▼
Plan 对象:
{
  "steps": [
    {"id": 1, "description": "搜索当前玫瑰花的价格"},
    {"id": 2, "description": "计算100元可以购买的数量"}
  ]
}
│
▼
┌────────────────────────────────────────────────────────────────┐
│ 执行循环 (for each step)                                        │
│                                                                 │
│ Step 1: "搜索当前玫瑰花的价格"                                   │
│   │                                                             │
│   ▼                                                             │
│ ┌──────────────────────────────────────────────────────────┐   │
│ │ Executor.execute_step()                                   │   │
│ │   ├── Agent 决策: 使用 Search 工具                         │   │
│ │   ├── 调用 SerpAPIWrapper.run("玫瑰花价格")                │   │
│ │   └── 返回: "每束约30-50元"                                │   │
│ └──────────────────────────────────────────────────────────┘   │
│   │                                                             │
│   ▼                                                             │
│ context = "步骤1结果: 每束约30-50元"                             │
│                                                                 │
│ Step 2: "计算100元可以购买的数量"                                │
│   │                                                             │
│   ▼                                                             │
│ ┌──────────────────────────────────────────────────────────┐   │
│ │ Executor.execute_step()                                   │   │
│ │   ├── Agent 决策: 使用 Calculator 工具                     │   │
│ │   ├── 调用 LLMMathChain.run("100 / 40")                   │   │
│ │   └── 返回: "2.5束"                                        │   │
│ └──────────────────────────────────────────────────────────┘   │
│   │                                                             │
│   ▼                                                             │
│ context += "\n步骤2结果: 2.5束"                                 │
└────────────────────────────────────────────────────────────────┘
│
▼
┌────────────────────────────────────────────────────────────────┐
│ 最终总结                                                        │
│ 提示词: "根据以下执行过程，给出最终答案..."                        │
│ 输入: context (包含所有步骤结果)                                  │
└────────────────────────────────────────────────────────────────┘
│
▼
最终答案: "根据当前市场价格，100元人民币大约可以购买2-3束玫瑰花。"
```

---

## 四、LangChain 0.3 vs 1.0 实现对比

### 4.1 API 架构变化

```
LangChain 0.3 (实验性实现)
═══════════════════════════════════════════════════════════════════

依赖导入:
  from langchain_experimental.plan_and_execute import (
      PlanAndExecute,
      load_agent_executor,
      load_chat_planner
  )

使用方式:
  planner = load_chat_planner(llm)           # 黑盒加载
  executor = load_agent_executor(llm, tools) # 黑盒加载
  agent = PlanAndExecute(planner, executor)  # 组装
  result = agent.invoke({"input": "..."})

特点:
  ✓ 快速上手，代码量少
  ✗ 内部实现不可见
  ✗ 难以自定义和扩展
  ✗ 调试困难


LangChain 1.0 (自定义实现)
═══════════════════════════════════════════════════════════════════

依赖导入:
  from langchain.agents import create_agent
  from langchain_core.tools import BaseTool
  from langchain_core.prompts import ChatPromptTemplate

使用方式:
  planner = Planner(llm)                     # 自定义实现
  executor = Executor(llm, tools)            # 自定义实现
  agent = PlanAndExecuteAgent(planner, executor)
  result = agent.run("...")

特点:
  ✓ 完全可控，源码透明
  ✓ 高度可扩展
  ✓ 易于调试和优化
  ✓ 更好的类型安全
  ○ 需要更多代码
```

### 4.2 模块组织对比

| 组件 | LangChain 0.3 | LangChain 1.0 |
|-----|---------------|---------------|
| **搜索工具** | `langchain.SerpAPIWrapper` | `langchain_community.utilities.SerpAPIWrapper` |
| **数学链** | `langchain.LLMMathChain` | `langchain_classic.chains.llm_math.base.LLMMathChain` |
| **工具基类** | `langchain.agents.Tool` | `langchain_core.tools.Tool` |
| **Agent创建** | `load_agent_executor()` | `create_agent()` |
| **提示词** | 内置 | `ChatPromptTemplate` |

### 4.3 代码实现对比

#### LangChain 0.3 实现

```python
# 简洁但黑盒化
from langchain_experimental.plan_and_execute import (
    PlanAndExecute, load_agent_executor, load_chat_planner
)

planner = load_chat_planner(llm)
executor = load_agent_executor(llm, tools, verbose=True)
agent = PlanAndExecute(planner=planner, executor=executor)
result = agent.invoke({"input": "..."})
```

#### LangChain 1.0 实现

```python
# 显式但完全可控
from plan_and_execute_langchain1_0_self_define import (
    Planner, Executor, PlanAndExecuteAgent
)

planner = Planner(llm)
executor = Executor(llm, tools)
agent = PlanAndExecuteAgent(planner, executor)
result = agent.run("...")
```

### 4.4 迁移策略建议

```
迁移路径
════════

现有项目 (LangChain 0.3)
│
├─ 评估阶段 ───────────────────────────────────────────────┐
│  • 识别当前使用的实验性功能                                │
│  • 分析自定义需求                                          │
│  • 制定迁移计划                                            │
│                                                           │
├─ 准备阶段 ───────────────────────────────────────────────┤
│  • 升级依赖到 LangChain 1.0                               │
│  • 更新导入路径                                            │
│  • 实现自定义组件替代实验性功能                             │
│                                                           │
├─ 实施阶段 ───────────────────────────────────────────────┤
│  • 逐步实现 Planner/Executor                              │
│  • 编写单元测试                                            │
│  • 并行运行新旧系统对比结果                                 │
│                                                           │
└─ 验证阶段 ───────────────────────────────────────────────┘
   • 功能验证
   • 性能对比
   • 全面切换
```

---

## 五、核心组件实现分析

### 5.1 Planner（规划器）

#### 职责
- 理解用户意图
- 分解复杂任务
- 生成结构化计划

#### 实现要点

```python
class Planner:
    """
    规划器核心实现解析
    """
    
    def __init__(self, llm):
        self.llm = llm
        # 关键设计: 使用 ChatPromptTemplate 结构化提示词
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "你是任务规划师..."),
            ("human", "请为以下任务制定计划:\n{input}")
        ])
        # LangChain 1.0 新特性: 管道操作符
        self.chain = self.prompt | self.llm
    
    def plan(self, input_str: str) -> Plan:
        """
        规划流程:
        1. 调用 LLM 进行任务分解
        2. 解析 JSON 响应
        3. 转换为 Plan 对象
        4. 错误降级处理
        """
        response = self.chain.invoke({"input": input_str})
        
        try:
            # 结构化输出解析
            plan_data = json.loads(response.content)
            steps = [Step(**step) for step in plan_data["steps"]]
            return Plan(steps=steps)
        except (json.JSONDecodeError, KeyError):
            # 降级策略: 单步骤计划
            return Plan(steps=[Step(id=1, description=input_str)])
```

#### 关键设计决策

| 决策点 | 选择 | 理由 |
|-------|------|------|
| 输出格式 | JSON | 结构化、易解析、类型安全 |
| 错误处理 | 降级到单步骤 | 保证系统可用性 |
| 提示词工程 | System + Human | 清晰的角色定义 + 动态输入 |

### 5.2 Executor（执行器）

#### 职责
- 执行单个步骤
- 管理工具调用
- 维护执行上下文

#### 实现要点

```python
class Executor:
    """
    执行器核心实现解析
    """
    
    def __init__(self, llm, tools: List[BaseTool]):
        self.llm = llm
        self.tools = tools
        
        # 关键: 使用 create_agent 创建执行Agent
        self.agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt="你是执行代理人..."
        )
    
    def execute_step(self, step_description: str, context: str = "") -> str:
        """
        执行流程:
        1. 构造包含上下文的输入
        2. 调用内部Agent决策
        3. 工具自动调用
        4. 结果提取和返回
        """
        input_message = f"步骤: {step_description}\n上下文: {context}"
        
        result = self.agent.invoke({
            "messages": [{"role": "user", "content": input_message}]
        })
        
        # 结果提取逻辑
        return self._extract_result(result)
```

#### 上下文传递机制

```
上下文累积过程
═══════════════

初始: context = ""

步骤1执行:
  输入: "搜索天气"
  结果: "北京 25°C"
  context = "步骤1结果: 北京 25°C"

步骤2执行:
  输入: "计算穿衣建议"
  上下文: "步骤1结果: 北京 25°C"
  结果: "建议穿短袖"
  context = "步骤1结果: 北京 25°C\n步骤2结果: 建议穿短袖"

步骤3执行:
  输入: "生成提醒"
  上下文: "步骤1结果: 北京 25°C\n步骤2结果: 建议穿短袖"
  结果: "今天北京暖和，穿短袖即可"
  
优势: 后续步骤可以基于前面所有步骤的结果进行推理
```

### 5.3 PlanAndExecuteAgent（协调器）

#### 职责
- 协调 Planner 和 Executor
- 管理执行流程
- 生成最终答案

#### 三阶段流程

```python
class PlanAndExecuteAgent:
    def run(self, input_str: str) -> Dict[str, Any]:
        # ═══════════════════════════════════════════════════════
        # Phase 1: Planning (规划)
        # ═══════════════════════════════════════════════════════
        plan = self.planner.plan(input_str)
        
        # ═══════════════════════════════════════════════════════
        # Phase 2: Execution (执行)
        # ═══════════════════════════════════════════════════════
        context = ""
        results = []
        
        for step in plan.steps:
            result = self.executor.execute_step(step.description, context)
            results.append(result)
            context += f"\n步骤结果: {result}"  # 关键: 上下文累积
        
        # ═══════════════════════════════════════════════════════
        # Phase 3: Summarization (总结)
        # ═══════════════════════════════════════════════════════
        final_answer = self._generate_final_answer(input_str, context)
        
        return {
            "input": input_str,
            "plan": plan,
            "intermediate_steps": results,
            "final_answer": final_answer
        }
```

---

## 六、工作流程详解

### 6.1 完整执行时序图

```
用户        PlanAndExecuteAgent    Planner    Executor    LLM    Tools
│                │                   │          │         │       │
│── run() ──────►│                   │          │         │       │
│                │                   │          │         │       │
│                │── plan() ────────►│          │         │       │
│                │                   │          │         │       │
│                │                   │─────────►│         │       │
│                │                   │  提示词   │         │       │
│                │                   │◄─────────│         │       │
│                │                   │          │         │       │
│                │◄── Plan ──────────│          │         │       │
│                │                   │          │         │       │
│                │──────────────────────────────►│         │       │
│                │         execute_step()        │         │       │
│                │                               │         │       │
│                │                               │────────►│       │
│                │                               │  决策   │       │
│                │                               │◄────────│       │
│                │                               │         │       │
│                │                               │────────────────►│
│                │                               │  工具调用       │
│                │                               │◄────────────────│
│                │                               │         │       │
│                │◄────────── 结果 ──────────────│         │       │
│                │                               │         │       │
│                │  (循环执行剩余步骤...)          │         │       │
│                │                               │         │       │
│                │────────────────────────────────────────►│       │
│                │              最终总结                    │       │
│                │◄────────────────────────────────────────│       │
│                │                                         │       │
│◄── 答案 ───────│                                         │       │
```

### 6.2 状态转换图

```
Plan-and-Execute 状态机
════════════════════════

                    ┌─────────────┐
         ┌─────────►│   初始化     │
         │          │  (Initial)  │
         │          └──────┬──────┘
         │                 │ 接收输入
         │                 ▼
         │          ┌─────────────┐
         │          │   规划中     │◄────────────────┐
         │          │ (Planning)  │                 │
         │          └──────┬──────┘                 │
         │                 │ 生成计划                │
         │                 ▼                        │
         │          ┌─────────────┐     重规划       │
         │    ┌────►│   执行中     │─────────────────┘
         │    │     │ (Executing) │
         │    │     └──────┬──────┘
         │    │            │ 步骤完成
         │    │            ▼
         │    │     ┌─────────────┐
         │    └─────┤  更多步骤?   │
         │          │ (Has More?) │
         │          └──────┬──────┘
         │                 │ 无更多步骤
         │                 ▼
         │          ┌─────────────┐
         │          │   总结中     │
         │          │(Summarizing)│
         │          └──────┬──────┘
         │                 │ 生成答案
         │                 ▼
         │          ┌─────────────┐
         └──────────┤   完成       │
                    │ (Completed) │
                    └─────────────┘
```

---

## 七、最佳实践与优化建议

### 7.1 提示词工程

#### Planner 提示词优化

```python
# 基础版本
system_prompt = "将任务分解为步骤"

# 优化版本
system_prompt = """
你是专业的任务规划师。将用户请求分解为可执行步骤。

规则:
1. 每个步骤必须是单一、明确的动作
2. 步骤之间要有逻辑依赖关系
3. 优先使用可用工具完成步骤
4. 输出必须是有效的JSON格式

可用工具:
- Search: 搜索实时信息
- Calculator: 数学计算

输出格式:
{
  "steps": [
    {"id": 1, "description": "具体动作描述"}
  ]
}
"""
```

### 7.2 错误处理策略

```python
class RobustExecutor(Executor):
    """增强版执行器，带重试机制"""
    
    def execute_step(self, step_description: str, context: str, 
                     max_retries: int = 3) -> str:
        for attempt in range(max_retries):
            try:
                result = super().execute_step(step_description, context)
                if "错误" not in result and "error" not in result.lower():
                    return result
            except Exception as e:
                if attempt == max_retries - 1:
                    return f"步骤执行失败({max_retries}次重试): {str(e)}"
                time.sleep(2 ** attempt)  # 指数退避
```

### 7.3 性能优化

| 优化点 | 策略 | 预期效果 |
|-------|------|---------|
| LLM调用 | 缓存计划结果 | 减少重复规划 |
| 并行执行 | 识别独立步骤并行执行 | 缩短总时间 |
| 上下文压缩 | 摘要历史结果 | 减少token消耗 |
| 工具选择 | 预过滤可用工具 | 降低决策复杂度 |

### 7.4 可观测性

```python
# 添加详细的日志和监控
import logging

logger = logging.getLogger("plan_and_execute")

class ObservablePlanAndExecuteAgent(PlanAndExecuteAgent):
    def run(self, input_str: str) -> Dict[str, Any]:
        logger.info(f"开始处理: {input_str[:50]}...")
        
        start_time = time.time()
        plan = self.planner.plan(input_str)
        logger.info(f"规划完成: {len(plan.steps)}个步骤")
        
        for i, step in enumerate(plan.steps):
            step_start = time.time()
            result = self.executor.execute_step(step.description, context)
            step_duration = time.time() - step_start
            logger.info(f"步骤{i+1}完成: 耗时{step_duration:.2f}s")
        
        total_duration = time.time() - start_time
        logger.info(f"总耗时: {total_duration:.2f}s")
```

---

## 八、总结与展望

### 8.1 核心要点回顾

```
Plan-and-Execute 框架核心
═══════════════════════════

1. 架构理念
   ├── 先规划，后执行
   ├── 关注点分离
   └── 显式计划，可解释性强

2. 核心组件
   ├── Planner: 任务分解专家
   ├── Executor: 步骤执行专家
   └── Coordinator: 流程协调者

3. 关键机制
   ├── 上下文传递: 步骤间信息共享
   ├── 错误降级: 保证系统可用性
   └── 结果汇总: 整合多步骤输出

4. LangChain 演进
   ├── 0.3: 实验性API，快速上手
   └── 1.0: 自定义实现，完全可控
```

### 8.2 适用场景

| 场景 | 适用性 | 说明 |
|-----|-------|------|
| 多步骤数据分析 | ⭐⭐⭐⭐⭐ | 清晰的处理流程 |
| 研究报告生成 | ⭐⭐⭐⭐⭐ | 结构化内容组织 |
| 复杂工具调用 | ⭐⭐⭐⭐⭐ | 明确的工具使用顺序 |
| 探索性任务 | ⭐⭐⭐ | ReAct可能更合适 |
| 实时对话 | ⭐⭐ | 计划开销较大 |

### 8.3 未来发展方向

```
Plan-and-Execute 演进路线
═══════════════════════════

当前实现
│
├─ 近期优化 ─────────────────────────────┐
│  • 动态计划调整（执行中修改计划）         │
│  • 并行步骤执行                         │
│  • 更智能的上下文压缩                   │
│                                         │
├─ 中期增强 ─────────────────────────────┤
│  • 人机协作（人工审核/修改计划）          │
│  • 计划模板库                          │
│  • 多Agent协作规划                     │
│                                         │
└─ 长期愿景 ─────────────────────────────┘
   • 自学习规划策略
   • 领域特定规划器
   • 与ReAct的混合架构
```

### 8.4 学习建议

1. **理解原理**：深入理解"规划-执行"分离的设计哲学
2. **动手实践**：从简单任务开始，逐步增加复杂度
3. **对比学习**：同时研究 ReAct 和 Plan-and-Execute 的差异
4. **关注演进**：跟踪 LangChain 的新特性和最佳实践

---

## 附录：代码文件说明

| 文件 | 说明 | 适用版本 |
|-----|------|---------|
| `01_plan_and_execute_langchain0.3.py` | 使用实验性API的实现 | LangChain 0.3 |
| `02_plan_and_execute_langchain1.0.py` | 使用自定义实现的入口 | LangChain 1.0 |
| `plan_and_execute_langchain1_0_self_define.py` | 完整的自定义实现 | LangChain 1.0 |

---

*文档生成时间: 2026年3月*
*基于 LangChain 0.3 和 1.0 版本*
