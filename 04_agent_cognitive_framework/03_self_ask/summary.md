# Self-Ask 智能体认知框架深度解析

## 目录

1. [框架概述](#一框架概述)
2. [Self-Ask 核心原理](#二self-ask-核心原理)
3. [LangChain 0.3 vs 1.0 架构对比](#三langchain-03-vs-10-架构对比)
4. [实现差异深度分析](#四实现差异深度分析)
5. [代码实现对比](#五代码实现对比)
6. [设计哲学演变](#六设计哲学演变)
7. [最佳实践与迁移指南](#七最佳实践与迁移指南)
8. [总结与展望](#八总结与展望)

---

## 一、框架概述

### 1.1 什么是 Self-Ask？

**Self-Ask（自问自答）** 是一种通过迭代提问来解决复杂问题的 Agent 认知架构。其核心思想是：当面对复杂问题时，LLM 主动提出中间问题（Follow-up Questions），通过回答这些问题来逐步逼近最终答案。

```
Self-Ask 执行流程
═══════════════════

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

### 1.2 Self-Ask 的核心价值

| 价值点 | 说明 |
|-------|------|
| **可解释性** | 每个推理步骤清晰可见，便于理解和调试 |
| **准确性** | 通过分解复杂问题，降低单次推理的认知负荷 |
| **可追溯性** | 完整的追问链，可追溯答案来源 |
| **工具协同** | 明确何时需要调用外部工具获取信息 |

### 1.3 适用场景

- **多跳推理问题**：需要多个事实才能回答的问题
- **比较类问题**：涉及多个对象的属性对比
- **关系追溯问题**：需要追溯实体间的关系链
- **事实验证问题**：需要验证多个前提条件

---

## 二、Self-Ask 核心原理

### 2.1 认知科学基础

Self-Ask 的设计灵感来源于人类的问题解决策略——**自我解释（Self-Explanation）**：

```
人类认知模型
═══════════════

复杂问题
    │
    ├──► 分解为子问题1 ──► 搜索/推理 ──► 子答案1
    │
    ├──► 分解为子问题2 ──► 搜索/推理 ──► 子答案2
    │
    └──► 综合子答案 ──► 最终答案

Self-Ask 模拟了这一过程，通过显式的 "Follow up" 和 "Intermediate answer" 格式
将内部推理过程外部化。
```

### 2.2 提示词工程核心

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
├─────────────────────────────────────────────────────────────┤
│ 用户问题占位符                                                │
│ "Question: {input}"                                         │
│ "Are follow up questions needed here: {agent_scratchpad}"   │
└─────────────────────────────────────────────────────────────┘
```

### 2.3 输出格式解析

Self-Ask 要求 LLM 严格遵循特定的输出格式：

| 输出标记 | 含义 | 触发行为 |
|---------|------|---------|
| `Are follow up questions needed here: Yes` | 需要继续追问 | 解析下一个 Follow up |
| `Follow up: [问题]` | 提出中间问题 | 调用搜索工具 |
| `Intermediate answer: [答案]` | 记录中间答案 | 追加到 scratchpad |
| `So the final answer is: [答案]` | 给出最终答案 | 结束执行 |

---

## 三、LangChain 0.3 vs 1.0 架构对比

### 3.1 整体架构差异

```
LangChain 0.3 架构
════════════════════

┌─────────────────────────────────────────────────────────────────┐
│                     AgentExecutor                               │
│                    (执行循环管理器)                               │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  1. 接收输入: {"input": "..."}                           │   │
│  │  2. 调用 Agent 获取下一步动作                             │   │
│  │  3. 如果是工具调用: 执行工具 → 更新 scratchpad           │   │
│  │  4. 如果是最终答案: 返回结果                              │   │
│  │  5. 循环直到获得最终答案                                  │   │
│  └─────────────────────────────────────────────────────────┘   │
│                              │                                  │
│                              ▼                                  │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  SelfAskWithSearchAgent                                  │   │
│  │  (专用Agent类)                                           │   │
│  │  • 硬编码的输出解析逻辑                                   │   │
│  │  • 正则表达式匹配 Follow up / Intermediate answer        │   │
│  │  • 维护 intermediate_steps 列表                          │   │
│  └─────────────────────────────────────────────────────────┘   │
│                              │                                  │
│                              ▼                                  │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  PromptTemplate                                          │   │
│  │  模板变量: {input}, {agent_scratchpad}                   │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘


LangChain 1.0 架构
════════════════════

┌─────────────────────────────────────────────────────────────────┐
│                     create_agent()                              │
│                    (统一Agent创建函数)                           │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  1. 接收输入: {"messages": [...]}                        │   │
│  │  2. LLM 根据 system_prompt 决定下一步                    │   │
│  │  3. 如果需工具: 自动调用 → 结果加入 messages             │   │
│  │  4. 继续对话直到获得最终答案                              │   │
│  │  5. 返回完整 messages 列表                               │   │
│  └─────────────────────────────────────────────────────────┘   │
│                              │                                  │
│                              ▼                                  │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  system_prompt                                           │   │
│  │  • 包含完整的 Self-Ask 行为定义                           │   │
│  │  • Few-shot 示例直接嵌入提示词                            │   │
│  │  • 格式约束通过提示词工程实现                              │   │
│  │  • 无 {agent_scratchpad} 模板变量                         │   │
│  └─────────────────────────────────────────────────────────┘   │
│                              │                                  │
│                              ▼                                  │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  messages: List[Dict]                                    │   │
│  │  统一的消息格式，自动维护对话历史                          │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 核心差异对比表

| 维度 | LangChain 0.3 | LangChain 1.0 |
|-----|---------------|---------------|
| **Agent创建** | `create_self_ask_with_search_agent()` + `AgentExecutor` | `create_agent()` |
| **专用性** | 专用 Self-Ask Agent 类 | 通用 Agent，行为由提示词控制 |
| **状态管理** | `intermediate_steps` 列表 | `messages` 列表 |
| **提示词** | `PromptTemplate` + `{agent_scratchpad}` | `system_prompt` 字符串 |
| **输出解析** | 框架硬编码正则解析 | LLM 按提示词格式输出 |
| **调试** | `langchain.debug = True` | `debug=True` 参数 |
| **调用方式** | `invoke({"input": "..."})` | `invoke({"messages": [...]})` |
| **结果结构** | `{"input", "output", "intermediate_steps"}` | `{"messages": [...]}` |

---

## 四、实现差异深度分析

### 4.1 Agent 创建机制

#### LangChain 0.3：专用工厂函数

```python
# 0.3 使用专门的 Self-Ask Agent 工厂函数
from langchain.agents import create_self_ask_with_search_agent, AgentExecutor

# 创建专用 Agent
agent = create_self_ask_with_search_agent(llm, tools, prompt)

# 需要显式包装到 AgentExecutor
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True,
    handle_parsing_errors=True
)
```

**设计特点**：
- `create_self_ask_with_search_agent` 内部硬编码了 Self-Ask 的输出解析逻辑
- 使用正则表达式匹配 `Follow up:` 和 `Intermediate answer:`
- `AgentExecutor` 负责管理执行循环和工具调用

#### LangChain 1.0：通用创建函数

```python
# 1.0 使用统一的 Agent 创建函数
from langchain.agents import create_agent

# 通过 system_prompt 注入 Self-Ask 行为
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,  # 包含完整的 Self-Ask 指令
    debug=True
)
```

**设计特点**：
- `create_agent` 是通用函数，不特定于任何 Agent 类型
- Self-Ask 行为完全由 `system_prompt` 定义
- 内部自动管理执行循环，无需 `AgentExecutor`

### 4.2 状态管理机制

#### LangChain 0.3：显式 Scratchpad

```python
# 0.3 使用模板变量 {agent_scratchpad} 管理中间状态
template = '''
Question: {input}
Are follow up questions needed here: {agent_scratchpad}
'''

# scratchpad 格式：
# Follow up: Who directed Jaws?
# Intermediate answer: Steven Spielberg
# Follow up: Where is Steven Spielberg from?
# Intermediate answer: United States
```

**工作机制**：
- `agent_scratchpad` 是 `PromptTemplate` 的模板变量
- `AgentExecutor` 自动维护并填充该变量
- 每次迭代将新的 `Follow up` 和 `Intermediate answer` 追加到 scratchpad

#### LangChain 1.0：隐式 Messages

```python
# 1.0 使用 messages 列表隐式管理状态
result = agent.invoke({
    "messages": [
        {"role": "user", "content": "问题"},
        {"role": "assistant", "content": "思考..."},
        {"role": "tool", "content": "工具结果"},
        # ... 自动追加
    ]
})
```

**工作机制**：
- 无需显式模板变量
- 每次 LLM 输出和工具调用自动追加到 `messages`
- LLM 从完整对话历史中获取上下文

### 4.3 提示词工程对比

#### LangChain 0.3：模板驱动

```python
from langchain_core.prompts import PromptTemplate

template = '''
Answer the following question...

Examples:
Question: Who lived longer...
Are follow up questions needed here: Yes.
Follow up: How old was Muhammad Ali when he died?
Intermediate answer: Muhammad Ali was 74 years old when he died.
...

Question: {input}
Are follow up questions needed here: {agent_scratchpad}'''

prompt = PromptTemplate.from_template(template)
```

**特点**：
- 使用 `PromptTemplate` 类
- 必须包含 `{input}` 和 `{agent_scratchpad}` 占位符
- 框架负责填充模板变量

#### LangChain 1.0：系统提示词驱动

```python
system_prompt = '''
Answer the following question...

Examples:
Question: Who lived longer...
Are follow up questions needed here: Yes.
Follow up: How old was Muhammad Ali when he died?
...

IMPORTANT: 
1. ONLY use the exact format shown above
2. DO NOT include any explanations or extra text
...
'''

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt
)
```

**特点**：
- 纯字符串形式的系统提示词
- 无模板变量，更简洁
- 依赖 LLM 遵循提示词中的格式约束

### 4.4 执行与调用方式

#### LangChain 0.3

```python
# 调用方式
result = agent_executor.invoke({"input": "问题内容"})

# 返回结构
{
    "input": "问题内容",
    "output": "最终答案",
    "intermediate_steps": [
        (tool, tool_output),  # 工具调用记录
        ...
    ]
}
```

#### LangChain 1.0

```python
# 调用方式
result = agent.invoke({
    "messages": [
        {"role": "user", "content": "问题内容"}
    ]
})

# 返回结构
{
    "messages": [
        {"role": "user", "content": "问题"},
        {"role": "assistant", "content": "思考..."},
        {"role": "tool", "content": "工具结果"},
        {"role": "assistant", "content": "最终答案"}
    ]
}
```

---

## 五、代码实现对比

### 5.1 完整代码对比

#### LangChain 0.3 完整实现

```python
import os
import langchain
from dotenv import load_dotenv
from langchain_classic.agents import create_self_ask_with_search_agent, AgentExecutor
from langchain_tavily import TavilySearch
from langchain_core.prompts import PromptTemplate
from common_agent.models import get_lc_o_ali_model_client

load_dotenv()
langchain.debug = True

llm = get_lc_o_ali_model_client()

# PromptTemplate 定义
template = '''
Answer the following question...

Examples:
...

Question: {input}
Are follow up questions needed here: {agent_scratchpad}'''
prompt = PromptTemplate.from_template(template)

# 工具定义
tools = [TavilySearch(
    max_results=1, 
    include_raw_content=True,
    name="Intermediate Answer",
    tavily_api_key=os.getenv("TAVILY_API_KEY")
)]

# Agent 创建（专用函数）
agent = create_self_ask_with_search_agent(llm, tools, prompt)

# 需要 AgentExecutor 包装
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True,
    handle_parsing_errors=True
)

# 调用
result = agent_executor.invoke({
    "input": "Are both the directors of Jaws and Casino Royale from the same country?"
})
print(result)
```

#### LangChain 1.0 完整实现

```python
import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from common_agent.models import get_lc_o_ali_model_client

load_dotenv()

llm = get_lc_o_ali_model_client()

# system_prompt 定义（纯字符串）
system_prompt = '''
Answer the following question...

Examples:
...

IMPORTANT: 
1. ONLY use the exact format shown above
2. ...
'''

# 工具定义
tools = [TavilySearch(
    max_results=1, 
    include_raw_content=True,
    name="Intermediate Answer",
    tavily_api_key=os.getenv("TAVILY_API_KEY")
)]

# Agent 创建（通用函数）
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    debug=True
)

# 调用（messages 格式）
result = agent.invoke({
    "messages": [
        {"role": "user", "content": "Are both the directors of Jaws and Casino Royale from the same country?"}
    ]
})

# 提取最终答案
print(result['messages'][-1].content)
```

### 5.2 关键差异点总结

```
代码行数对比
═══════════════

LangChain 0.3:
  - 导入: 5 行
  - 提示词模板: 38 行
  - Agent 创建: 3 行
  - AgentExecutor: 6 行
  - 调用: 3 行
  - 总计: ~55 行

LangChain 1.0:
  - 导入: 4 行
  - 系统提示词: 35 行
  - Agent 创建: 5 行
  - 调用: 6 行
  - 总计: ~50 行

结论: 代码量相近，但架构更清晰
```

---

## 六、设计哲学演变

### 6.1 LangChain 0.3 的设计哲学

**"约定优于配置"（Convention over Configuration）**

```
核心思想:
───────────
• 为常见模式提供专用实现
• 框架负责大部分决策
• 开发者只需填充模板

优势:
───────
✓ 快速上手，低学习成本
✓ 内置最佳实践
✓ 一致的输出解析

劣势:
───────
✗ 灵活性受限
✗ 黑盒逻辑难以调试
✗ 扩展需要深入框架源码
```

### 6.2 LangChain 1.0 的设计哲学

**"显式优于隐式"（Explicit over Implicit）**

```
核心思想:
───────────
• 通用接口，行为由提示词控制
• 开发者拥有完全控制权
• 框架只提供基础编排能力

优势:
───────
✓ 完全可控，透明度高
✓ 易于调试和优化
✓ 高度可扩展
✓ 与 LLM 能力演进同步

劣势:
───────
✗ 需要更深入的理解
✗ 提示词工程要求更高
✗ 容易出错，需要更多测试
```

### 6.3 演变趋势分析

```
LangChain 演进路线
════════════════════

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

---

## 七、最佳实践与迁移指南

### 7.1 LangChain 0.3 最佳实践

```python
# 1. 始终使用 handle_parsing_errors
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True  # 防止解析错误导致崩溃
)

# 2. 启用调试模式查看详细日志
langchain.debug = True

# 3. 使用英文格式（框架硬编码要求）
# 即使问题是中文，Self-Ask 的中间格式也必须是英文
```

### 7.2 LangChain 1.0 最佳实践

```python
# 1. 在 system_prompt 中提供充分的 few-shot 示例
system_prompt = '''
Examples:
# 至少提供 3 个完整示例
...

IMPORTANT:
# 明确的格式约束
1. ONLY use the exact format shown above
2. DO NOT include any explanations
...
'''

# 2. 使用 debug=True 进行开发调试
agent = create_agent(..., debug=True)

# 3. 正确处理 messages 格式的结果
result = agent.invoke({"messages": [...]})
final_answer = result['messages'][-1].content

# 4. 工具命名与提示词格式呼应
tools = [TavilySearch(name="Intermediate Answer", ...)]
# 提示词中使用 "Intermediate answer:" 格式
```

### 7.3 迁移指南

#### 步骤 1: 更新导入

```python
# Before (0.3)
from langchain_classic.agents import create_self_ask_with_search_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate

# After (1.0)
from langchain.agents import create_agent
```

#### 步骤 2: 转换提示词

```python
# Before (0.3)
template = '''
Question: {input}
Are follow up questions needed here: {agent_scratchpad}'''
prompt = PromptTemplate.from_template(template)

# After (1.0)
system_prompt = '''
Examples:
...

IMPORTANT:
...
'''
# 移除 {input} 和 {agent_scratchpad} 占位符
```

#### 步骤 3: 更新 Agent 创建

```python
# Before (0.3)
agent = create_self_ask_with_search_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# After (1.0)
agent = create_agent(
    model=llm,  # 注意参数名变化: llm → model
    tools=tools,
    system_prompt=system_prompt,
    debug=True
)
```

#### 步骤 4: 更新调用方式

```python
# Before (0.3)
result = agent_executor.invoke({"input": "问题"})
print(result["output"])

# After (1.0)
result = agent.invoke({
    "messages": [{"role": "user", "content": "问题"}]
})
print(result['messages'][-1].content)
```

### 7.4 常见问题与解决方案

| 问题 | 原因 | 解决方案 |
|-----|------|---------|
| LLM 不遵循格式 | 提示词不够明确 | 增加更多 few-shot 示例和格式约束 |
| 工具不被调用 | 工具名称与提示词不匹配 | 确保 `name="Intermediate Answer"` 与提示词一致 |
| 结果解析错误 | 返回结构变化 | 使用 `result['messages'][-1].content` 提取答案 |
| 无限循环 | 缺乏停止条件 | 确保提示词包含明确的终止格式 |

---

## 八、总结与展望

### 8.1 核心要点回顾

```
Self-Ask 框架核心
═══════════════════

1. 认知模式
   ├── 自问自答的迭代推理
   ├── 复杂问题分解为子问题
   └── 通过工具获取中间答案

2. LangChain 实现演变
   ├── 0.3: 专用类 + 模板变量
   └── 1.0: 通用函数 + 提示词工程

3. 关键差异
   ├── Agent 创建: 专用 → 通用
   ├── 状态管理: scratchpad → messages
   ├── 提示词: 模板 → system_prompt
   └── 调用: input → messages

4. 设计哲学
   ├── 0.3: 约定优于配置
   └── 1.0: 显式优于隐式
```

### 8.2 选择建议

| 场景 | 推荐版本 | 理由 |
|-----|---------|------|
| 快速原型开发 | 0.3 | 内置实现，快速上手 |
| 生产环境 | 1.0 | 更可控，易于维护 |
| 深度定制 | 1.0 | 完全透明，灵活扩展 |
| 学习理解 | 1.0 | 理解底层机制 |

### 8.3 未来发展趋势

```
Self-Ask 演进方向
═══════════════════

当前
│
├─ 近期优化 ─────────────────────────────┐
│  • 更智能的子问题生成                    │
│  • 并行子问题执行                       │
│  • 动态调整追问策略                      │
│                                         │
├─ 中期增强 ─────────────────────────────┤
│  • 与 ReAct 混合架构                    │
│  • 多 Agent 协作 Self-Ask               │
│  • 自评估和自纠错                        │
│                                         │
└─ 长期愿景 ─────────────────────────────┘
   • 完全自主的推理策略学习
   • 领域特定的 Self-Ask 优化
   • 与人类协作的交互式追问
```

### 8.4 学习路径建议

1. **理解原理**：深入理解 Self-Ask 的认知科学基础
2. **掌握提示词**：练习设计有效的 few-shot 示例
3. **对比实践**：同时实现两个版本，对比差异
4. **跟踪演进**：关注 LangChain 的新特性和最佳实践

---

## 附录：文件说明

| 文件 | 说明 | 适用版本 |
|-----|------|---------|
| `01_self_ask_langchain0.3.py` | 使用专用 Self-Ask Agent 类 | LangChain 0.3 |
| `02_self_ask_langchain1.0.py` | 使用通用 create_agent 函数 | LangChain 1.0 |

---

*文档生成时间: 2026年3月*
*基于 LangChain 0.3 和 1.0 版本*
