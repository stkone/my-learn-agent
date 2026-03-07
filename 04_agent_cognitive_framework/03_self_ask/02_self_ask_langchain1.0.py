"""
Self-Ask Agent - LangChain 1.0 版本实现
========================================

【Self-Ask 认知框架概述】
--------------------------
Self-Ask 是一种通过"自问自答"来解决复杂问题的 Agent 架构。

核心思想：
当面对复杂问题时，LLM 会先提出中间问题（Follow-up Questions），
通过回答这些中间问题来逐步逼近最终答案。

典型流程：
用户问题 → 判断是否需要追问 → 提出中间问题 → 搜索答案 → 
继续追问或给出最终答案

【与 LangChain 0.3 的关键差异】
--------------------------------
┌─────────────────────┬──────────────────────────┬──────────────────────────┐
│      特性           │    LangChain 0.3         │     LangChain 1.0        │
├─────────────────────┼──────────────────────────┼──────────────────────────┤
│ Agent创建方式       │ create_self_ask_with_    │ create_agent()           │
│                     │ search_agent() +         │ 通用Agent创建函数        │
│                     │ AgentExecutor            │                          │
├─────────────────────┼──────────────────────────┼──────────────────────────┤
│ 提示词管理          │ PromptTemplate +         │ system_prompt 参数       │
│                     │ agent_scratchpad         │ 直接传入                 │
├─────────────────────┼──────────────────────────┼──────────────────────────┤
│ 状态管理            │ AgentExecutor 内部维护   │ 隐式管理，通过 messages  │
│                     │ intermediate_steps       │ 列表传递上下文           │
├─────────────────────┼──────────────────────────┼──────────────────────────┤
│ 调用方式            │ invoke({"input": ...})   │ invoke({"messages": []}) │
├─────────────────────┼──────────────────────────┼──────────────────────────┤
│ 调试模式            │ langchain.debug = True   │ debug=True 参数          │
└─────────────────────┴──────────────────────────┴──────────────────────────┘

【架构变化深度解析】
--------------------

LangChain 0.3 的 Self-Ask 实现：
- 使用专门的 create_self_ask_with_search_agent 函数
- 依赖 AgentExecutor 管理执行循环
- 通过 agent_scratchpad 模板变量管理中间状态
- 需要显式处理 prompt 模板中的 {input} 和 {agent_scratchpad}

LangChain 1.0 的 Self-Ask 实现：
- 使用通用的 create_agent 函数，通过 system_prompt 注入 Self-Ask 行为
- 内部自动管理执行循环
- 通过 messages 列表隐式维护对话状态
- 不再需要显式的 scratchpad 模板变量

这种变化反映了 LangChain 1.0 的设计哲学：
1. 简化 API 表面，统一 Agent 创建方式
2. 将模式特定的逻辑（如 Self-Ask）转移到提示词工程
3. 更强的灵活性，但要求开发者更深入理解提示词设计

【提示词工程的核心作用】
--------------------------
在 LangChain 1.0 中，Self-Ask 的行为完全由 system_prompt 控制：

1. 示例驱动 (Few-shot Learning)
   通过提供多个完整的问答示例，教会 LLM Self-Ask 的输出格式

2. 格式约束
   严格的格式要求确保输出可被正确解析：
   - "Are follow up questions needed here: Yes/No"
   - "Follow up: [问题]"
   - "Intermediate answer: [答案]"
   - "So the final answer is: [最终答案]"

3. 工具使用引导
   提示词中的 "For questions you don't know, you can use tools..."
   引导 LLM 在需要时调用搜索工具

【执行流程详解】
----------------

用户提问: "Are both the directors of Jaws and Casino Royale from the same country?"
│
▼
┌─────────────────────────────────────────────────────────────────────┐
│ Step 1: LLM 分析                                                    │
│ 输出: "Are follow up questions needed here: Yes"                    │
│       "Follow up: Who directed Jaws?"                               │
└─────────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────────┐
│ Step 2: 工具调用 (自动)                                              │
│ TavilySearch 执行搜索 "Who directed Jaws?"                          │
│ 返回: "Steven Spielberg"                                            │
└─────────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────────┐
│ Step 3: LLM 继续分析                                                │
│ 输出: "Intermediate answer: Steven Spielberg"                       │
│       "Follow up: Where is Steven Spielberg from?"                  │
└─────────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────────┐
│ Step 4: 工具调用 (自动)                                              │
│ TavilySearch 执行搜索                                               │
│ 返回: "United States"                                               │
└─────────────────────────────────────────────────────────────────────┘
│
▼
(继续追问 Casino Royale 的导演信息...)
│
▼
┌─────────────────────────────────────────────────────────────────────┐
│ Final Step: 综合判断                                                │
│ 输出: "So the final answer is: No"                                  │
│ (斯皮尔伯格来自美国，马丁·坎贝尔来自新西兰)                          │
└─────────────────────────────────────────────────────────────────────┘
"""

# =============================================================================
# 第一部分: 环境配置与依赖导入
# =============================================================================

import os

# LangChain 1.0 核心导入
# create_agent 是 LangChain 1.0 引入的统一 Agent 创建函数
# 取代了 0.3 版本中各种特定的 create_xxx_agent 函数
from langchain.agents import create_agent

# TavilySearch 是 Tavily 搜索引擎的 LangChain 封装
# 提供高质量的搜索结果，常用于 Self-Ask 的中间答案获取
from langchain_tavily import TavilySearch

from dotenv import load_dotenv

# 导入自定义模型配置
# get_lc_o_ali_model_client: 获取阿里通义千问模型客户端
# ALI_TONGYI_MAX_MODEL, ALI_TONGYI_DEEPSEEK_V3: 模型常量（本文件未使用）
from common_agent.models import get_lc_o_ali_model_client, ALI_TONGYI_MAX_MODEL, ALI_TONGYI_DEEPSEEK_V3

# 加载环境变量（包含 API 密钥等敏感配置）
load_dotenv()

# 初始化大语言模型
# 使用通义千问作为推理引擎
llm = get_lc_o_ali_model_client()

# =============================================================================
# 第二部分: Self-Ask 系统提示词设计
# =============================================================================

# 自定义系统提示词，完全定义 Self-Ask 的行为模式
# 这是 LangChain 1.0 实现 Self-Ask 的核心：通过提示词工程替代专用 Agent 类

system_prompt = '''
Answer the following question. When needed, you can ask follow-up questions and answer them to reach the final answer. Always use English format for follow-up questions and answers:

Examples:
Question: Who lived longer, Muhammad Ali or Alan Turing?
Are follow up questions needed here: Yes.
Follow up: How old was Muhammad Ali when he died?
Intermediate answer: Muhammad Ali was 74 years old when he died.
Follow up: How old was Alan Turing when he died?
Intermediate answer: Alan Turing was 41 years old when he died.
So the final answer is: Muhammad Ali

Question: When was the founder of craigslist born?
Are follow up questions needed here: Yes.
Follow up: Who founded craigslist?
Intermediate answer: Craigslist was founded by Craig Newmark.
Follow up: When was Craig Newmark born?
Intermediate answer: Craig Newmark was born on December 6, 1952.
So the final answer is: December 6, 1952

Question: Who was George Washington's paternal grandfather?
Are follow up questions needed here: Yes.
Follow up: Who was George Washington's father?
Intermediate answer: George Washington's father was Augustine Washington.
Follow up: Who was Augustine Washington's father?
Intermediate answer: Augustine Washington's father was Lawrence Washington.
So the final answer is: Lawrence Washington

IMPORTANT: 
1. ONLY use the exact format shown above
2. DO NOT include any explanations or extra text
3. DO NOT use markdown formatting like **bold**
4. ONLY output in the specified format
5. End your response with "So the final answer is: [answer]"
6. For questions you don't know, you can use tools to get answers to them.
'''

# 【提示词设计深度解析】
#
# 1. Few-shot 示例的作用
#    通过三个完整的问答示例，向 LLM 展示 Self-Ask 的标准流程：
#    - 示例1: 比较类问题（谁活得更久）
#    - 示例2: 链式推理问题（创始人出生日期）
#    - 示例3: 关系追溯问题（曾祖父是谁）
#
# 2. 格式约束的重要性
#    LangChain 1.0 的 create_agent 依赖 LLM 输出特定格式来识别工具调用
#    "Follow up:" 前缀触发工具搜索
#    "Intermediate answer:" 标记中间答案
#    "So the final answer is:" 标记流程结束
#
# 3. 与 LangChain 0.3 的对比
#    0.3 版本使用正则表达式解析输出，在 self_ask.py 中硬编码了格式要求
#    1.0 版本完全依赖提示词工程，更灵活但需要更精确的提示词设计

# =============================================================================
# 第三部分: 工具配置
# =============================================================================

# 创建 Tavily 搜索工具
# 在 Self-Ask 中，这个工具用于回答中间问题（Follow-up Questions）

tools = [
    TavilySearch(
        max_results=1,              # 限制返回结果数量，减少干扰
        include_raw_content=True,   # 包含原始内容，提供更完整的上下文
        name="Intermediate Answer", # 工具名称，与 Self-Ask 格式对应
        tavily_api_key=os.getenv("TAVILY_API_KEY")  # 从环境变量读取 API 密钥
    )
]

# 【工具命名策略】
# name="Intermediate Answer" 与提示词中的 "Intermediate answer:" 格式呼应
# 帮助 LLM 理解该工具的用途是获取中间答案

# =============================================================================
# 第四部分: Agent 创建与配置
# =============================================================================

# 使用 LangChain 1.0 的 create_agent 创建 Self-Ask Agent
# 这是与 0.3 版本最核心的差异点

agent = create_agent(
    model=llm,              # 大语言模型实例
    tools=tools,            # 可用工具列表
    system_prompt=system_prompt,  # 系统提示词，定义 Self-Ask 行为
    debug=True              # 启用调试模式，输出详细执行日志
)

# 【create_agent 深度解析】
#
# 函数签名对比：
# ─────────────────────────────────────────────────────────────────────────────
# LangChain 0.3:
#   create_self_ask_with_search_agent(
#       llm,                    # 语言模型
#       tools,                  # 工具列表
#       prompt,                 # PromptTemplate 对象
#       **kwargs
#   )
#
# LangChain 1.0:
#   create_agent(
#       model,                  # 语言模型（参数名变化）
#       tools,                  # 工具列表
#       system_prompt=None,     # 系统提示词字符串
#       debug=False,            # 调试开关
#       **kwargs
#   )
# ─────────────────────────────────────────────────────────────────────────────
#
# 关键差异：
# 1. 参数名变化: llm → model
# 2. 提示词方式: PromptTemplate → system_prompt 字符串
# 3. 不再需要显式的 agent_scratchpad 管理
# 4. 内置调试支持，无需全局 langchain.debug = True

# =============================================================================
# 第五部分: Agent 执行
# =============================================================================

# 调用 Agent 处理问题
# LangChain 1.0 使用 messages 格式传递输入

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "Are both the directors of Jaws and Casino Royale from the same country?"}
    ]
})

# 【调用方式对比】
#
# LangChain 0.3:
#   agent_executor.invoke({"input": "问题内容"})
#
# LangChain 1.0:
#   agent.invoke({
#       "messages": [
#           {"role": "user", "content": "问题内容"}
#       ]
#   })
#
# 变化原因：
# LangChain 1.0 统一了消息格式，与 OpenAI API 等标准对齐
# 支持多轮对话历史，更灵活地管理上下文

# =============================================================================
# 第六部分: 结果提取与输出
# =============================================================================

# 从结果中提取最终答案
# result 是一个字典，包含完整的对话历史

print(result['messages'][-1].content)

# 【结果结构解析】
#
# result 字典结构：
# {
#     "messages": [
#         {"role": "user", "content": "原始问题"},
#         {"role": "assistant", "content": "LLM 输出 1..."},
#         {"role": "tool", "content": "工具返回 1..."},
#         {"role": "assistant", "content": "LLM 输出 2..."},
#         ...
#         {"role": "assistant", "content": "最终答案"}  # ← 取最后一个
#     ]
# }
#
# 与 LangChain 0.3 的对比：
# 0.3 返回: {"input": "...", "output": "...", "intermediate_steps": [...]}
# 1.0 返回: {"messages": [...]}
#
# 1.0 版本将中间步骤也作为消息存储，更统一但需要从 messages 列表中提取
