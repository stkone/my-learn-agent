"""
LangChain 0.3 版本 - 带记忆功能的 Agent 示例

本文件演示如何在 Agent 中集成对话记忆（Memory），实现多轮对话上下文保持。

核心概念：
- ConversationBufferMemory: 对话缓冲区记忆，保存完整对话历史
- memory_key: 在 prompt 中引用记忆的占位符名称
- return_messages=True: 以消息对象列表形式返回，而非字符串

架构理解：
┌─────────────────────────────────────────────────────────────────┐
│                        AgentExecutor                            │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────┐ │
│  │    Memory   │───▶│   Prompt    │───▶│  LLM + Tools        │ │
│  │  (上下文)    │    │  (模板组装)  │    │  (推理+执行)         │ │
│  └─────────────┘    └─────────────┘    └─────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘

工作流程：
1. 用户输入 → 2. Memory 加载历史 → 3. Prompt 组装（历史+输入+scratchpad）
→ 4. LLM 推理 → 5. 工具执行 → 6. 结果保存到 Memory → 7. 返回给用户
"""

# ============================================
# 1. 导入核心模块
# ============================================
# langchain.memory: 记忆组件模块
#   - ConversationBufferMemory: 最简单的记忆实现，直接保存所有对话消息
#     特点：保留完整上下文，但长对话会超出 token 限制
#     替代方案：
#       - ConversationBufferWindowMemory: 只保留最近 N 轮
#       - ConversationSummaryMemory: 自动总结历史
#       - VectorStoreRetrieverMemory: 基于向量检索相关历史
from langchain.memory import ConversationBufferMemory

# langchain_community.tools: 社区提供的工具集合
#   - TavilySearchResults: Tavily 搜索引擎，专为 AI Agent 优化的搜索工具
#     特点：返回结构化结果，比传统搜索更适合 LLM 消费
from langchain_community.tools import TavilySearchResults

# langchain.agents: Agent 核心组件
#   - AgentExecutor: Agent 执行器，协调 LLM、工具、记忆的交互
#   - create_tool_calling_agent: 创建支持 function calling 的 Agent
#   - tool: 装饰器，将函数注册为 Agent 可调用的工具
from langchain.agents import AgentExecutor, create_tool_calling_agent, tool

# langchain_core.prompts: 提示词模板
#   - ChatPromptTemplate: 多轮对话提示词模板，支持 system/human/ai/placeholder
from langchain_core.prompts import ChatPromptTemplate

# 导入自定义模型客户端（阿里通义千问）
from common_agent.models import get_lc_o_ali_model_client


# ============================================
# 2. 初始化语言模型
# ============================================
# 获取阿里通义千问模型客户端
# 使用 OpenAI 兼容接口，底层为 qwen-max 或 qwen-plus
llm = get_lc_o_ali_model_client()


# ============================================
# 3. 定义工具集
# ============================================
# @tool 装饰器深度解析：
# 作用：将普通 Python 函数转换为 LangChain BaseTool 对象
# 转换过程：
#   1. 解析函数签名，生成 tool.name（函数名）
#   2. 解析 docstring，生成 tool.description（工具描述）
#   3. 解析类型注解，生成 tool.args_schema（参数 JSON Schema）
#   4. 包装函数调用，添加错误处理和日志
#
# LLM 如何选择工具？
# - 系统会将所有工具的 name + description 放入 prompt
# - LLM 根据用户输入和工具描述，决定调用哪个工具
# - 通过 function calling 机制输出结构化调用请求

@tool
def magic_function(input: int) -> int:
    """
    模拟工具函数：将输入整数加 2。
    
    【重要】docstring 是 LLM 判断工具用途的唯一依据！
    编写原则：
    - 第一行：简洁描述工具功能
    - Args: 说明每个参数的用途和类型
    - Returns: 说明返回值
    
    Args:
        input: 输入的整数数值
        
    Returns:
        输入值加 2 后的结果
    """
    return input + 2


# 工具列表：Agent 可访问的所有工具
# 注意：工具越多，LLM 选择正确工具的难度越大
# 建议：为工具起描述性强的名字，docstring 要清晰
tools = [magic_function]

# 打印工具信息，便于调试
# 每个工具对象包含：name, description, args_schema 等属性
print("已注册工具列表：", tools)
for t in tools:
    print(f"  - {t.name}: {t.description}")


# ============================================
# 4. 配置记忆组件（Memory）
# ============================================
# ConversationBufferMemory 深度解析：
#
# 作用机制：
#   在 AgentExecutor 内部，每次调用会自动：
#   1. load_memory_variables(): 读取历史，注入 prompt
#   2. save_context(): 将当前轮次的输入/输出保存到记忆
#
# 参数说明：
#   - memory_key="chat_history": 
#     在 prompt 模板中通过 {chat_history} 引用
#     名称可自定义，但必须与 prompt 中的 placeholder 一致
#
#   - return_messages=True:
#     True:  返回 List[BaseMessage] 对象（推荐，与 ChatPromptTemplate 配合）
#     False: 返回字符串（用于非聊天场景）
#
# 存储位置：
#   - 默认：内存存储（程序结束即丢失）
#   - 可扩展：Redis、数据库、文件等持久化存储

memory = ConversationBufferMemory(
    memory_key="chat_history",  # prompt 模板中引用的 key
    return_messages=True        # 返回消息对象列表，适配 ChatPromptTemplate
)


# ============================================
# 5. 构建提示词模板（含记忆占位符）
# ============================================
# Prompt 结构解析：
#
# ["system"]              - 系统指令，定义 AI 角色和能力
# ["placeholder", "{chat_history}"] - 记忆占位符，会被替换为历史对话
# ["human", "{input}"]    - 用户当前输入
# ["placeholder", "{agent_scratchpad}"] - Agent 思考过程占位符（工具调用链）
#
# 执行时渲染顺序：
#   1. 系统消息（固定）
#   2. 历史消息（从 Memory 加载）
#   3. 用户输入（当前请求）
#   4. scratchpad（Agent 多步推理的中间结果）

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个AI助手，可以调用工具帮助用户解决问题。"),
        # placeholder 用于插入动态内容
        # {chat_history} 由 ConversationBufferMemory 填充
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        # {agent_scratchpad} 由 AgentExecutor 自动管理
        # 包含：Thought → Action → Observation → ... 的推理链
        ("placeholder", "{agent_scratchpad}"),
    ]
)


# ============================================
# 6. 创建 Agent 和执行器
# ============================================
# create_tool_calling_agent 原理：
# 
# 该函数创建一个 ReAct 风格的 Agent，但使用 function calling 机制：
# - 传统 ReAct: LLM 输出文本 "Action: xxx\nAction Input: xxx"
# - Tool Calling: LLM 输出结构化 JSON {"name": "xxx", "arguments": {...}}
# 
# 优势：
# - 更可靠的参数解析（避免文本解析错误）
# - 支持并行工具调用
# - 与现代 LLM（GPT-4、Claude、Qwen）的 function calling 能力匹配

agent = create_tool_calling_agent(llm, tools, prompt)

# AgentExecutor 参数深度解析：
#   - agent: Agent 实例，负责决策
#   - tools: 工具列表，Agent 可调用的功能
#   - verbose=True: 打印详细执行日志（Thought/Action/Observation）
#   - memory: 记忆组件，自动处理上下文加载和保存
#   - max_iterations: 最大迭代次数（默认 15），防止无限循环
#   - handle_parsing_errors: 解析错误处理策略
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,      # 开启调试输出，观察 Agent 思考过程
    memory=memory      # 绑定记忆组件
)


# ============================================
# 7. 多轮对话测试
# ============================================
# 测试设计目的：
#   验证记忆功能是否正常工作，Agent 能否记住上下文

# 测试1：自我介绍 - 建立用户身份
# 期望：Agent 记住 "云帆" 这个名字
result = agent_executor.invoke({"input": "你好，我叫云帆，很高兴见到你，请问你是谁？"})
print("\n=== 第一轮对话结果 ===")
print("result1 = ", result)

# 测试2：工具调用 - 验证工具功能
# 期望：Agent 调用 magic_function(3)，返回 5
# 注意：此轮不依赖记忆，纯工具调用测试
result = agent_executor.invoke({"input": "magic_function(3)的值是多少？"})
print("\n=== 第二轮对话结果 ===")
print("result2 = ", result)

# 测试3：记忆验证 - 询问身份
# 期望：Agent 能回答 "你是云帆"，证明记忆有效
# 如果记忆失效，Agent 会回答 "我不知道你是谁"
result = agent_executor.invoke({"input": "我是谁？"})
print("\n=== 第三轮对话结果 ===")
print("result3 = ", result)

# ============================================
# 扩展思考：
# ============================================
# 1. 记忆持久化：
#    当前 Memory 是内存存储，程序退出即丢失。
#    生产环境应使用 RedisChatMessageHistory 或数据库存储。
#
# 2. Token 管理：
#    长对话会导致 prompt 过长，建议：
#    - 使用 ConversationBufferWindowMemory(k=5) 限制轮数
#    - 或使用 ConversationSummaryMemory 自动总结
#
# 3. 多用户隔离：
#    每个用户应有独立的 memory 实例，通过 session_id 区分
