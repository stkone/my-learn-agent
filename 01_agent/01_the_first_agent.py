"""
LangChain 0.3 版本 Agent 示例代码
本文件演示了如何使用 LangChain 0.3 版本构建一个带有工具调用能力的 Agent
"""

# ============================================
# 1. 导入必要的模块
# ============================================
# langchain.agents: Agent 相关的核心组件
#   - AgentExecutor: Agent 执行器，负责协调 Agent 与工具的交互
#   - create_tool_calling_agent: 创建支持工具调用的 Agent 的工厂函数
#   - tool: 装饰器，用于将普通函数转换为 Agent 可用的工具
from langchain.agents import AgentExecutor, create_tool_calling_agent, tool

# langchain_core.prompts: 提示词模板相关
#   - ChatPromptTemplate: 聊天提示词模板，支持多角色消息（system/human/ai）
from langchain_core.prompts import ChatPromptTemplate

# 导入自定义的模型客户端获取函数
from common_agent.models import get_lc_o_ali_model_client


# ============================================
# 2. 定义提示词模板 (Prompt Template)
# ============================================
# ChatPromptTemplate.from_messages 用于构建多轮对话的提示词结构
# 参数说明：
#   - ("system", "..."): 系统消息，定义 AI 助手的角色和行为
#   - ("human", "{input}"): 用户输入，{input} 是占位符，运行时会被替换
#   - ("placeholder", "{agent_scratchpad}"): 【必需】Agent 的中间操作记录占位符
#     在 Agent 执行过程中，工具调用和输出会在这里累积，用于多步推理
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个AI助手"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
)


# ============================================
# 3. 初始化语言模型 (LLM)
# ============================================
# 使用阿里通义千问模型作为底层 LLM
# get_lc_o_ali_model_client() 返回一个兼容 OpenAI 接口的 ChatOpenAI 实例
llm = get_lc_o_ali_model_client()


# ============================================
# 4. 定义工具 (Tools)
# ============================================
# @tool 装饰器：将普通 Python 函数转换为 LangChain 工具
# 工具函数要求：
#   - 必须有类型注解（input: int -> int）
#   - 必须有 docstring（函数描述），Agent 据此判断何时调用该工具
@tool
def magic_function(input: int) -> int:
    """
    模拟工具函数：将输入数字加2。
    
    Args:
        input: 输入的整数
        
    Returns:
        输入值加2的结果
    """
    return input + 2


# 工具列表：所有可供 Agent 使用的工具
# Agent 会根据用户输入和工具描述，决定调用哪个工具
tools = [magic_function]


# ============================================
# 5. 创建 Agent 和执行器
# ============================================
# create_tool_calling_agent: 创建支持工具调用的 Agent
# 参数：
#   - llm: 语言模型实例
#   - tools: 工具列表
#   - prompt: 提示词模板
# 
# AgentExecutor: Agent 执行器
# 参数：
#   - agent: Agent 实例
#   - tools: 工具列表（需与创建 Agent 时一致）
#   - verbose=True: 打印详细执行日志，便于调试
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)


# ============================================
# 6. 运行测试
# ============================================
# invoke 方法：执行 Agent
# 参数是一个字典，包含 {input: 用户输入}

# 测试1：直接调用工具
result = agent_executor.invoke({"input": "magic_function(3)的值是多少？"})
print(result)

# 测试2：多步推理（需要搜索+计算）
result = agent_executor.invoke({"input": "请问现任的美国总统的年龄的平方是多少? 请用中文告诉我答案"})
print(result)

# 测试3：普通对话
result = agent_executor.invoke({"input": "你是谁？"})
print(result)
