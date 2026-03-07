"""
ReAct Agent 实现 - LangChain 0.3/Classic 版本
=============================================
本文件展示了基于 LangChain Classic (0.3兼容层) 的 ReAct (Reasoning + Acting) 模式 Agent 实现。

ReAct 核心思想:
--------------
ReAct 是一种将推理(Reasoning)与行动(Acting)相结合的 Agent 认知框架。它通过循环执行
"思考(Thought) -> 行动(Action) -> 观察(Observation)"的三步循环，让 LLM 能够:
1. 分析问题并决定是否需要使用工具
2. 选择合适的工具并执行
3. 根据工具返回结果进行下一步推理
4. 重复上述过程直到获得最终答案

与 LangChain 1.0 的关键差异:
---------------------------
1. API 路径: Classic 使用 langchain_classic.agents，1.0 使用 langchain.agents
2. 提示词控制: Classic 需要显式定义 ReAct 格式模板，1.0 内置了 ReAct 逻辑
3. 执行器: Classic 需要显式创建 AgentExecutor，1.0 通过 create_agent 封装
4. 架构理念: Classic 是命令式编程风格，1.0 基于 LangGraph 的状态机驱动
"""

from dotenv import load_dotenv

# ============================================================================
# 模块导入解析 - LangChain Classic 的架构层级
# ============================================================================
# create_react_agent: 创建 ReAct 模式 Agent 的工厂函数
# AgentExecutor: Agent 执行引擎，负责管理 Thought-Action-Observation 循环
# 注意: 在 LangChain 1.0 中，这些导入路径变为 langchain.agents
from langchain_classic.agents import create_react_agent, AgentExecutor

# TavilySearch: 外部搜索工具封装，用于获取实时信息
# 属于 langchain_community 生态的第三方工具集成
from langchain_tavily import TavilySearch

# PromptTemplate: 提示词模板引擎，支持变量插值
# 是 LangChain 核心抽象，在 Classic 和 1.0 中保持一致
from langchain_core.prompts import PromptTemplate

# tool: 工具装饰器，用于将普通函数转换为 Agent 可调用的工具
# 在 LangChain 1.0 中，此装饰器同样位于 langchain_core.tools，体现核心抽象层定位
from langchain_core.tools import tool

# 从公共模块导入模型客户端配置
# get_lc_o_ali_model_client: 获取阿里云百炼模型客户端的工厂函数
# ALI_TONGYI_MAX_MODEL / TURBO_MODEL: 模型标识常量
from common_agent.models import get_lc_o_ali_model_client, ALI_TONGYI_MAX_MODEL, ALI_TONGYI_TURBO_MODEL

# numexpr: 高性能数学表达式计算库，支持向量化运算
# math: Python 标准数学库，提供 pi、e 等数学常量
import numexpr
import math

# 加载环境变量（如 API Keys）
load_dotenv()

# ============================================================================
# LLM 客户端初始化
# ============================================================================
# 使用阿里通义千问 MAX 模型，该模型具有较强的推理能力
# temperature=0.7 提供适度的创造性，同时保持回答的确定性
# 注意: 不同模型的 ReAct 执行效果差异明显，推理能力强的模型更适合复杂任务
llm = get_lc_o_ali_model_client(model=ALI_TONGYI_MAX_MODEL)


# ============================================================================
# 工具定义 - calculator (计算器)
# ============================================================================
@tool
def calculator(expression: str) -> str:
    """
    计算器工具 - 使用 numexpr 库执行数学表达式计算。
    
    设计意图:
    --------
    1. LLM 本身不擅长精确数学计算，特别是大数运算和浮点数精度
    2. 通过工具将计算任务外包给专门的数学引擎(numexpr)
    3. 支持复杂数学表达式，如幂运算、三角函数等
    
    参数设计:
    --------
    expression: 数学表达式字符串，如 "37593 * 67" 或 "37593**(1/5)"
    
    实现细节:
    --------
    - local_dict 注入常用数学常量(pi, e)，扩展计算能力
    - numexpr.evaluate 使用 C 语言实现，计算性能优异
    - 返回字符串格式，便于 LLM 后续处理
    
    与 LangChain 1.0 的兼容性:
    ------------------------
    @tool 装饰器在 1.0 中位于 langchain_core.tools，功能完全一致
    这种设计体现了 LangChain 1.0 的分层架构理念：核心抽象下沉至 core 层
    """
    local_dict = {"pi": math.pi, "e": math.e}
    return str(
        numexpr.evaluate(
            expression.strip(),
            global_dict={},
            local_dict=local_dict,  # 添加常用数学函数
        )
    )


# ============================================================================
# 工具集合配置
# ============================================================================
# TavilySearch: 实时网络搜索工具，max_results=3 限制返回结果数量
# 这是 ReAct Agent 获取外部知识的关键能力来源
search = TavilySearch(max_results=3)

# 工具列表 - Agent 可调用能力的集合
# 顺序不影响执行，Agent 会根据任务需求自主选择
tools = [calculator, search]


# ============================================================================
# ReAct 提示词模板设计 - 核心认知框架定义
# ============================================================================
"""
提示词模板中的三个必填变量解析:
-------------------------------
1. {tools}: 工具描述列表，LangChain 会自动格式化每个工具的 name/description/args
2. {tool_names}: 工具名称列表，用于限制 Action 的取值范围
3. {agent_scratchpad}: Agent 执行轨迹记录，包含历史 Thought/Action/Observation

ReAct 格式强制要求:
------------------
LangChain 的 ReAct 实现依赖严格的格式解析，因此 Thought/Action/Observation
等关键字必须使用英文，这是解析器的硬编码要求。中文提示词会导致解析失败。

与 LangChain 1.0 的差异:
-----------------------
- Classic: 需要显式定义完整的 ReAct 格式模板，开发者完全控制提示词
- 1.0: create_agent 内部封装了 ReAct 逻辑，只需提供 system_prompt
- 1.0 的提示词由框架自动生成，降低了使用门槛但牺牲了部分灵活性
"""

# 英文 ReAct 提示词模板 - 符合 LangChain 解析器要求
template = '''
Answer the following questions as best you can. You can use the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should think about what to do
Action: the name of the tool to use, should be one of [{tool_names}]
Action Input: the input to the tool
Observation: the result of the tool
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: Now I know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}'''


# ============================================================================
# 中文提示词模板说明（注释掉的代码）
# ============================================================================
"""
以下中文模板仅作参考说明，实际使用时必须使用英文模板。
原因: LangChain 的 ReAct 输出解析器(OutputParser)通过正则表达式匹配英文关键字
(Thought/Action/Action Input/Observation/Final Answer)来提取结构化信息。
使用中文会导致解析失败，Agent 无法正确执行。

如需完全中文化，需要:
1. 自定义 ReActOutputParser 类
2. 重写解析逻辑以支持中文字段名
3. 在 create_react_agent 中传入自定义 parser

LangChain 1.0 的改进:
--------------------
1.0 版本通过更智能的提示词工程，理论上对关键字语言的要求更宽松
但官方仍建议使用英文以获得最佳兼容性
"""
template_cn = ('''
    '尽你所能回答以下问题。如果能力不够你可以使用以下工具:'
    '{tools}
    使用以下格式：'
    'Question: 你必须回答的输入问题'
    'Thought: 你应该始终思考该做什么'
    'Action: 要采取的行动，应该是 [{tool_names}]之一'
    'Action Input: 行动的输入'
    'Observation: 行动的结果'
    '... (这个想法/行动/行动输入/观察可以重复N次)'
    'Thought: 我现在知道最终答案了'
    'Final Answer: 原始输入问题的最终答案'
    '开始!'
    'Question: {input}'
    'Thought: {agent_scratchpad}'
    '''
)

# 从模板创建 PromptTemplate 对象
# PromptTemplate 是 LangChain 的核心抽象，支持变量插值和消息格式化
# 在 Classic 和 1.0 中保持稳定，体现 core 层的 API 稳定性承诺
prompt = PromptTemplate.from_template(template)


# ============================================================================
# ReAct Agent 初始化 - LangChain Classic 风格
# ============================================================================
"""
create_react_agent 函数解析:
---------------------------
这是 LangChain Classic 提供的 ReAct Agent 工厂函数，它执行以下操作:
1. 将 LLM、工具列表、提示词模板绑定在一起
2. 创建 ReAct 风格的 LLMChain，自动处理 Thought-Action-Observation 循环
3. 返回一个可执行的 Agent 对象

内部实现机制:
------------
- 使用 ReActSingleInputOutputParser 解析 LLM 输出
- 通过 LLMChain 串联 PromptTemplate -> LLM -> OutputParser
- 支持中间步骤的 scratchpad 累积

与 LangChain 1.0 的差异:
-----------------------
- Classic: create_react_agent(llm, tools, prompt) - 显式传入完整提示词
- 1.0: create_agent(model, tools, system_prompt) - 简化接口，内置 ReAct 逻辑
- 1.0 基于 LangGraph 实现，支持更复杂的状态管理和可视化
- Classic 属于命令式编程范式，1.0 转向声明式图编排
"""
agent = create_react_agent(llm, tools, prompt)


# ============================================================================
# AgentExecutor 构建 - 执行引擎层
# ============================================================================
"""
AgentExecutor 核心职责:
----------------------
1. 循环控制: 管理 ReAct 循环的执行，直到获得 Final Answer 或达到最大迭代次数
2. 工具调用: 解析 Action 和 Action Input，执行对应工具函数
3. 错误处理: handle_parsing_errors=True 表示解析失败时自动重试
4. 日志输出: verbose=True 打印详细的执行轨迹，便于调试

执行流程示意:
------------
输入问题 -> LLM 生成 Thought -> 解析出 Action/Action Input 
-> 执行工具 -> 获得 Observation -> 追加到 scratchpad 
-> 再次调用 LLM -> ... -> 生成 Final Answer -> 返回结果

关键参数说明:
------------
- max_iterations: 最大迭代次数，防止无限循环（默认 15）
- max_execution_time: 最大执行时间，防止长时间挂起
- early_stopping_method: 提前停止策略
- handle_parsing_errors: 解析错误处理策略，True 表示自动重试

与 LangChain 1.0 的差异:
-----------------------
- Classic 需要显式创建 AgentExecutor，分离了 Agent 定义和执行逻辑
- 1.0 的 create_agent 内部封装了执行逻辑，接口更简洁
- 1.0 通过 LangGraph 的 StateGraph 实现执行流程，支持可视化
- Classic 的执行轨迹是隐式的，1.0 可以显式查看状态流转
"""
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    handle_parsing_errors=True,  # 解析错误时自动重试，提高鲁棒性
    verbose=True  # 输出详细执行日志，便于观察 ReAct 思考过程
)


# ============================================================================
# Agent 执行 - 实际调用示例
# ============================================================================
"""
测试用例设计意图:
--------------
这是一个典型的多步骤推理问题，需要:
1. 使用 search 工具获取实时市场价格信息（LLM 训练数据外的知识）
2. 从搜索结果中提取具体价格数字
3. 使用 calculator 工具计算加价 5% 后的价格
4. 整合信息给出最终定价建议

预期执行轨迹:
----------
Thought: 我需要先搜索当前玫瑰花的市场价格
Action: tavily_search
Action Input: 中国玫瑰花进货价格 2024 多少钱一支
Observation: [搜索结果包含价格信息，如 "2-3元/支"]
Thought: 现在我需要计算加价 5% 后的价格，假设进货价 2.5 元
Action: calculator
Action Input: 2.5 * 1.05
Observation: 2.625
Thought: Now I know the final answer
Final Answer: 根据市场行情，玫瑰花进货价约 2-3 元/支，加价 5% 后建议定价 2.63-3.15 元/支

ReAct 模式的优势体现:
-------------------
1. 分解复杂问题: 将"搜索+计算+建议"分解为可执行的步骤
2. 外部知识获取: 通过搜索工具弥补 LLM 知识截止时间限制
3. 精确计算: 通过计算器工具避免 LLM 数学计算错误
4. 可解释性: 每个步骤都有明确的 Thought 说明推理过程
"""
agent_executor.invoke({"input": """在中国，目前市场上玫瑰花的一般进货价格是多少？大概是多少钱一支？
如果我在此基础上加价5%，应该如何定价？"""})
