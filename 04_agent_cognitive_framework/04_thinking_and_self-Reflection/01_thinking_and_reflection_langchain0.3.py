"""
Thinking and Self-Reflection Agent - LangChain 0.3/Classic 版本实现
=====================================================================
本文件展示了基于 LangChain Classic (0.3兼容层) 的 Thinking-and-Self-Reflection 
(思考与自我反思) 认知框架 Agent 实现。

【Thinking-and-Self-Reflection 核心概念】
------------------------------------------
Thinking-and-Self-Reflection 是一种增强型 Agent 认知框架，它在传统 ReAct 模式基础上
增加了显式的"思考"和"反思"阶段，使 Agent 能够:

1. 深度思考 (Deep Thinking): 在行动前进行多维度分析，评估不同策略
2. 自我反思 (Self-Reflection): 在行动后评估执行效果，识别错误并修正
3. 迭代改进 (Iterative Improvement): 基于反思结果调整后续行动

核心流程:
---------
观察(Observation) -> 思考(Thinking) -> 反思(Reflection) -> 行动(Action) -> 评估(Evaluation)
         ↑                                                            │
         └──────────────────── 循环改进 ←─────────────────────────────┘

【与 LangChain 1.0 的关键差异】
------------------------------
1. API 路径: Classic 使用 langchain_classic.agents，1.0 使用 langchain.agents
2. 架构风格: Classic 采用命令式编程，需显式管理思考-反思循环
3. 提示词设计: Classic 需要完整定义思考/反思格式模板
4. 执行器: Classic 需要显式创建 AgentExecutor 管理执行流程

【设计哲学】
------------
该框架的设计灵感来源于人类的认知过程:
- 人类在解决问题时，会先思考多种可能性
- 执行后会反思是否达到预期效果
- 根据反思结果调整策略

这种显式的元认知能力使 Agent 更适合处理:
- 需要多步推理的复杂问题
- 容易出错的计算或推理任务
- 需要自我修正的开放性问题
"""

from dotenv import load_dotenv

# ============================================================================
# 模块导入解析 - LangChain Classic 的架构层级
# ============================================================================
# create_react_agent: 创建 ReAct 模式 Agent 的工厂函数
# AgentExecutor: Agent 执行引擎，负责管理思考-行动-观察循环
from langchain_classic.agents import create_react_agent, AgentExecutor

# TavilySearch: 外部搜索工具封装，用于获取实时信息
from langchain_tavily import TavilySearch

# PromptTemplate: 提示词模板引擎，支持变量插值
from langchain_core.prompts import PromptTemplate

# tool: 工具装饰器，用于将普通函数转换为 Agent 可调用的工具
from langchain_core.tools import tool

# 从公共模块导入模型客户端配置
from common_agent.models import get_lc_o_ali_model_client, ALI_TONGYI_MAX_MODEL

# numexpr: 高性能数学表达式计算库
import numexpr
import math

# 加载环境变量
load_dotenv()

# ============================================================================
# LLM 客户端初始化
# ============================================================================
# 使用阿里通义千问 MAX 模型，该模型具有较强的推理和反思能力
# temperature=0.7 提供适度的创造性，同时保持回答的确定性
llm = get_lc_o_ali_model_client(model=ALI_TONGYI_MAX_MODEL, temperature=0.7)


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
    2. 通过工具将计算任务外包给专门的数学引擎
    3. 支持复杂数学表达式，如幂运算、三角函数等
    
    参数:
    -----
    expression: 数学表达式字符串，如 "37593 * 67" 或 "2.5 * 1.05"
    
    返回:
    -----
    str: 计算结果的字符串表示
    """
    local_dict = {"pi": math.pi, "e": math.e}
    return str(
        numexpr.evaluate(
            expression.strip(),
            global_dict={},
            local_dict=local_dict,
        )
    )


# ============================================================================
# 工具集合配置
# ============================================================================
search = TavilySearch(max_results=3)
tools = [calculator, search]


# ============================================================================
# Thinking-and-Self-Reflection 提示词模板设计
# ============================================================================
"""
提示词模板中的关键变量解析:
---------------------------
1. {tools}: 工具描述列表，LangChain 会自动格式化每个工具的 name/description/args
2. {tool_names}: 工具名称列表，用于限制 Action 的取值范围
3. {agent_scratchpad}: Agent 执行轨迹记录，包含历史 Thought/Action/Observation/Reflection

Thinking-and-Self-Reflection 格式要求:
--------------------------------------
与传统 ReAct 不同，本框架增加了显式的 Reflection 阶段:

1. Thought: 初步分析问题和思考解决方案
2. Reflection: 评估思考过程的合理性，识别潜在问题
3. Action: 基于反思后的结论执行具体行动
4. Observation: 观察行动结果
5. Evaluation: 评估结果是否满足预期，决定是否需要调整策略

与 LangChain 1.0 的差异:
-----------------------
- Classic: 需要显式定义完整的思考-反思格式模板，开发者完全控制提示词
- 1.0: create_agent 内部封装了更多逻辑，只需提供 system_prompt
- 1.0 基于 LangGraph 的状态机驱动，支持更复杂的状态流转
"""

# 英文 Thinking-and-Self-Reflection 提示词模板
template = '''
Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format, which includes explicit thinking and reflection stages:

Question: the input question you must answer

Thought: Analyze the problem and think about what needs to be done. Consider different approaches.

Reflection: Critically evaluate your thinking process. Ask yourself:
- Is my understanding of the problem correct?
- Are there any assumptions I should verify?
- What could go wrong with my planned approach?
- Is there a better way to solve this?

Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action

Observation: the result of the action

Evaluation: Evaluate the observation. Ask yourself:
- Does this result answer my question?
- Is the result reliable and accurate?
- Do I need to gather more information?
- Should I adjust my approach based on this result?

... (this Thought/Reflection/Action/Action Input/Observation/Evaluation can repeat N times)

Thought: Now I have gathered enough information and verified my reasoning.
Reflection: Review the entire process to ensure the conclusion is sound and well-supported.
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}'''

# 从模板创建 PromptTemplate 对象
prompt = PromptTemplate.from_template(template)


# ============================================================================
# Thinking-and-Self-Reflection Agent 初始化
# ============================================================================
"""
create_react_agent 函数解析:
---------------------------
这是 LangChain Classic 提供的 ReAct Agent 工厂函数。虽然函数名是 create_react_agent，
但它实际上支持任何遵循 Thought-Action-Observation 模式的自定义提示词模板。

在本实现中，我们通过自定义提示词模板，将 ReAct 扩展为 Thinking-and-Self-Reflection:
- 增加了显式的 Reflection 阶段
- 增加了 Evaluation 阶段
- 保持与 ReAct 兼容的 Action/Observation 机制

内部实现机制:
------------
- 使用 ReActSingleInputOutputParser 解析 LLM 输出
- 通过 LLMChain 串联 PromptTemplate -> LLM -> OutputParser
- 支持中间步骤的 scratchpad 累积

与 LangChain 1.0 的差异:
-----------------------
- Classic: create_react_agent(llm, tools, prompt) - 显式传入完整提示词
- 1.0: create_agent(model, tools, system_prompt) - 简化接口，内置更多逻辑
- 1.0 基于 LangGraph 实现，支持更复杂的状态管理和可视化
"""
agent = create_react_agent(llm, tools, prompt)


# ============================================================================
# AgentExecutor 构建 - 执行引擎层
# ============================================================================
"""
AgentExecutor 核心职责:
----------------------
1. 循环控制: 管理思考-反思-行动-评估循环的执行
2. 工具调用: 解析 Action 和 Action Input，执行对应工具函数
3. 错误处理: handle_parsing_errors=True 表示解析失败时自动重试
4. 日志输出: verbose=True 打印详细的执行轨迹，便于观察思考-反思过程

执行流程示意:
------------
输入问题 -> LLM 生成 Thought -> 生成 Reflection -> 解析出 Action/Action Input 
-> 执行工具 -> 获得 Observation -> 生成 Evaluation -> 追加到 scratchpad 
-> 再次调用 LLM -> ... -> 生成 Final Answer -> 返回结果

关键参数说明:
------------
- max_iterations: 最大迭代次数，防止无限循环（默认 15）
- handle_parsing_errors: 解析错误处理策略，True 表示自动重试
- verbose: 输出详细执行日志，便于调试和观察思考过程

与 LangChain 1.0 的差异:
-----------------------
- Classic 需要显式创建 AgentExecutor，分离了 Agent 定义和执行逻辑
- 1.0 的 create_agent 内部封装了执行逻辑，接口更简洁
- 1.0 通过 LangGraph 的 StateGraph 实现执行流程，支持可视化
"""
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    handle_parsing_errors=True,
    verbose=True,
    max_iterations=10
)


# ============================================================================
# Agent 执行 - 实际调用示例
# ============================================================================
"""
测试用例设计意图:
--------------
这是一个需要深度思考和自我反思的复杂问题，涉及:
1. 多步骤推理: 需要搜索价格信息、进行数学计算、给出定价建议
2. 信息验证: 需要评估搜索结果的可靠性
3. 策略调整: 可能需要根据初步结果调整计算方法

预期执行轨迹:
----------
Thought: 我需要分析这个问题。用户想了解玫瑰花进货价格，并计算加价5%后的定价。
         这需要我先获取市场价格信息。
         
Reflection: 我的理解是否正确？是的，这是一个两步问题：获取价格 -> 计算定价。
            潜在风险：价格可能因地区、季节、品质而异，我需要获取一般性参考价格。
            有没有更好的方法？我可以搜索多个来源取平均值。

Action: tavily_search
Action Input: 中国玫瑰花批发进货价格 2024 多少钱一支

Observation: [搜索结果包含价格信息，如 "2-5元/支，取决于品质和季节"]

Evaluation: 结果提供了价格范围，但比较宽泛。我需要更精确的数字来进行计算。
           我应该基于中间值进行计算，并在最终答案中说明价格变动因素。

Thought: 现在我需要计算加价5%后的价格。假设平均进货价3元/支。

Reflection: 选择3元作为基准是否合理？考虑到价格范围是2-5元，3元是一个保守估计。
            我应该计算价格范围的加价结果，给出定价区间而非单一数字。

Action: calculator
Action Input: 2 * 1.05

Observation: 2.1

Action: calculator
Action Input: 5 * 1.05

Observation: 5.25

Evaluation: 现在我有了完整的定价区间。我需要总结所有信息，给出一个全面的回答。

Thought: Now I know the final answer.

Reflection: 我的结论是否完整？是的，我提供了：
           1. 市场价格范围
           2. 加价后的定价建议
           3. 影响价格的因素说明

Final Answer: 根据市场行情，玫瑰花进货价约2-5元/支（取决于品质和季节）。
              加价5%后，建议定价2.10-5.25元/支。实际定价时还需考虑运营成本、
              当地市场竞争等因素。

Thinking-and-Self-Reflection 模式的优势:
--------------------------------------
1. 深度分析: 通过显式思考阶段，Agent 会多角度分析问题
2. 错误预防: 反思阶段帮助识别潜在问题和错误假设
3. 过程透明: 每个决策都有明确的 reasoning 和 reflection
4. 可解释性: 用户可以理解 Agent 的决策过程和依据
5. 持续改进: 评估阶段支持迭代优化策略
"""
agent_executor.invoke({
    "input": """在中国，目前市场上玫瑰花的一般进货价格是多少？大概是多少钱一支？
如果我在此基础上加价5%，应该如何定价？请给出详细的定价建议。"""
})
