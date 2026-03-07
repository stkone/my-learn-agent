"""
Thinking and Self-Reflection Agent - LangChain 1.0 版本实现
===========================================================
本文件展示了基于 LangChain 1.0 的 Thinking-and-Self-Reflection 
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

【与 LangChain Classic (0.3) 的关键差异】
----------------------------------------
1. API 路径: 1.0 使用 langchain.agents，Classic 使用 langchain_classic.agents
2. 架构风格: 1.0 基于 LangGraph 状态机驱动，Classic 采用命令式编程
3. 提示词管理: 1.0 使用 system_prompt 参数，Classic 需要完整 PromptTemplate
4. 执行流程: 1.0 内部封装执行逻辑，Classic 需要显式 AgentExecutor
5. 消息格式: 1.0 使用标准消息列表 {"messages": [...]}，Classic 使用简单字符串

【LangChain 1.0 架构优势】
--------------------------
1. LangGraph 驱动: 基于状态图(StateGraph)管理执行流程，支持可视化
2. 统一接口: create_agent() 统一了各种 Agent 类型的创建方式
3. 状态透明: 通过 messages 列表显式维护对话状态
4. 可扩展性: 易于添加自定义状态节点和边

【设计哲学】
------------
该框架的设计灵感来源于人类的元认知(Meta-cognition)能力:
- 人类在解决问题时，不仅思考答案，还思考"我是如何思考的"
- 执行后会反思"我的方法是否有效"
- 根据反思结果调整策略，实现自我改进

这种显式的元认知能力使 Agent 更适合处理:
- 需要多步推理的复杂问题
- 容易出错的计算或推理任务
- 需要自我修正的开放性问题
"""

from dotenv import load_dotenv

# ============================================================================
# 模块导入解析 - LangChain 1.0 的架构层级
# ============================================================================
# create_agent: LangChain 1.0 推荐的 Agent 创建函数
# 与 Classic 的 create_react_agent 不同，create_agent 基于 LangGraph 实现
# 内部自动处理思考-行动循环逻辑，开发者只需提供 system_prompt
from langchain.agents import create_agent

# TavilySearch: 外部搜索工具封装，用于获取实时信息
from langchain_tavily import TavilySearch

# tool: 工具装饰器，位于 langchain_core.tools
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
    
    与 Classic 版本的兼容性:
    ----------------------
    工具定义在两个版本中完全一致，这是 LangChain 1.0 向后兼容的体现
    @tool 装饰器位于 langchain_core.tools，属于核心抽象层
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
# Thinking-and-Self-Reflection 系统提示词设计
# ============================================================================
"""
system_prompt 设计解析:
----------------------
在 LangChain 1.0 中，Agent 的行为完全由 system_prompt 控制。

本实现通过精心设计的 system_prompt 实现 Thinking-and-Self-Reflection:
1. 定义 AI 角色为具有元认知能力的助手
2. 明确要求在每个阶段进行思考和反思
3. 提供 Few-shot 示例展示期望的输出格式
4. 引导 LLM 使用工具获取信息

与 LangChain Classic 的差异:
---------------------------
- Classic: 需要完整的 PromptTemplate 模板，包含 {tools}、{tool_names}、{agent_scratchpad} 等变量
- 1.0: 只需提供 system_prompt 字符串，框架自动处理工具描述和状态管理
- 1.0 的提示词更简洁，但功能同样强大
"""

system_prompt = """You are an AI assistant with advanced meta-cognitive capabilities. 
You excel at thinking deeply about problems, reflecting on your reasoning process, 
and continuously improving your approach.

When solving problems, follow this structured thinking process:

## Phase 1: Deep Thinking
Analyze the problem from multiple angles:
- What is the core question being asked?
- What information do I need to gather?
- What are the potential approaches to solve this?
- What assumptions am I making?

## Phase 2: Critical Reflection
Before taking action, critically evaluate your thinking:
- Is my understanding of the problem correct and complete?
- Are there any hidden complexities I should consider?
- What could go wrong with my planned approach?
- Is there a more efficient or accurate way to solve this?
- Do I have enough information, or do I need to search for more?

## Phase 3: Action
Based on your reflection, decide on the best action:
- Use available tools when you need external information or calculations
- Choose the most appropriate tool for the task
- Formulate clear and specific tool inputs

## Phase 4: Evaluation
After receiving results, evaluate them critically:
- Does this result directly answer my question?
- Is the information reliable and sufficient?
- Do I need to verify this with another source?
- Should I adjust my approach based on this new information?
- What have I learned that can improve my next steps?

## Phase 5: Iteration
Repeat the thinking-reflection-action-evaluation cycle until you have:
- Gathered sufficient reliable information
- Verified your reasoning through reflection
- Reached a well-supported conclusion

## Final Answer
When you have completed your analysis:
- Summarize your findings clearly
- Explain your reasoning process
- Acknowledge any limitations or uncertainties
- Provide actionable recommendations when appropriate

Remember: Quality thinking is more important than speed. Take time to reflect deeply.
"""


# ============================================================================
# Thinking-and-Self-Reflection Agent 初始化 - LangChain 1.0 风格
# ============================================================================
"""
create_agent 函数解析:
---------------------
这是 LangChain 1.0 推荐的 Agent 创建函数，与 Classic 有本质区别:

1. 基于 LangGraph 实现:
   - 内部使用 StateGraph 管理 Agent 状态流转
   - 支持可视化执行流程（可通过 debug 模式查看）
   - 状态节点包括: start -> agent -> tools -> agent -> end

2. 简化接口设计:
   - 只需提供 model、tools、system_prompt 三个核心参数
   - 无需显式定义 ReAct 格式模板
   - 内置了思考-行动循环逻辑

3. 消息格式统一:
   - 使用标准的 OpenAI 风格消息格式
   - 支持多轮对话历史传递
   - 返回结果包含完整的消息列表

与 Classic create_react_agent 的对比:
------------------------------------
| 维度 | Classic (0.3) | 1.0 |
|------|---------------|-----|
| 导入路径 | langchain_classic.agents | langchain.agents |
| 提示词 | 需完整模板 | 只需 system_prompt |
| 执行器 | 需显式 AgentExecutor | 内部封装 |
| 架构 | 命令式循环 | LangGraph 状态机 |
| 输入格式 | {"input": "..."} | {"messages": [...]} |
| 输出格式 | {"output": "..."} | {"messages": [...]} |

LangGraph 状态流转示意:
----------------------
┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
│  start  │ -> │  agent  │ -> │  tools  │ -> │  agent  │ -> ...
└─────────┘    └─────────┘    └─────────┘    └─────────┘
                  │                              │
                  v                              v
               生成 Thought                   生成 Final
               决定 Action                    Answer
               或继续反思
"""

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    debug=True  # 启用调试模式，查看详细执行过程
)


# ============================================================================
# Agent 执行 - LangChain 1.0 风格
# ============================================================================
"""
执行方式对比:
------------
Classic 版本:
    agent_executor.invoke({"input": "问题内容"})
    
1.0 版本:
    agent.invoke({
        "messages": [
            {"role": "user", "content": "问题内容"}
        ]
    })

差异解析:
--------
1. 输入格式: 1.0 使用标准消息列表，符合 OpenAI API 规范
2. 历史传递: 1.0 的消息列表天然支持多轮对话历史
3. 输出格式: 1.0 返回包含完整消息历史的字典，便于追踪对话过程
4. 结果提取: 1.0 需要从 result['messages'][-1].content 获取最终答案

LangGraph 执行流程（内部实现）:
-----------------------------
1. 初始状态: messages = [用户输入]
2. Agent 节点: LLM 分析消息，决定是调用工具还是直接回答
   - 在 Thinking-and-Self-Reflection 模式下，LLM 会先生成思考内容
   - 然后进行自我反思
   - 最后决定是否需要工具调用
3. 条件判断:
   - 如果需要工具: 路由到 tools 节点
   - 如果直接回答: 路由到 end 节点
4. Tools 节点: 执行工具函数，获得 observation
5. 追加消息: 将工具结果添加到 messages
6. 循环: 回到 Agent 节点继续处理（可能进入新一轮思考-反思）
7. 终止: 当 LLM 决定直接回答时，返回到 end 节点

这种设计优势:
------------
1. 可视化: 可以通过 LangGraph 的绘图功能可视化执行流程
2. 可扩展: 易于添加新的状态节点（如人工审核、缓存层等）
3. 可观测: 每个状态转换都可被监控和记录
4. 容错: 支持在任意节点添加重试逻辑
5. 元认知: 显式的思考-反思阶段使 Agent 决策过程更透明
"""

result = agent.invoke({
    "messages": [
        {
            "role": "user", 
            "content": """在中国，目前市场上玫瑰花的一般进货价格是多少？大概是多少钱一支？
如果我在此基础上加价5%，应该如何定价？请给出详细的定价建议，并解释你的思考过程。"""
        }
    ]
})


# ============================================================================
# 结果提取与展示
# ============================================================================
"""
结果处理说明:
------------
LangChain 1.0 的返回结果是一个字典，包含完整的消息历史:
{
    "messages": [
        {"role": "user", "content": "..."},      # 用户输入
        {"role": "assistant", "content": "..."}, # 思考/反思内容
        {"role": "assistant", "content": "..."}, # 工具调用请求
        {"role": "tool", "content": "..."},      # 工具返回结果
        {"role": "assistant", "content": "..."}, # 评估/反思
        {"role": "assistant", "content": "..."}, # 最终答案
        ...
    ]
}

与 Classic 的差异:
-----------------
Classic 版本返回: {"output": "最终答案", "intermediate_steps": [...]}
1.0 版本返回: {"messages": [完整消息历史]}

1.0 的优势:
----------
1. 完整上下文: 可以查看完整的推理过程，包括思考、反思、工具调用细节
2. 便于调试: 可以分析每一步的输入输出
3. 支持流式: 可以逐 token 接收消息（配合 streaming 参数）
4. 易于扩展: 可以方便地添加系统消息、函数消息等
5. 元认知追踪: 可以观察 Agent 的思考-反思过程

Thinking-and-Self-Reflection 特有优势:
-------------------------------------
通过分析 messages 列表，可以:
1. 观察 Agent 的思考深度和广度
2. 评估反思的质量和有效性
3. 识别 Agent 的自我修正过程
4. 分析工具使用策略的演变
5. 评估最终答案的可靠性
"""

# 提取最终答案 - 取消息列表的最后一条
final_answer = result['messages'][-1].content

print("=" * 60)
print("最终答案:")
print("=" * 60)
print(final_answer)
print("=" * 60)


# ============================================================================
# 补充说明: 如何查看 LangGraph 执行细节
# ============================================================================
"""
调试技巧:
--------
1. debug=True 参数:
   在 create_agent 时传入 debug=True，可以查看详细的执行日志
   包括每个状态节点的输入输出、工具调用详情等

2. 使用 LangSmith 追踪:
   os.environ["LANGCHAIN_TRACING_V2"] = "true"
   os.environ["LANGCHAIN_API_KEY"] = "..."
   可以在 LangSmith 平台上查看完整的执行轨迹

3. LangGraph 可视化（需要额外安装）:
   from langgraph.graph import StateGraph
   # 可以通过 graph.get_graph().draw_mermaid() 生成流程图

4. 分析 messages 列表:
   通过遍历 result['messages']，可以详细分析每个阶段的输出:
   - 哪些消息包含思考内容
   - 哪些消息包含反思内容
   - 工具调用的时机和结果
   - 最终答案的形成过程

与 Classic 版本 verbose=True 的对比:
-----------------------------------
- Classic: 通过 verbose 参数在控制台打印执行轨迹
- 1.0: 通过 debug 参数和 messages 列表提供结构化信息
- 1.0 提供了更专业的可观测性方案，更适合生产环境
"""

# 可选：打印完整的对话历史以观察思考-反思过程
print("\n" + "=" * 60)
print("完整对话历史 (观察思考-反思过程):")
print("=" * 60)
for i, msg in enumerate(result['messages']):
    role = msg.get('role', 'unknown') if isinstance(msg, dict) else getattr(msg, 'role', 'unknown')
    content = msg.get('content', '') if isinstance(msg, dict) else getattr(msg, 'content', str(msg))
    print(f"\n[{i}] {role.upper()}:")
    print(content[:500] + "..." if len(content) > 500 else content)
