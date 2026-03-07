"""
ReAct Agent 实现 - LangChain 1.0 版本
====================================
本文件展示了基于 LangChain 1.0 的 ReAct (Reasoning + Acting) 模式 Agent 实现。

ReAct 核心思想:
--------------
ReAct 是一种将推理(Reasoning)与行动(Acting)相结合的 Agent 认知框架。它通过循环执行
"思考(Thought) -> 行动(Action) -> 观察(Observation)"的三步循环，让 LLM 能够:
1. 分析问题并决定是否需要使用工具
2. 选择合适的工具并执行
3. 根据工具返回结果进行下一步推理
4. 重复上述过程直到获得最终答案

与 LangChain Classic (0.3) 的关键差异:
------------------------------------
1. API 路径: 1.0 使用 langchain.agents，Classic 使用 langchain_classic.agents
2. 提示词控制: 1.0 内置 ReAct 逻辑，只需提供 system_prompt；Classic 需显式定义完整模板
3. 执行器: 1.0 通过 create_agent 封装执行逻辑；Classic 需显式创建 AgentExecutor
4. 架构理念: 1.0 基于 LangGraph 状态机驱动；Classic 是命令式编程风格
5. 输入格式: 1.0 使用标准消息格式；Classic 使用简单的 input 字符串
"""

from dotenv import load_dotenv

# ============================================================================
# 模块导入解析 - LangChain 1.0 的架构层级
# ============================================================================
# create_agent: LangChain 1.0 推荐的 Agent 创建函数
# 与 Classic 的 create_react_agent 不同，create_agent 基于 LangGraph 实现
# 内部自动处理 ReAct 循环逻辑，开发者只需提供 system_prompt
from langchain.agents import create_agent

# TavilySearch: 外部搜索工具封装，用于获取实时信息
# 与 Classic 版本完全一致，体现 langchain_community 的跨版本兼容性
from langchain_tavily import TavilySearch

# tool: 工具装饰器，位于 langchain_core.tools
# 在 1.0 和 Classic 中位置相同，体现核心抽象层的稳定性
from langchain_core.tools import tool

# 从公共模块导入模型客户端配置
# 与 Classic 版本完全一致
from common_agent.models import get_lc_o_ali_model_client, ALI_TONGYI_MAX_MODEL, ALI_TONGYI_TURBO_MODEL

# numexpr: 高性能数学表达式计算库
# math: Python 标准数学库
import numexpr
import math

# 加载环境变量
load_dotenv()


# ============================================================================
# LLM 客户端初始化
# ============================================================================
# 使用阿里通义千问 MAX 模型，与 Classic 版本保持一致
# 确保两个版本的对比在相同模型条件下进行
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
            local_dict=local_dict,  # 添加常用数学函数
        )
    )


# ============================================================================
# 工具集合配置
# ============================================================================
# TavilySearch 配置与 Classic 版本完全一致
search = TavilySearch(max_results=3)

# 工具列表与 Classic 版本一致
tools = [calculator, search]


# ============================================================================
# ReAct Agent 初始化 - LangChain 1.0 风格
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
   - 内置了 Thought-Action-Observation 循环逻辑

3. 消息格式统一:
   - 使用标准的 OpenAI 风格消息格式
   - 支持多轮对话历史传递
   - 返回结果包含完整的消息列表

与 Classic create_react_agent 的对比:
------------------------------------
| 维度 | Classic (0.3) | 1.0 |
|------|---------------|-----|
| 导入路径 | langchain_classic.agents | langchain.agents |
| 提示词 | 需完整 ReAct 模板 | 只需 system_prompt |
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
               或 Final Answer
"""

# 创建 Agent 实例
# system_prompt 只需描述角色和任务，无需定义 ReAct 格式
# LangChain 1.0 内部会自动构建包含 ReAct 逻辑的完整提示词
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="尽你所能回答以下问题。如果能力不够你可以使用以下工具:"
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
3. 条件判断:
   - 如果需要工具: 路由到 tools 节点
   - 如果直接回答: 路由到 end 节点
4. Tools 节点: 执行工具函数，获得 observation
5. 追加消息: 将工具结果添加到 messages
6. 循环: 回到 Agent 节点继续处理
7. 终止: 当 LLM 决定直接回答时，返回到 end 节点

这种设计优势:
------------
1. 可视化: 可以通过 LangGraph 的绘图功能可视化执行流程
2. 可扩展: 易于添加新的状态节点（如人工审核、缓存层等）
3. 可观测: 每个状态转换都可被监控和记录
4. 容错: 支持在任意节点添加重试逻辑
"""

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "在中国，目前市场上玫瑰花的一般进货价格是多少？大概是多少钱一支？\n如果我在此基础上加价5%，应该如何定价？"}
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
        {"role": "assistant", "content": "..."}, # 可能包含工具调用请求
        {"role": "tool", "content": "..."},      # 工具返回结果
        {"role": "assistant", "content": "..."}, # 最终答案
        ...
    ]
}

与 Classic 的差异:
-----------------
Classic 版本返回: {"output": "最终答案"}
1.0 版本返回: {"messages": [完整消息历史]}

1.0 的优势:
----------
1. 完整上下文: 可以查看完整的推理过程，包括工具调用细节
2. 便于调试: 可以分析每一步的输入输出
3. 支持流式: 可以逐 token 接收消息（配合 streaming 参数）
4. 易于扩展: 可以方便地添加系统消息、函数消息等
"""

# 提取最终答案 - 取消息列表的最后一条
final_answer = result['messages'][-1].content

print("最后结果为：")
print(final_answer)


# ============================================================================
# 补充说明: 如何查看 LangGraph 执行细节
# ============================================================================
"""
调试技巧:
--------
1. 设置环境变量查看详细日志:
   import langchain
   langchain.debug = True

2. 使用 LangSmith 追踪:
   os.environ["LANGCHAIN_TRACING_V2"] = "true"
   os.environ["LANGCHAIN_API_KEY"] = "..."

3. LangGraph 可视化（需要额外安装）:
   from langgraph.graph import StateGraph
   # 可以通过 graph.get_graph().draw_mermaid() 生成流程图

与 Classic 版本 verbose=True 的对比:
-----------------------------------
- Classic: 通过 verbose 参数在控制台打印执行轨迹
- 1.0: 通过 LangSmith 或自定义回调函数进行追踪
- 1.0 提供了更专业的可观测性方案
"""
