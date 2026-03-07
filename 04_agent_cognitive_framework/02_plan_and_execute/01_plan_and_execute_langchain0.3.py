"""
Plan-and-Execute Agent - LangChain 0.3 版本实现
================================================

本文件展示了如何使用 LangChain 0.3 的实验性模块构建 Plan-and-Execute 智能体。

【Plan-and-Execute 核心概念】
------------------------------
Plan-and-Execute 是一种"先规划后执行"的Agent架构，将复杂任务分解为两个主要阶段：

1. 规划阶段 (Planning Phase)
   - 由 Planner 组件负责
   - 接收用户输入，将复杂任务分解为有序的步骤序列
   - 生成结构化的执行计划

2. 执行阶段 (Execution Phase)  
   - 由 Executor 组件负责
   - 按照计划逐步执行每个步骤
   - 支持步骤间的结果传递和上下文维护

【LangChain 0.3 的实验性实现】
------------------------------
在 LangChain 0.3 中，Plan-and-Execute 功能位于 langchain_experimental 模块：
- PlanAndExecute: 主类，协调规划器和执行器
- load_chat_planner(): 加载基于聊天的规划器
- load_agent_executor(): 加载Agent执行器

⚠️ 注意: 这些API在 LangChain 1.0 中已被移除，需要使用自定义实现
"""

# =============================================================================
# 第一部分: 导入依赖模块
# =============================================================================

# 从 langchain_experimental 导入 Plan-and-Execute 核心组件
# 这是 LangChain 0.3 提供的实验性功能
from langchain_experimental.plan_and_execute import PlanAndExecute, load_agent_executor, load_chat_planner

# 导入工具相关模块
from langchain import SerpAPIWrapper              # SerpAPI搜索工具包装器
from langchain.agents import Tool                 # 工具定义基类
from langchain import LLMMathChain                # LLM数学计算链

# 导入环境配置
from dotenv import load_dotenv

# 导入自定义模型配置
from common_agent.models import get_lc_o_ali_model_client

# =============================================================================
# 第二部分: 环境初始化与模型配置
# =============================================================================

# 加载环境变量（包含API密钥等敏感信息）
load_dotenv()

# 初始化大语言模型客户端
# get_lc_o_ali_model_client() 返回配置好的LLM实例
llm = get_lc_o_ali_model_client()

# =============================================================================
# 第三部分: 工具创建与配置
# =============================================================================

# 创建搜索工具实例
# SerpAPIWrapper 封装了 SerpAPI 搜索服务，用于获取实时信息
search = SerpAPIWrapper()

# 创建数学计算链
# LLMMathChain 使用LLM来处理数学计算问题
# verbose=True 表示输出详细的执行日志
llm_math_chain = LLMMathChain(llm=llm, verbose=True)

# 定义Agent可用的工具列表
# 每个工具包含: name(名称), func(执行函数), description(功能描述)
tools = [
    Tool(
        name="Search",
        func=search.run,
        description="用于回答关于当前事件的问题"
    ),
    Tool(
        name="Calculator",
        func=llm_math_chain.run,
        description="用于计算或解决问题，只能处理简单的数学表达式，不能处理列表或复杂数据结构"
    )
]

# =============================================================================
# 第四部分: Plan-and-Execute Agent 组装
# =============================================================================

# 创建规划器 (Planner)
# load_chat_planner() 创建一个基于聊天的规划器
# 它会分析用户输入并生成结构化的执行计划
# ⚠️ 注意: 此函数在 LangChain 1.0 中已被移除
planner = load_chat_planner(llm)

# 创建执行器 (Executor)
# load_agent_executor() 创建一个Agent执行器
# 它负责按计划逐步执行各个步骤
# verbose=True 启用详细日志输出
# ⚠️ 注意: 此函数在 LangChain 1.0 中已被移除
executor = load_agent_executor(llm, tools, verbose=True)

# 组装完整的 Plan-and-Execute Agent
# PlanAndExecute 类协调规划器和执行器的工作
agent = PlanAndExecute(planner=planner, executor=executor, verbose=True)

# =============================================================================
# 第五部分: 运行Agent并获取结果
# =============================================================================

# 调用Agent处理用户问题
# invoke() 方法接收包含 "input" 的字典参数
# 问题示例: 需要搜索当前玫瑰花价格并进行数学计算
result = agent.invoke({"input": "在中国，100人民币能买几束玫瑰花？请用中文回答问题"})
print(result)