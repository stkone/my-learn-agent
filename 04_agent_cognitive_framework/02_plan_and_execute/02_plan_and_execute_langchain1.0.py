"""
Plan-and-Execute Agent - LangChain 1.0 版本实现
================================================

本文件展示了如何使用 LangChain 1.0 的新架构构建 Plan-and-Execute 智能体。

【与 LangChain 0.3 的主要区别】
--------------------------------
1. API 架构变化
   - LangChain 0.3: 使用 langchain_experimental 中的 PlanAndExecute、load_chat_planner、load_agent_executor
   - LangChain 1.0: 移除了上述实验性API，需要使用 langchain_core 和 langchain.agents 的新接口

2. 工具导入路径变化
   - LangChain 0.3: from langchain import SerpAPIWrapper, LLMMathChain
   - LangChain 1.0: from langchain_community.utilities import SerpAPIWrapper
                   from langchain_classic.chains.llm_math.base import LLMMathChain
   - 工具类被重新组织到 langchain_community 和 langchain_classic 包中

3. 工具定义方式
   - LangChain 0.3: from langchain.agents import Tool
   - LangChain 1.0: from langchain_core.tools import Tool
   - 推荐使用 langchain_core 中的基类

4. Agent创建方式
   - LangChain 0.3: 使用 load_agent_executor() 创建执行器
   - LangChain 1.0: 使用 create_agent() 创建Agent，配合自定义的 Plan-and-Execute 框架

【LangChain 1.0 的架构优势】
-----------------------------
1. 模块化设计: 核心功能与社区工具分离
2. 类型安全: 更好的类型提示和验证
3. 灵活性: 更容易自定义Agent行为
4. 可维护性: 清晰的组件边界

【解决方案】
------------
由于 LangChain 1.0 移除了 Plan-and-Execute 的实验性实现，
我们需要在 plan_and_execute_langchain1_0_self_define.py 中自定义实现：
- Planner 类: 负责任务规划
- Executor 类: 负责步骤执行
- PlanAndExecuteAgent 类: 协调整个流程
"""

# =============================================================================
# 第一部分: 系统路径配置
# =============================================================================

import sys
import os

# 将项目根目录添加到系统路径，以便导入 common_agent 模块
# 这种配置方式确保在不同目录层级都能正确找到依赖模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# =============================================================================
# 第二部分: 导入依赖模块
# =============================================================================

# 环境变量加载
from dotenv import load_dotenv

# LangChain 1.0 新的导入路径
# 注意: 在 LangChain 1.0 中，工具类被分散到不同的子包中
from langchain_classic.chains.llm_math.base import LLMMathChain    # 数学计算链
from langchain_community.utilities import SerpAPIWrapper            # 搜索工具
from langchain_core.tools import Tool                             # 工具基类（核心包）

# 导入自定义模型配置
from common_agent.models import get_lc_o_ali_model_client

# 导入自定义的 Plan-and-Execute 实现
# 由于 LangChain 1.0 移除了实验性API，我们需要自己实现核心逻辑
from plan_and_execute_langchain1_0_self_define import create_plan_and_execute_agent

# =============================================================================
# 第三部分: 环境初始化与模型配置
# =============================================================================

# 加载环境变量（API密钥等配置）
load_dotenv()

# 初始化大语言模型
# 使用通义千问或其他配置的模型
llm = get_lc_o_ali_model_client()

# =============================================================================
# 第四部分: 工具创建与配置
# =============================================================================

# 创建搜索工具实例
# SerpAPIWrapper 提供实时网络搜索能力
search = SerpAPIWrapper()

# 创建数学计算链实例
# LLMMathChain 利用LLM进行数学表达式解析和计算
llm_math_chain = LLMMathChain(llm=llm, verbose=True)

# 定义Agent可用的工具列表
# 每个工具都包含名称、执行函数和描述
# 描述信息对Agent至关重要，帮助它理解何时使用该工具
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
# 第五部分: 创建并运行 Plan-and-Execute Agent
# =============================================================================

# 使用自定义实现创建 Plan-and-Execute Agent
# create_plan_and_execute_agent() 封装了 Planner 和 Executor 的初始化
agent = create_plan_and_execute_agent(tools, verbose=True)

# 运行Agent处理复杂任务
# run() 方法执行完整的"规划-执行"流程：
# 1. 分析任务并生成执行计划
# 2. 按顺序执行每个步骤
# 3. 整合结果生成最终答案
result = agent.run("在中国，100人民币能买几束玫瑰花？请用中文回答问题")

# 输出最终答案
print(result["final_answer"])