"""
Plan-and-Execute Agent Implementation for LangChain 1.0
========================================================

【设计背景与动机】
------------------
LangChain 1.0 移除了 langchain_experimental 中的 PlanAndExecute、load_chat_planner 
和 load_agent_executor 函数。这一变化反映了 LangChain 核心团队的设计哲学转变：

1. 稳定性优先: 实验性功能不应成为核心依赖
2. 可组合性: 鼓励用户基于核心组件构建自定义流程
3. 透明度: 让用户理解并控制Agent的每个环节

因此，本文件提供了一个完整的、生产级的 Plan-and-Execute 自定义实现。

【架构设计】
------------
本实现采用经典的分层架构，包含四个核心组件：

┌─────────────────────────────────────────────────────────────┐
│                    PlanAndExecuteAgent                      │
│                    (协调器/主控制器)                         │
│  ┌─────────────────────┐    ┌─────────────────────┐        │
│  │      Planner        │    │      Executor       │        │
│  │     (规划器)         │    │     (执行器)         │        │
│  │  - 任务分解          │    │  - 工具调用          │        │
│  │  - 计划生成          │    │  - 步骤执行          │        │
│  │  - 依赖分析          │    │  - 结果收集          │        │
│  └─────────────────────┘    └─────────────────────┘        │
└─────────────────────────────────────────────────────────────┘

【数据模型】
------------
1. Step: 表示计划中的单个步骤
   - id: 步骤唯一标识
   - description: 步骤描述（执行指令）
   - status: 执行状态（pending/completed/failed）

2. Plan: 表示完整的执行计划
   - steps: 有序的步骤列表

【执行流程】
------------
1. 规划阶段 (Planning)
   用户输入 → LLM分析 → 生成步骤列表 → Plan对象

2. 执行阶段 (Execution)
   遍历Plan.steps → 调用Executor.execute_step() → 收集结果 → 更新上下文

3. 总结阶段 (Summarization)
   原始问题 + 执行过程 + 中间结果 → LLM总结 → 最终答案

【与 LangChain 0.3 实验性实现的对比】
-------------------------------------
特性                    LangChain 0.3 (实验性)     本实现 (LangChain 1.0)
─────────────────────────────────────────────────────────────────────────
代码透明度              黑盒封装                   完全可控，源码可见
自定义能力              有限                       高度可扩展
错误处理                内置                       可自定义策略
中间结果访问            受限                       完全开放
执行流程控制            固定                       可插拔、可重写
类型安全                较弱                       Pydantic强类型

【LangChain 1.0 新特性应用】
----------------------------
1. create_agent(): 新的Agent创建方式，更简洁的API
2. ChatPromptTemplate: 结构化的提示词管理
3. 管道操作符 (|): 优雅的链式调用语法
4. BaseTool: 统一的工具接口规范
"""

# =============================================================================
# 第一部分: 类型定义与导入
# =============================================================================

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import BaseTool

# LangChain 1.0 新的Agent创建方式
# create_agent() 是 LangChain 1.0 推荐的Agent构建函数
from langchain.agents import create_agent

# 导入自定义模型配置
from common_agent.models import get_lc_o_ali_model_client


# =============================================================================
# 第二部分: 数据模型定义 (Pydantic)
# =============================================================================

class Step(BaseModel):
    """
    表示计划中的单个步骤
    
    属性说明:
    -----------
    id: int
        步骤的唯一标识符，用于排序和引用
        示例: 1, 2, 3...
    
    description: str
        步骤的详细描述，作为执行器的操作指令
        示例: "搜索当前北京的天气信息"
    
    status: str
        步骤的当前状态，用于追踪执行进度
        可选值: "pending"(待执行), "completed"(已完成), "failed"(失败)
        默认值: "pending"
    
    设计考量:
    -----------
    使用 Pydantic BaseModel 确保数据验证和类型安全
    支持序列化，便于日志记录和持久化存储
    """
    id: int = Field(..., description="步骤的ID")
    description: str = Field(..., description="步骤的描述")
    status: str = Field("pending", description="步骤的状态 (pending, completed, failed)")


class Plan(BaseModel):
    """
    表示完整的执行计划
    
    属性说明:
    -----------
    steps: List[Step]
        包含所有步骤的有序列表
        使用 default_factory=list 确保默认值为空列表而非None
    
    使用场景:
    -----------
    - 作为 Planner.plan() 方法的返回类型
    - 作为 PlanAndExecuteAgent.run() 的中间数据结构
    - 可用于计划的可视化展示和持久化存储
    """
    steps: List[Step] = Field(default_factory=list, description="计划中的步骤列表")


# =============================================================================
# 第三部分: Planner 规划器实现
# =============================================================================

class Planner:
    """
    负责生成计划的规划器
    
    【核心职责】
    ------------
    1. 分析用户输入，理解任务目标
    2. 将复杂任务分解为可执行的步骤序列
    3. 生成结构化的 Plan 对象
    
    【工作原理】
    ------------
    使用 LLM + Prompt Engineering 实现任务分解：
    
    系统提示词 (System Prompt):
        定义规划师的角色和输出格式要求
        强制要求 JSON 格式输出，便于解析
    
    用户提示词 (Human Prompt):
        包含用户的原始问题/任务
    
    LLM 处理流程:
        System Prompt + Human Prompt → LLM → JSON 响应 → 解析为 Plan 对象
    
    【错误处理策略】
    ----------------
    当 JSON 解析失败时，采用降级策略：
    - 将整个输入作为单个步骤返回
    - 确保系统不会因解析错误而崩溃
    """
    
    def __init__(self, llm):
        """
        初始化规划器
        
        参数:
        -------
        llm: BaseLanguageModel
            用于任务分解的大语言模型实例
        """
        self.llm = llm
        
        # 构建提示词模板
        # 使用 ChatPromptTemplate.from_messages 定义对话式提示词
        self.prompt = ChatPromptTemplate.from_messages([
            # 系统消息: 定义AI角色和行为规范
            ("system", "你是一个专业的任务规划师。你的任务是将用户的问题分解成具体的执行步骤。"
                       "请只输出JSON格式的计划，不要包含其他文本。\n\n"
                       "输出格式示例:\n"
                       "{{\"steps\": [{{\"id\": 1, \"description\": \"步骤1的描述\"}}, {{\"id\": 2, \"description\": \"步骤2的描述\"}}]}}"),
            # 用户消息: 包含动态输入
            ("human", "请为以下任务制定一个详细的执行计划:\n{input}")
        ])
        
        # 使用管道操作符 (|) 构建处理链
        # 这是 LangChain 1.0 推荐的链式调用语法
        # 等效于: self.chain = self.prompt.pipe(self.llm)
        self.chain = self.prompt | self.llm

    def plan(self, input_str: str) -> Plan:
        """
        为给定的输入生成计划
        
        参数:
        -------
        input_str: str
            用户的原始输入/任务描述
        
        返回:
        -------
        Plan: 包含步骤列表的计划对象
        
        执行流程:
        -----------
        1. 调用 LLM 链获取响应
        2. 解析 JSON 响应
        3. 转换为 Step 对象列表
        4. 组装成 Plan 对象返回
        
        异常处理:
        -----------
        如果 JSON 解析失败，返回包含单个步骤的默认计划
        """
        # 调用 LLM 链，传入用户输入
        response = self.chain.invoke({"input": input_str})
        
        # 解析LLM的响应为Plan对象
        import json
        try:
            # 尝试解析 JSON 格式的响应
            plan_data = json.loads(response.content)
            
            # 将字典列表转换为 Step 对象列表
            steps = [Step(**step) for step in plan_data.get("steps", [])]
            
            # 返回 Plan 对象
            return Plan(steps=steps)
            
        except (json.JSONDecodeError, KeyError) as e:
            # 降级处理: 如果解析失败，创建默认计划
            # 将整个输入作为单个步骤
            return Plan(steps=[Step(id=1, description=input_str)])


# =============================================================================
# 第四部分: Executor 执行器实现
# =============================================================================

class Executor:
    """
    负责执行计划步骤的执行器
    
    【核心职责】
    ------------
    1. 接收单个步骤描述
    2. 调用合适的工具完成步骤
    3. 管理步骤间的上下文传递
    4. 返回执行结果
    
    【架构设计】
    ------------
    Executor 内部封装了一个 LangChain Agent：
    - 该 Agent 负责实际的工具调用决策
    - Executor 提供步骤级别的上下文管理
    - 支持多步骤间的结果累积和传递
    
    【上下文管理】
    --------------
    context 参数用于传递之前步骤的执行结果
    这使得后续步骤可以基于前面步骤的输出进行推理
    
    示例:
        步骤1: 搜索"北京天气" → 结果: "25°C，晴"
        步骤2: 执行时 context 包含步骤1结果
               可以基于天气信息做进一步处理
    """
    
    def __init__(self, llm, tools: List[BaseTool]):
        """
        初始化执行器
        
        参数:
        -------
        llm: BaseLanguageModel
            用于决策的大语言模型
        tools: List[BaseTool]
            可用的工具列表
        """
        self.llm = llm
        self.tools = tools
        
        # 使用 LangChain 1.0 的新推荐方式 create_agent
        # create_agent() 相比旧版 API 的优势:
        # 1. 更简洁的参数列表
        # 2. 更好的类型提示
        # 3. 更灵活的提示词定制
        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt="你是一个执行代理人。你的任务是执行给定的单个步骤。"
                         "请使用工具来帮助你完成任务，并给出清晰的结果总结。"
        )

    def execute_step(self, step_description: str, context: str = "") -> str:
        """
        执行单个步骤
        
        参数:
        -------
        step_description: str
            当前步骤的描述/指令
        context: str, optional
            之前步骤的执行结果，用于上下文传递
            默认为空字符串
        
        返回:
        -------
        str: 步骤执行的结果
        
        执行流程:
        -----------
        1. 构造包含步骤描述和上下文的输入消息
        2. 调用内部 Agent 执行
        3. 解析并提取最终结果
        4. 返回结果字符串
        
        错误处理:
        -----------
        捕获所有异常，返回错误信息字符串
        确保单个步骤失败不会导致整个流程中断
        """
        try:
            # 构造输入消息
            # 包含当前步骤描述和历史上下文
            input_message = f"请执行以下步骤:\n{step_description}\n\n这是之前步骤的结果:\n{context}"
            
            # 使用新的 invoke 方式执行 agent
            # LangChain 1.0 推荐使用字典格式的消息参数
            result = self.agent.invoke({
                "messages": [
                    {"role": "user", "content": input_message}
                ]
            })
            
            # 提取最终的回答内容
            # 处理不同的返回格式
            if isinstance(result, dict) and "messages" in result:
                messages = result["messages"]
                if messages and hasattr(messages[-1], 'content'):
                    # 标准消息对象格式
                    return messages[-1].content
                elif messages:
                    # 回退处理
                    return str(messages[-1])
            
            # 其他格式的回退处理
            return str(result)
            
        except Exception as e:
            # 错误处理: 返回错误信息
            return f"执行步骤时出错: {str(e)}"


# =============================================================================
# 第五部分: PlanAndExecuteAgent 主类实现
# =============================================================================

class PlanAndExecuteAgent:
    """
    Plan-and-Execute Agent 主类
    
    【核心职责】
    ------------
    协调 Planner 和 Executor，实现完整的"规划-执行"流程
    
    【执行流程详解】
    ----------------
    
    Phase 1: 规划阶段 (Planning)
    ─────────────────────────────
    输入: 用户问题
    ↓
    调用 planner.plan() 
    ↓
    输出: Plan 对象 (包含步骤列表)
    
    Phase 2: 执行阶段 (Execution)
    ─────────────────────────────
    初始化: context = "", results = []
    
    对于每个 step in plan.steps:
        ↓
        调用 executor.execute_step(step.description, context)
        ↓
        收集结果 → 添加到 results
        ↓
        更新 context (累积历史结果)
        ↓
        输出执行进度
    
    Phase 3: 总结阶段 (Summarization)
    ─────────────────────────────────
    输入: 原始问题 + 完整执行过程 (context)
    ↓
    调用 LLM 生成最终答案
    ↓
    输出: 结构化的结果字典
    
    【结果数据结构】
    ----------------
    返回的字典包含:
    {
        "input": 原始用户输入,
        "plan": Plan对象（完整计划）,
        "intermediate_steps": 中间结果列表,
        "final_answer": LLM生成的最终答案
    }
    """
    
    def __init__(self, planner: Planner, executor: Executor):
        """
        初始化 Plan-and-Execute Agent
        
        参数:
        -------
        planner: Planner
            任务规划器实例
        executor: Executor
            步骤执行器实例
        """
        self.planner = planner
        self.executor = executor

    def run(self, input_str: str) -> Dict[str, Any]:
        """
        运行整个 Plan-and-Execute 流程
        
        参数:
        -------
        input_str: str
            用户的原始问题或任务描述
        
        返回:
        -------
        Dict[str, Any]: 包含完整执行过程和结果的字典
        
        详细说明:
        -----------
        本方法是整个框架的核心入口，实现了完整的三阶段流程
        包含详细的控制台输出，便于调试和监控执行进度
        """
        # ═══════════════════════════════════════════════════════════════════════
        # Phase 1: 制定计划
        # ═══════════════════════════════════════════════════════════════════════
        print("🔧 正在制定计划...")
        plan = self.planner.plan(input_str)
        
        # 验证计划有效性
        if not plan.steps:
            return {"error": "无法生成有效的计划"}

        # 输出计划详情
        print(f"📋 计划已生成，共 {len(plan.steps)} 个步骤:")
        for i, step in enumerate(plan.steps, 1):
            print(f"  {i}. {step.description}")

        # ═══════════════════════════════════════════════════════════════════════
        # Phase 2: 依次执行步骤
        # ═══════════════════════════════════════════════════════════════════════
        context = ""      # 累积的上下文信息
        results = []      # 每个步骤的结果列表
        
        for i, step in enumerate(plan.steps):
            # 输出执行进度
            print(f"\n⚡ 正在执行步骤 {i+1}/{len(plan.steps)}: {step.description}")
            
            # 执行当前步骤
            result = self.executor.execute_step(step.description, context)
            
            # 收集结果
            results.append(result)
            
            # 更新上下文（累积历史结果）
            context += f"\n步骤 {i+1} 的结果: {result}"
            
            # 输出执行结果
            print(f"✅ 步骤 {i+1} 完成，结果: {result}")

        # ═══════════════════════════════════════════════════════════════════════
        # Phase 3: 生成最终答案
        # ═══════════════════════════════════════════════════════════════════════
        print("\n🎯 正在生成最终答案...")
        
        # 构建总结提示词
        final_prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个总结专家。你的任务是根据提供的步骤和结果，给出针对原始问题的最终答案。"),
            ("human", "原始问题: {input}\n\n执行过程和结果:\n{context}\n\n请给出最终答案:")
        ])
        
        # 使用管道操作符构建处理链
        final_chain = final_prompt | self.planner.llm
        
        # 调用 LLM 生成最终答案
        final_response = final_chain.invoke({
            "input": input_str,
            "context": context
        })
        
        # 提取最终答案内容
        final_answer = final_response.content if hasattr(final_response, 'content') else str(final_response)
        
        # 返回完整结果
        return {
            "input": input_str,
            "plan": plan,
            "intermediate_steps": results,
            "final_answer": final_answer
        }


# =============================================================================
# 第六部分: 便捷工厂函数
# =============================================================================

def create_plan_and_execute_agent(tools: List[BaseTool], **kwargs) -> PlanAndExecuteAgent:
    """
    创建一个 Plan-and-Execute Agent 的便捷函数
    
    【设计目的】
    ------------
    提供简洁的API接口，隐藏内部组件初始化的复杂性
    用户只需提供工具列表，即可快速创建可用的Agent
    
    参数:
    -------
    tools: List[BaseTool]
        Agent可以使用的工具列表
        每个工具应该是 langchain_core.tools.BaseTool 的子类实例
    
    **kwargs: dict
        额外的配置参数（预留扩展）
        当前版本暂未使用，为未来功能扩展预留
    
    返回:
    -------
    PlanAndExecuteAgent: 配置完成的Agent实例
    
    使用示例:
    -----------
    >>> from langchain_core.tools import Tool
    >>> tools = [
    ...     Tool(name="Search", func=search_func, description="搜索工具"),
    ...     Tool(name="Calc", func=calc_func, description="计算工具")
    ... ]
    >>> agent = create_plan_and_execute_agent(tools)
    >>> result = agent.run("请搜索北京天气并计算温度差")
    
    实现细节:
    -----------
    1. 获取默认 LLM 实例
    2. 创建 Planner 实例
    3. 创建 Executor 实例（传入工具列表）
    4. 组装成 PlanAndExecuteAgent 返回
    """
    # 获取配置的 LLM 实例
    llm = get_lc_o_ali_model_client()
    
    # 创建规划器
    planner = Planner(llm)
    
    # 创建执行器（传入工具列表）
    executor = Executor(llm, tools)
    
    # 组装并返回完整的Agent
    return PlanAndExecuteAgent(planner, executor)