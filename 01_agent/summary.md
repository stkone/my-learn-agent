



# LangChain 0.3 Agent 核心实现解析与演进对比

## 一、核心文件内容总结

### 1. 基础Agent实现 (01_the_first_agent.py)

该文件展示了LangChain 0.3版本中基础Agent的构建流程：

```python
# 1. 定义提示模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个AI助手"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),  # Agent中间推理过程
])

# 2. 初始化LLM
llm = get_lc_o_ali_model_client()

# 3. 定义工具
@tool
def magic_function(input: int) -> int:
    """模拟工具函数：将输入数字加2"""
    return input + 2

# 4. 创建Agent和执行器
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# 5. 运行测试
result = agent_executor.invoke({"input": "magic_function(3)的值是多少？"})
```

### 2. 带记忆功能的Agent (02_agent_with_memory.py)

该文件在基础Agent上增加了记忆功能，实现多轮对话上下文保持：

```python
# 1. 配置记忆组件
memory = ConversationBufferMemory(
    memory_key="chat_history",  # 在prompt中引用的key
    return_messages=True  # 返回消息对象列表
)

# 2. 构建包含记忆占位符的提示模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个AI助手，可以调用工具帮助用户解决问题。"),
    ("placeholder", "{chat_history}"),  # 记忆占位符
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# 3. 创建绑定记忆的Agent执行器
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    memory=memory  # 绑定记忆组件
)

# 4. 多轮对话测试
agent_executor.invoke({"input": "你好，我叫云帆"})  # 第一轮
agent_executor.invoke({"input": "我是谁？"})       # 第三轮验证记忆
```

## 二、关键参数深度解析

### 1. Agent架构相关参数

| 参数 | 作用 | 说明 |
|------|------|------|
| `agent_scratchpad` | Agent推理链占位符 | 自动记录"Thought→Action→Observation"的推理过程，是多步推理的关键 |
| `create_tool_calling_agent` | 创建工具调用型Agent | 采用function calling机制，输出结构化JSON而非文本解析，更可靠 |
| `AgentExecutor.verbose` | 调试开关 | 设置为True时打印详细执行日志，展示Agent思考过程，开发必备 |

### 2. 记忆组件参数

| 参数 | 作用 | 适用场景 |
|------|------|------|
| `memory_key="chat_history"` | 记忆引用键名 | 必须与prompt模板中的占位符名称一致，是记忆注入的桥梁 |
| `return_messages=True` | 返回消息对象格式 | 设为True时返回BaseMessage对象列表，与ChatPromptTemplate完美配合 |
| `ConversationBufferMemory` | 全量记忆保存 | 适合短对话，但长对话会超出token限制 |
| `ConversationBufferWindowMemory(k=5)` | 窗口记忆 | 仅保留最近5轮对话，平衡上下文与token消耗 |
| `handle_parsing_errors` | 错误处理策略 | 防止因工具调用格式错误导致整个流程中断 |

### 3. 工具定义参数

| 参数 | 作用 | 最佳实践 |
|------|------|----------|
| `@tool` 装饰器 | 函数转工具 | 自动解析函数签名、docstring和类型注解，生成工具元数据 |
| docstring格式 | LLM工具选择依据 | 需包含清晰的功能描述、Args参数说明和Returns返回值说明 |
| 工具命名 | 语义化识别 | 使用描述性强的名字，如`search_web`优于`tool1` |

## 三、LangChain 0.3 与 1.0 版本的核心区别

### 1. 架构设计演进

| 维度 | LangChain 0.3 | LangChain 1.0+ |
|------|---------------|----------------|
| **组件关系** | 显式组合模式`AgentExecutor(agent, tools, memory)` | 深度集成架构记忆与Agent内核融合 |
| **接口设计** | 多组件协作需手动连接Agent/Tools/Memory | 统一入口`create_agent(tools=..., memory=...)` |
| **执行流程** | 分离式设计Agent负责决策，Executor负责执行 | 流水线优化减少中间状态传递开销 |

### 2. 关键API变化

```python
# LangChain 0.3 (示例中的代码)
agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, memory=memory)

# LangChain 1.0+ (概念性对比)
agent = create_react_agent(
    model=llm,
    tools=tools,
    checkpointer=memory,  # 内置状态管理
    system_prompt="你是一个AI助手"
)
```

