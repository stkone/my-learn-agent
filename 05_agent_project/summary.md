# 命理机器人系统架构深度解析

## 一、项目概述

命理机器人是一个基于 **LangChain 0.3 + FastAPI + RAG** 的智能命理问答系统。该系统以"陈玉楼大师"这一角色为载体，融合了中国传统命理文化（八字测算、周公解梦、摇卦占卜、风水知识）与现代AI技术，提供了一个具备多轮对话能力、情绪感知能力和工具调用能力的智能Agent。

本项目的核心价值在于展示了如何构建一个**生产级的垂直领域AI Agent**：从角色人设设计、多工具编排、RAG知识增强到会话状态管理，形成了一套完整的工程实践方案。

---

## 二、系统架构设计

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              用户交互层                                       │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────┐  │
│  │   聊天界面    │    │  八字测算表单 │    │  解梦表单    │    │ 摇卦按钮   │  │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘    └─────┬─────┘  │
│         │                   │                   │                  │        │
│         └───────────────────┴───────────────────┴──────────────────┘        │
│                                     │                                        │
│                              HTTP POST /chat                                 │
│                                     │                                        │
└─────────────────────────────────────┼────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              服务层 (FastAPI)                                │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                         Master 类 (Agent核心)                        │    │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌────────────┐  │    │
│  │  │  情绪识别链  │  │  系统提示词  │  │  工具集合   │  │ 记忆管理   │  │    │
│  │  │emotion_chain│  │   SYSTEM    │  │   tools     │  │  memory    │  │    │
│  │  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └─────┬──────┘  │    │
│  │         └─────────────────┴─────────────────┴───────────────┘       │    │
│  │                              │                                       │    │
│  │                    ┌─────────┴──────────┐                            │    │
│  │                    │  create_tool_calling_agent                      │    │
│  │                    │  (LangChain 0.3 Agent工厂)                      │    │
│  │                    └─────────┬──────────┘                            │    │
│  │                              │                                       │    │
│  │                    ┌─────────┴──────────┐                            │    │
│  │                    │   AgentExecutor     │                            │    │
│  │                    │  (执行引擎+记忆管理)  │                            │    │
│  │                    └─────────┬──────────┘                            │    │
│  │                              │                                       │    │
│  │                         invoke(query)                                │    │
│  └──────────────────────────────┼───────────────────────────────────────┘    │
│                                 │                                            │
│  ┌──────────────────────────────┼───────────────────────────────────────┐    │
│  │                              ▼                                       │    │
│  │  ┌──────────────────────────────────────────────────────────────┐   │    │
│  │  │              /add_urls 知识库扩展接口                          │   │    │
│  │  │  WebBaseLoader → TextSplitter → Qdrant向量数据库              │   │    │
│  │  └──────────────────────────────────────────────────────────────┘   │    │
│  └────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              工具层 (Tools)                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │ serp_search  │  │get_info_from │  │ bazi_cesuan  │  │   yaoyigua   │     │
│  │  (实时搜索)   │  │  _local_db   │  │   (八字测算)  │  │   (摇卦占卜)  │     │
│  │  SerpAPI     │  │   (RAG检索)   │  │  缘分居API   │  │  缘分居API   │     │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘     │
│                                                                              │
│  ┌──────────────┐                                                           │
│  │   jiemeng    │                                                           │
│  │   (周公解梦)  │                                                           │
│  │  缘分居API   │                                                           │
│  └──────────────┘                                                           │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              基础设施层                                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │  阿里百炼    │  │   Redis      │  │   Qdrant     │  │   Loguru     │     │
│  │   LLM模型    │  │  会话存储    │  │  向量数据库   │  │   日志系统   │     │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 核心组件职责


| 组件           | 职责                                              | 技术实现                                           |
| -------------- | ------------------------------------------------- | -------------------------------------------------- |
| **Master类**   | Agent核心控制器，封装角色人设、情绪状态、工具编排 | LangChain AgentExecutor + 自定义SYSTEM提示词       |
| **情绪识别链** | 分析用户输入情绪，动态调整回复风格                | emotion_chain：LLM Chain → 情绪标签 → MOODS配置  |
| **工具集合**   | 5个专业工具覆盖命理全场景                         | @tool装饰器 + 外部API集成                          |
| **记忆系统**   | 跨轮次对话上下文保持                              | RedisChatMessageHistory + ConversationBufferMemory |
| **RAG系统**    | 本地风水知识库检索                                | Qdrant向量库 + MMR检索策略                         |

---

## 三、核心流程深度解析

### 3.1 用户请求处理全流程

```mermaid
flowchart TD
    A[用户输入] --> B{session_id存在?}
    B -- 否 --> C[生成新session_id]
    B -- 是 --> D[复用现有session_id]
    C --> E[创建RedisChatMessageHistory]
    D --> E
    E --> F[实例化Master类]
    F --> G[emotion_chain情绪识别]
    G --> H[更新SYSTEM提示词中的emotion变量]
    H --> I[AgentExecutor.invoke]
    I --> J{需要工具调用?}
    J -- 是 --> K[执行对应Tool]
    K --> L[Tool结果注入agent_scratchpad]
    L --> I
    J -- 否 --> M[生成最终回复]
    M --> N[返回JSON响应]
    N --> O[前端展示]
```

### 3.2 Master类初始化流程

Master类是系统的核心控制器，其`__init__`方法完成了以下关键初始化：

**第一步：角色人设定义（SYSTEM提示词）**

```python
self.SYSTEM = """你是一个非常厉害的算命先生，你叫陈玉楼人称陈大师。
以下是你的个人设定:
1. 你精通阴阳五行，能够算命、紫薇斗数、姓名测算、占卜凶吉，看命运八字等。
2. 你大约60岁左右，过去曾是湘西一带赫赫有名的土匪头子...
5. 如果要调用工具, 请切记在一次的对话中只能调用一次...
6. 你只使用繁体中文来作答，否则你将受到惩罚。
"""
```

**设计要点**：

- **角色沉浸感**：通过详细的人物背景（年龄、经历、朋友圈）增强角色真实感
- **行为约束**：明确限制一次对话只能调用一次工具，避免无限循环
- **输出规范**：强制繁体中文输出，保持角色一致性
- **安全兜底**："天机不可泄露"、"天下之大非人力所能尽知"作为无结果时的标准回复

**第二步：情绪状态机配置**

```python
self.MOODS = {
    "default": {"roleSet": "...", "voiceStyle": "chat"},
    "upbeat": {"roleSet": "...", "voiceStyle": "advertyisement_upbeat"},
    "angry": {"roleSet": "...", "voiceStyle": "angry"},
    "depressed": {"roleSet": "...", "voiceStyle": "upbeat"},
    "friendly": {"roleSet": "...", "voiceStyle": "friendly"},
    "cheerful": {"roleSet": "...", "voiceStyle": "cheerful"},
}
```

**设计要点**：

- **情绪维度覆盖**：正面(upbeat/cheerful)、负面(angry/depressed)、中性(default/friendly)
- **动态提示词注入**：通过`{emotion}`占位符在SYSTEM中动态替换角色设定
- **语音风格分离**：为未来TTS语音合成预留扩展点

**第三步：Prompt模板组装**

```python
self.prompt = ChatPromptTemplate.from_messages([
    ("system", self.SYSTEM.format(emotion=self.MOODS[self.emotion]['roleSet'])),
    MessagesPlaceholder(variable_name=self.MEMORY_KEY),  # 历史对话注入点
    ("human", "用户的最新问题是：{input}..."),
    MessagesPlaceholder(variable_name='agent_scratchpad'),  # 工具中间结果注入点
])
```

**关键设计**：

- **双占位符机制**：`chat_history`承载用户-AI对话历史，`agent_scratchpad`承载工具调用轨迹
- **LangChain 0.3特性**：`MessagesPlaceholder`是动态消息注入的核心机制

**第四步：记忆系统初始化**

```python
memory = ConversationBufferMemory(
    llm=self.chatmodel,
    human_prefix="用户",
    ai_prefix="陈大师",
    memory_key=self.MEMORY_KEY,
    output_key="output",
    return_messages=True,
    chat_memory=RedisChatMessageHistory(url=REDIS_URL, session_id=session_id, ttl=600)
)
```

**设计要点**：

- **Redis持久化**：会话数据跨进程共享，支持分布式部署
- **TTL过期机制**：600秒无活动自动清理，防止内存泄漏
- **前缀定制**：human_prefix/ai_prefix增强日志可读性

**第五步：Agent与Executor组装**

```python
agent = create_tool_calling_agent(self.chatmodel, tools=tools, prompt=self.prompt)
self.agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    verbose=True
)
```

**架构意义**：

- **create_tool_calling_agent**：LangChain 0.3专为Function Calling优化的Agent工厂
- **AgentExecutor**：封装了"LLM决策→工具执行→结果反馈→循环判断"的完整流程

### 3.3 情绪识别链（emotion_chain）详解

```python
def emotion_chain(self, query:str):
    prompt = """根据用户的输入判断用户的情绪，回应的规则如下：
    1. 如果用户输入的内容偏向于负面情绪，只返回"depressed"...
    9. 只返回英文，不允许有换行符等其他内容...
    用户输入的内容是：{query}"""
    chain = ChatPromptTemplate.from_template(prompt) | self.chatmodel | StrOutputParser()
    result = chain.invoke({"query":query})
    self.emotion = result
    return result
```

**设计深度解析**：

1. **链式调用范式**：`PromptTemplate | LLM | OutputParser` 是LangChain 0.3的核心抽象
2. **强制约束设计**：
   - "只返回英文" → 确保与MOODS字典key匹配
   - "不允许有换行符" → 防止格式污染
   - "否则将受到惩罚" → 通过负面强化提升遵从性
3. **分类策略**：9条规则覆盖情绪、礼貌度、场景（旅游）多维度

### 3.4 工具层架构

系统定义了5个专业工具，覆盖命理咨询全场景：


| 工具名                     | 触发条件          | 数据源       | 特殊处理                 |
| -------------------------- | ----------------- | ------------ | ------------------------ |
| **serp_search**            | 实时信息/未知概念 | SerpAPI      | 结果格式化，取前5条      |
| **get_info_from_local_db** | 办公室风水问题    | Qdrant向量库 | MMR检索策略              |
| **bazi_cesuan**            | 八字测算请求      | 缘分居API    | LLM参数抽取 → API调用   |
| **yaoyigua**               | 占卜抽签请求      | 缘分居API    | 直接调用                 |
| **jiemeng**                | 解梦请求          | 缘分居API    | LLM关键词提取 → API调用 |

**工具设计模式分析**：

**模式一：LLM参数抽取 + 外部API（bazi_cesuan）**

```python
@tool
def bazi_cesuan(query: str):
    # Step1: 定义参数抽取Prompt，要求LLM从自然语言提取结构化参数
    prompt = ChatPromptTemplate.from_template("""
        你是一个参数查询助手，根据用户输入内容找出相关的参数并按json格式返回。
        JSON字段如下：-"api_key":"{api_key}", - "name":"姓名", ...
    """)
    # Step2: 使用JsonOutputParser强制输出JSON
    parser = JsonOutputParser()
    # Step3: 执行链
    chain = prompt | get_lc_ali_model_client(streaming=False) | parser
    data = chain.invoke({"query": query, "api_key": YUANFENJU_API_KEY})
    # Step4: 调用外部API
    result = requests.post(url, data=data)
```

**模式价值**：

- 解决自然语言到结构化API参数的转换鸿沟
- 复用LLM的语义理解能力，无需写复杂正则

**模式二：LLM关键词提取 + 外部API（jiemeng）**

```python
@tool
def jiemeng(query: str):
    # 梦境描述通常很长，需要提取核心关键词
    prompt = PromptTemplate.from_template("根据内容提取1个关键词，只返回关键词...")
    keyword = LLM.invoke(prompt.invoke({"topic": query}))
    result = requests.post(url, data={"title_zhougong": keyword})
```

**模式价值**：

- 解决长文本到短关键词的压缩需求
- 提升外部API的匹配准确率

**模式三：RAG检索（get_info_from_local_db）**

```python
@tool
def get_info_from_local_db(query: str):
    client = Qdrant(QdrantClient(path="./local_qdrand"), "local_documents", get_lc_ali_embeddings())
    retriever = client.as_retriever(search_type="mmr")  # MMR = Maximal Marginal Relevance
    result = retriever.get_relevant_documents(query)
    return result
```

**MMR检索策略深度解析**：

- **目标**：在保证相关性的同时，最大化结果多样性
- **公式**：`MMR = λ * Sim(query, doc) - (1-λ) * max Sim(doc, selected_docs)`
- **场景适配**：风水知识库中，用户问"办公室布局"，MMR可避免返回多条雷同内容

---

## 四、关键技术决策分析

### 4.1 为什么选择LangChain 0.3？


| 维度          | LangChain 0.3选择            | 与1.0对比                        |
| ------------- | ---------------------------- | -------------------------------- |
| **稳定性**    | 生态成熟，文档完善           | 1.0 create_agent API仍在演进     |
| **Agent模式** | AgentExecutor模式经典        | 1.0转向LangGraph架构，学习成本高 |
| **工具定义**  | @tool装饰器简洁              | 1.0工具定义方式变化较大          |
| **记忆管理**  | ConversationBufferMemory成熟 | 1.0记忆机制重构中                |

**迁移建议**：当前项目处于稳定运行阶段，建议待LangChain 1.0生态成熟后再评估迁移。

### 4.2 会话管理设计

```python
# 每个请求独立创建Master实例，但通过Redis共享会话状态
chat_message_history = RedisChatMessageHistory(url=REDIS_URL, session_id=session_id, ttl=600)
master = Master(chat_message_history)
```

**设计权衡**：

- **无状态服务**：每个HTTP请求独立实例化Master，支持水平扩展
- **状态外置**：会话状态存储在Redis，实现跨请求共享
- **TTL清理**：自动过期机制防止僵尸会话

### 4.3 知识库扩展机制

```python
@app.post("/add_urls")
async def add_urls(URL: str):
    loader = WebBaseLoader(URL)
    docs = loader.load()
    docments = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=50).split_documents(docs)
    Qdrant.from_documents(docments, get_lc_ali_embeddings(), path="./local_qdrand", collection_name="local_documents", force_recreate=True)
```

**设计要点**：

- **动态扩展**：运行时通过API添加新知识，无需重启服务
- **文本分块**：800字符chunk + 50字符overlap，平衡粒度与上下文
- **强制重建**：`force_recreate=True`简化更新逻辑，适合小型知识库

---

## 五、前端交互设计

前端采用纯HTML+CSS+JS实现，通过`session_id`实现会话保持：

```javascript
// 生成或获取 session_id
let session_id = localStorage.getItem('session_id');
if (!session_id) {
  session_id = Math.random().toString(36).substr(2, 9);
  localStorage.setItem('session_id', session_id);
}
```

**设计亮点**：

- **无登录设计**：通过localStorage的session_id实现匿名会话
- **多模块入口**：聊天、八字、解梦、摇卦共用同一个`/chat`接口，通过query格式区分

---

## 六、部署架构

项目提供两种Docker部署方案：

**方案一：独立容器（推荐生产环境）**

```bash
docker build -t zhipo-numerology-app .
docker run --name zhipo-numerology -p 8001:8000 zhipo-numerology-app
```

- 应用与Redis分离，便于独立扩展

**方案二：一体化容器（快速体验）**

```bash
docker-compose -p zhipo-numerology up --build
```

- 单容器包含应用+Redis，适合本地测试

---

## 七、工程实践启示

### 7.1 角色化Agent设计原则

1. **人设完整性**：不仅定义"能做什么"，更要定义"是谁"（背景、年龄、经历）
2. **输出一致性**：通过SYSTEM提示词强制输出风格（繁体中文、口头禅）
3. **情绪动态性**：根据用户情绪调整回复风格，提升交互体验

### 7.2 工具设计最佳实践

1. **单一职责**：每个工具只做一件事（搜索、查八字、解梦）
2. **参数自适应**：利用LLM进行自然语言到结构化参数的转换
3. **失败兜底**：外部API失败时返回符合角色设定的错误信息

### 7.3 记忆管理策略

1. **分层存储**：Redis持久化 + ConversationBufferMemory封装
2. **会话隔离**：session_id确保多用户数据不混淆
3. **自动清理**：TTL机制防止存储无限增长

---

## 八、LangChain 0.3 vs 1.0 实现对比

本项目同时提供了 **LangChain 0.3**（`01_numerology`）和 **LangChain 1.0**（`02_numerology_langchain1.0`）两个版本的实现。两个版本在功能上完全一致，但在API导入路径和架构理念上存在差异。

### 8.1 核心差异对比表


| 对比维度           | LangChain 0.3 (`01_numerology`)                                         | LangChain 1.0 (`02_numerology_langchain1.0`)                                    | 影响说明                                                          |
| ------------------ | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| **Agent导入路径**  | `from langchain.agents import AgentExecutor, create_tool_calling_agent` | `from langchain_classic.agents import create_tool_calling_agent, AgentExecutor` | 1.0将经典Agent API迁移至`langchain_classic`子包，体现架构分层理念 |
| **Memory导入路径** | `from langchain.memory import ConversationBufferMemory`                 | `from langchain_classic.memory import ConversationBufferMemory`                 | 1.0重构了记忆系统，经典实现移至`langchain_classic`                |
| **Tool装饰器导入** | `from langchain.agents import tool`                                     | `from langchain_core.tools import tool`                                         | 1.0将`@tool`装饰器下沉至`langchain_core`，强调核心抽象层定位      |
| **架构理念**       | 单一`langchain`包承载全部功能                                           | 功能按层级拆分：`core`/`classic`/`community`                                    | 1.0采用更清晰的模块化设计，降低依赖耦合                           |

### 8.2 代码级差异详解

#### 8.2.1 server.py 导入差异

**LangChain 0.3 版本：**

```python
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.memory import ConversationBufferMemory
```

**LangChain 1.0 版本：**

```python
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_classic.memory import ConversationBufferMemory
```

**设计意图解读：**

- LangChain 1.0 将经典的`AgentExecutor`模式标记为`classic`，表明官方正推动向**LangGraph**架构迁移
- `langchain_classic`作为兼容层存在，保证存量项目平滑过渡
- 新开发项目建议评估LangGraph的**状态机+图编排**模式是否更适合业务场景

#### 8.2.2 mytools.py 工具装饰器差异

**LangChain 0.3 版本：**

```python
from langchain.agents import tool
```

**LangChain 1.0 版本：**

```python
from langchain_core.tools import tool
```

**设计意图解读：**

- `@tool`装饰器作为工具定义的核心抽象，在1.0中被下沉至`langchain_core`
- 这体现了LangChain 1.0的**分层架构理念**：`core`层提供稳定抽象，`classic`/`community`层提供具体实现
- 工具定义逻辑在两个版本中完全一致，体现`core`层的稳定性承诺

### 8.3 版本选择建议


| 场景                 | 推荐版本 | 理由                                      |
| -------------------- | -------- | ----------------------------------------- |
| **生产环境稳定运行** | 0.3      | 生态成熟，文档完善，社区资源丰富          |
| **学习/教学用途**    | 0.3      | 资料丰富，API稳定，降低学习成本           |
| **新项目技术预研**   | 1.0      | 提前适应架构演进方向，LangGraph是未来重点 |
| **存量项目维护**     | 0.3      | 无需重构，风险最低                        |
| **长期技术储备**     | 1.0      | 官方主推方向，新特性优先在1.0发布         |

### 8.4 迁移路径展望

从当前两个版本的差异可以看出，LangChain官方正在推动以下演进：

1. **架构分层化**：`core`/`classic`/`community`三层分离，职责更清晰
2. **Agent范式转移**：从`AgentExecutor`的**命令式循环**向LangGraph的**声明式状态机**迁移
3. **记忆系统重构**：1.0的记忆机制仍在演进中，建议关注官方后续发布

**结论**：当前项目采用LangChain 0.3是合理选择，建议在LangChain 1.0生态完全成熟、LangGraph模式成为主流后再评估全面迁移。

---

## 九、总结

命理机器人项目是一个**垂直领域AI Agent的完整工程范例**，其核心价值在于：

1. **角色化Agent落地**：展示了如何将LLM包装成具有完整人设的专业顾问
2. **多工具编排模式**：通过LangChain 0.3的AgentExecutor实现5个工具的动态调度
3. **RAG与Agent融合**：本地知识库与实时搜索、外部API形成互补的知识体系
4. **生产级部署方案**：Docker多方案、Redis会话管理、日志系统完善
5. **版本对比参考**：同时提供0.3和1.0实现，为技术选型提供实证依据

该项目可作为以下场景的参考实现：

- 垂直领域客服机器人（医疗、法律、教育）
- 角色化娱乐应用（虚拟陪伴、游戏NPC）
- 专业知识问答系统（结合RAG与工具调用）
- LangChain版本迁移评估与技术预研
