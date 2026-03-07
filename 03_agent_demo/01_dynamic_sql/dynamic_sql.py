
"""
基于Function Calling的动态SQL查询Agent实现

核心架构：原生API实现的双阶段Function Calling流程
- 阶段1：LLM根据用户问题生成SQL查询（工具决策）
- 阶段2：本地执行SQL并将结果反馈给LLM生成自然语言回复

与LangChain版本对比：
- 本实现：手动维护messages历史、显式解析tool_calls、手动执行工具函数
- LangChain 0.3：AgentExecutor封装了上述流程，自动管理工具调用链
- LangChain 1.0：create_agent进一步自动化，内置工具执行循环，无需手动处理tool_calls解析与执行
"""
import json

import pymysql

from common_agent.models import get_normal_client, ALI_TONGYI_PLUS_MODEL

# ============================================
# 步骤1: 初始化LLM客户端与数据库连接
# ============================================
# 创建LLM客户端实例，用于与通义千问模型交互
client = get_normal_client()

# ============================================
# 步骤2: 定义数据库Schema与工具描述
# ============================================
# 将DDL语句作为上下文注入到工具描述中，使LLM能够：
# 1. 理解表结构、字段含义、主外键关系
# 2. 生成语法正确的SQL查询
# 3. 避免幻觉（如查询不存在的字段）
#
# 设计要点：
# - 使用标准DDL格式，LLM对此有良好理解
# - 包含COMMENT注释，提供语义信息
# - 明确主外键关系，辅助JOIN查询生成
database_schema_string = """
CREATE TABLE IF NOT EXISTS Classes (
    class_id INT PRIMARY KEY COMMENT '班级的ID编号',
    class_name VARCHAR(100) NOT NULL COMMENT '班级的名称'
) ENGINE=InnoDB COMMENT = '班级表';

CREATE TABLE IF NOT EXISTS Students (
    student_id INT PRIMARY KEY COMMENT '学生的唯一性ID编号',
    name VARCHAR(100) NOT NULL COMMENT '学生姓名',
    class_id INT COMMENT '学生所在班级的ID编号，和班级表中的班级ID编号对应'
) ENGINE=InnoDB COMMENT = '学生表';

CREATE TABLE IF NOT EXISTS Scores (
    score_id INT PRIMARY KEY COMMENT '学生成绩表的唯一性ID编号',
    student_id INT COMMENT '学生个人的ID编号，和学生的唯一性ID编号对应',
    subject VARCHAR(100) NOT NULL COMMENT '考试科目，中文名称标识',
    score FLOAT NOT NULL COMMENT '考试科目的分数'
) ENGINE=InnoDB COMMENT = '学生科目成绩表';
"""
# ============================================
# 步骤3: 建立数据库连接
# ============================================
# 前置条件：需先运行db_init.py初始化数据库和表数据
# 生产环境注意：应使用连接池管理，避免每次请求新建连接
connection = pymysql.connect(
    host='127.0.0.1',
    port=13306,
    user='root',
    password='123456',
    database='ALLLM',
    charset='utf8mb4'  # 显式指定字符集，避免中文乱码
)

cursor = connection.cursor()

# ============================================
# 步骤4: 定义LLM交互函数（核心决策层）
# ============================================
def get_sql_completion(messages, model=ALI_TONGYI_PLUS_MODEL):
    """
    调用LLM生成SQL查询或自然语言回复

    执行流程：
    1. 将messages历史（含用户问题、工具执行结果）发送给LLM
    2. LLM根据上下文决定：
       - 如需查询：生成tool_calls，指定调用ask_database工具
       - 如已获取数据：直接生成自然语言回复

    工具定义说明：
    - name: ask_database —— 函数标识名，LLM通过此名触发调用
    - description: 功能描述，帮助LLM理解何时使用该工具
    - parameters.query: SQL查询参数，通过f-string注入database_schema_string
      使LLM在生成SQL时能参考表结构

    与LangChain对比：
    - 本实现：手动构建tools JSON Schema，显式处理response.choices[0].message
    - LangChain 0.3: @tool装饰器自动生成Schema，AgentExecutor管理调用链
    - LangChain 1.0: create_agent内置工具绑定，自动处理tool_calls解析与执行
    """
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,  # 确定性输出，保证SQL生成一致性
        tools=[{
            "type": "function",
            "function": {
                "name": "ask_database",
                "description": "查询数据库的函数。输出是数据库中表的记录",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": f"""
                            一个SQL查询，这个SQL查询提取信息以回答用户的问题。
                            SQL应该使用这个数据库架构来编写:
                            {database_schema_string}
                            SQL查询查询应以纯文本形式返回，而不是JSON格式。
                            查询应仅包含MySQL支持的语法.
                            """,
                        }
                    },
                    "required": ["query"],
                }
            }
        }],
    )
    return response.choices[0].message

# ============================================
# 步骤5: 定义工具函数（本地执行层）
# ============================================
def ask_database(query):
    """
    执行SQL查询并返回结果

    安全说明：
    - 本示例假设用户输入已通过LLM过滤（LLM应生成只读查询）
    - 生产环境应增加SQL注入防护（如使用参数化查询、只读权限账户）
    - 建议添加查询白名单限制（如禁止DROP/DELETE/UPDATE等写操作）

    与LangChain对比：
    - 本实现：手动调用cursor.execute，显式处理结果
    - LangChain 0.3: 工具函数被AgentExecutor自动调用，通过@tool装饰器注册
    - LangChain 1.0: create_agent通过tools参数接收工具列表，
      内置执行循环自动调用工具，无需开发者手动编写执行逻辑
    """
    cursor.execute(query)
    records = cursor.fetchall()
    return records


# ============================================
# 步骤6: 主执行流程（双阶段Function Calling）
# ============================================
# 阶段1：首次调用LLM，获取工具调用请求
prompt = "查询一班的学生数学成绩是多少？"
messages = [
    {"role": "system", "content": "基于表回答用户问题"},
    {"role": "user", "content": prompt}
]

# 第一次LLM调用：LLM分析用户问题，决定调用ask_database工具生成SQL
response = get_sql_completion(messages)
messages.append(response)  # 将LLM的响应（含tool_calls）加入历史

# 阶段2：解析tool_calls，本地执行SQL，将结果反馈给LLM
if response.tool_calls is not None:
    tool_call = response.tool_calls[0]
    if tool_call.function.name == "ask_database":
        # 解析LLM生成的SQL参数
        arguments = tool_call.function.arguments
        args = json.loads(arguments)
        print("====SQL====")
        print(args["query"])

        # 本地执行SQL查询（安全边界：模型只生成参数，不直接执行代码）
        result = ask_database(args["query"])
        print("====MySQL数据库查询结果====")
        print(result)

        # 将工具执行结果以特定格式追加到messages
        # role="tool" 是OpenAI Function Calling协议的标准格式
        messages.append({
            "tool_call_id": tool_call.id,  # 关联对应的tool_call
            "role": "tool",
            "name": "ask_database",
            "content": str(result)
        })

        # 第二次LLM调用：LLM基于查询结果生成自然语言回复
        response = get_sql_completion(messages)
        print("====最终回复====")
        print(response.content)

# ============================================
# LangChain 1.0 对比说明
# ============================================
"""
【结论】LangChain 1.0 中已无需手动在本地直接执行函数，框架会自动处理。

LangChain 1.0 的 create_agent 提供了完全自动化的工具执行机制：

1. 自动化程度对比：
   ┌────────────────────┬─────────────────────────────┬────────────────────────────────┐
   │      实现方式       │        工具执行方式          │          开发者工作             │
   ├────────────────────┼─────────────────────────────┼────────────────────────────────┤
   │ 本原生实现          │ 手动解析tool_calls并执行     │ 需编写完整的执行循环逻辑         │
   │ LangChain 0.3       │ AgentExecutor自动调用        │ 定义工具函数，框架管理调用链     │
   │ LangChain 1.0       │ create_agent内置执行循环      │ 仅需提供tools列表，完全自动化    │
   └────────────────────┴─────────────────────────────┴────────────────────────────────┘

2. LangChain 1.0 代码示例：
   ```python
   from langchain.agents import create_agent

   agent = create_agent(
       model="gpt-4",
       tools=[ask_database],  # 只需注册工具
       system_prompt="基于表回答用户问题"
   )

   # 框架自动完成：
   # - 解析用户意图 → 生成tool_calls → 执行SQL → 将结果反馈给LLM → 生成回复
   result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
   ```

3. LangChain 1.0 核心改进点：
   - 内置 Agent Loop：自动处理模型调用→工具选择→工具执行→结果反馈的循环
   - Middleware 支持：可在工具执行前后插入自定义逻辑（如权限校验、日志记录）
   - 持久化与流式：基于LangGraph内置checkpoining和流式输出
   - 无需手动维护messages历史：框架自动管理对话上下文

4. 迁移建议：
   - 教学/学习场景：保留原生实现，透彻理解Function Calling底层机制
   - 生产开发场景：优先使用LangChain 1.0的create_agent，减少样板代码
   - 高安全要求场景：在LangChain 1.0基础上通过Middleware实现白名单校验
"""