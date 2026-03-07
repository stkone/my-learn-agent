"""
原生 OpenAI API 函数调用（Function Calling）示例

本文件演示如何使用原生 OpenAI 兼容 API 实现函数调用功能。
与 LangChain 封装相比，原生 API 提供了更底层的控制，但也需要手动处理更多细节。

核心概念：
- Function Calling: 大模型根据用户输入，决定调用哪个外部函数及参数
- Tools Schema: 使用 JSON Schema 描述函数签名，供模型理解
- 消息循环: 需要两次 API 调用完成一次完整的函数调用流程

完整调用流程：
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  用户提问    │────▶│  第一次API   │────▶│  本地执行    │────▶│  第二次API   │
│             │     │  请求工具    │     │  函数       │     │  生成回复    │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                           │                   │                   │
                           ▼                   ▼                   ▼
                    返回tool_calls      返回执行结果         返回自然语言
                    （函数名+参数）      （JSON格式）          回复
"""

import pandas as pd
import json
from io import StringIO

# ============================================
# 1. 初始化模型客户端
# ============================================
# 使用原生 OpenAI 客户端（阿里通义千问兼容模式）
# 注意：这里使用 get_normal_client() 而非 LangChain 封装的版本
# 返回的是原生 OpenAI 客户端，可直接调用 chat.completions.create()
from common_agent.models import get_normal_client, ALI_TONGYI_MAX_MODEL

client = get_normal_client()


# ============================================
# 2. 准备样例数据
# ============================================
# 创建包含多种数据类型的 DataFrame，模拟真实业务数据
df_complex = pd.DataFrame({
    'Name': ['Alice', 'Bob', 'Charlie'],
    'Age': [25, 30, 35],
    'Salary': [50000.0, 100000.5, 150000.75],
    'IsMarried': [True, False, True]
})
print("样例数据：")
print(df_complex)

# 将 DataFrame 转换为 JSON 字符串（orient='split' 格式）
# split 格式：{"columns": [...], "index": [...], "data": [...]}
# 优势：数据类型保留完整，传输效率高
df_complex_json = df_complex.to_json(orient='split')


# ============================================
# 3. 定义业务函数
# ============================================
# 该函数将被大模型调用，实现数据计算逻辑
def calculate_total_age_from_split_json(input_json):
    """
    从 JSON 格式字符串中解析 DataFrame，计算年龄总和。
    
    设计要点：
    - 输入输出均为 JSON 字符串，便于网络传输
    - 使用 StringIO 包装，兼容 pandas.read_json 接口
    - 返回结构化 JSON，方便下游处理
    
    Args:
        input_json (str): orient='split' 格式的 DataFrame JSON 字符串
        
    Returns:
        str: JSON 格式字符串 {"total_age": "90"}
    """
    print("[函数被调用] calculate_total_age_from_split_json")
    # 解析 JSON 字符串为 DataFrame
    df = pd.read_json(StringIO(input_json), orient='split')
    # 执行聚合计算
    total_age = df['Age'].sum()
    # 返回标准化 JSON 结果
    return json.dumps({"total_age": str(total_age)})


# 本地测试：验证函数逻辑正确性
result = calculate_total_age_from_split_json(df_complex_json)
print("本地函数测试结果:", result)


# ============================================
# 4. 构建函数仓库（Function Repository）
# ============================================
# 设计模式：使用字典映射函数名到函数对象
# 优势：
#   - 解耦：大模型只返回函数名字符串，不直接调用函数
#   - 安全：避免大模型输出被直接执行（防止提示词注入攻击）
#   - 扩展：易于添加新函数，只需在字典中注册
#
# 安全注意：
#   永远不要将大模型返回的函数名直接作为代码执行！
#   必须通过白名单（此字典）验证后再调用。

function_repository = {
    "calculate_total_age_from_split_json": calculate_total_age_from_split_json,
}


# ============================================
# 5. 第一次 API 调用：请求函数调用
# ============================================
# 构建消息列表，包含系统提示和用户问题
# 将数据集直接嵌入 system message，让模型了解上下文

messages = [
    {
        "role": "system",
        "content": "你是一位优秀的数据分析师, 现在有这样一个数据集input_json：%s，数据集以JSON形式呈现" % df_complex_json
    },
    {
        "role": "user",
        "content": "请在数据集input_json上执行计算所有人年龄总和"
    }
]

# API 调用参数深度解析：
#   - model: 使用的模型版本
#   - messages: 对话历史（OpenAI 标准格式）
#   - tools: 可用工具列表，使用 JSON Schema 描述
#   - tool_choice: 工具选择策略
#       "auto": 模型自行决定是否调用（推荐）
#       "none": 不调用任何工具
#       {"type": "function", "function": {"name": "xxx"}}: 强制调用指定工具

response = client.chat.completions.create(
    model=ALI_TONGYI_MAX_MODEL,
    messages=messages,
    tools=[{
        "type": "function",  # 固定值，表示这是一个函数工具
        "function": {
            # name: 函数唯一标识，必须与 function_repository 中的 key 一致
            "name": "calculate_total_age_from_split_json",
            # description: 函数功能描述，帮助模型理解何时调用
            # 【关键】描述质量直接影响模型调用准确率！
            "description": "计算年龄总和的函数，会从给定的JSON格式字符串中解析出DataFrame，计算所有人的年龄总和，并以JSON格式返回结果。",
            # parameters: JSON Schema 格式，描述函数参数结构
            "parameters": {
                "type": "object",  # 固定值，表示参数是对象类型
                "properties": {
                    "input_json": {
                        "type": "string",
                        "description": "包含待计算年龄总和的数据集",
                    },
                },
                "required": ["input_json"],  # 必需参数列表
            }
        }
    }],
    tool_choice="auto"
)

print('\n=== 第一次 API 调用结果 ===')
print('发送给大模型的消息: ', messages)
print('大模型的完整应答:  ', response)
print('大模型的消息内容:  ', response.choices[0].message)


# ============================================
# 6. 解析模型响应，提取函数调用信息
# ============================================
# response.choices[0].message 可能包含：
#   - content: 文本回复（当不调用工具时）
#   - tool_calls: 工具调用列表（当需要调用工具时）
#
# tool_calls 结构：
#   - id: 唯一标识，后续需要回传
#   - type: "function"
#   - function:
#       - name: 要调用的函数名
#       - arguments: JSON 字符串，包含参数键值对

# 提取函数名
function_name = response.choices[0].message.tool_calls[0].function.name
print('\n=== 函数调用解析 ===')
print('大模型选择的函数名: ', function_name)

# 解析参数（注意：arguments 是 JSON 字符串，需要解析）
function_args = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
print('大模型生成的参数:', function_args)

# 提取 tool_call_id（必须在后续消息中原样返回）
tool_calls_id = response.choices[0].message.tool_calls[0].id
print('Tool Call ID: ', tool_calls_id)


# ============================================
# 7. 本地执行函数
# ============================================
# 安全调用流程：
# 1. 从白名单（function_repository）获取函数
# 2. 使用 ** 解包参数调用
# 3. 捕获异常，防止函数执行错误导致程序崩溃

local_function_call = function_repository[function_name]
print('\n=== 本地函数执行 ===')
print('准备调用的本地函数: ', local_function_call)

function_response = local_function_call(**function_args)
print('本地函数执行结果:', function_response)


# ============================================
# 8. 构建第二次 API 调用的消息
# ============================================
# 消息拼接规则（必须严格遵循）：
# 
# 第1步：追加模型的 tool_calls 消息
#   role: "assistant"
#   content: null（或空）
#   tool_calls: [...] （模型返回的完整 tool_calls 对象）
#
# 第2步：追加工具执行结果消息
#   role: "tool"
#   name: 函数名
#   tool_call_id: 对应 tool_call 的 id
#   content: 函数返回结果（字符串）

# 追加模型响应消息
messages.append(response.choices[0].message)
print('\n=== 消息拼接过程 ===')
print('追加模型响应后: ', messages)

# 追加工具执行结果消息
messages.append({
    "role": "tool",           # 固定值，表示这是工具执行结果
    "name": function_name,    # 函数名
    "tool_call_id": tool_calls_id,  # 必须与 tool_calls 中的 id 匹配
    "content": function_response    # 函数返回的 JSON 字符串
})

print('追加函数结果后: ', messages)


# ============================================
# 9. 第二次 API 调用：生成最终回复
# ============================================
# 此时消息历史包含：
#   system + user + assistant(tool_calls) + tool(result)
# 
# 模型会根据工具执行结果，生成自然语言回复给用户

final_response = client.chat.completions.create(
    model=ALI_TONGYI_MAX_MODEL,
    messages=messages,
)

print('\n=== 最终结果 ===')
print('Answer: ', final_response.choices[0].message.content)


# ============================================
# 扩展思考：
# ============================================
# 1. 与 LangChain 的对比：
#    本文件展示的是"手动模式"，需要自行处理：
#    - 消息格式转换
#    - Tool 调用解析
#    - 消息历史管理
#    
#    LangChain 封装后：
#    - @tool 装饰器自动生成 Schema
#    - AgentExecutor 自动处理调用循环
#    - ConversationBufferMemory 自动管理历史
#
# 2. 生产环境考虑：
#    - 错误处理：函数执行失败、API 超时、JSON 解析错误
#    - 并发安全：多用户场景下的消息隔离
#    - Token 控制：长对话历史可能导致超出模型上下文限制
