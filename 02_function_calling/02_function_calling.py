"""
函数名称映射实验：验证函数名是否必须与代码中的函数名一致

本文件回答一个关键问题：
"传给大模型的函数名称（tools 中定义的 name）是否必须与 Python 函数的本名一致？"

结论：不需要一致！
- tools 中的 name: 是大模型看到的"对外接口名"，可以是任意字符串（如中文）
- Python 函数名: 是本地代码实现的"内部标识"
- 两者通过 function_repository 字典建立映射关系

设计意义：
1. 解耦：允许使用更友好的中文名作为对外接口
2. 安全：隐藏真实函数名，增加一层抽象
3. 灵活：一个函数可以有多个别名，或随时更换对外名称

架构关系：
┌─────────────────┐         ┌──────────────────┐         ┌─────────────────┐
│   大模型视角     │         │    映射层         │         │   代码实现层     │
│  (tools.name)   │────────▶│ function_repository│────────▶│  Python 函数    │
│ "计算年龄总和的函数"│         │  {"计算年龄总和..." │         │ calculate_xxx() │
└─────────────────┘         └──────────────────┘         └─────────────────┘
         │                           │                           │
         │    模型返回这个名字        │    字典查找对应函数         │    实际执行
         └───────────────────────────┴───────────────────────────┘
"""

import pandas as pd
import json
from io import StringIO

from common_agent.models import get_normal_client, ALI_TONGYI_MAX_MODEL, ALI_TONGYI_PLUS_MODEL

client = get_normal_client()


# ============================================
# 1. 准备样例数据（与 01_function_calling.py 相同）
# ============================================
df_complex = pd.DataFrame({
    'Name': ['Alice', 'Bob', 'Charlie'],
    'Age': [25, 30, 35],
    'Salary': [50000.0, 100000.5, 150000.75],
    'IsMarried': [True, False, True]
})
print("样例数据：")
print(df_complex)

# 转换为 JSON 格式
df_complex_json = df_complex.to_json(orient='split')


# ============================================
# 2. 定义业务函数（与 01 相同，但注意函数名）
# ============================================
def calculate_total_age_from_split_json(input_json):
    """
    从 JSON 字符串解析 DataFrame 并计算年龄总和。
    
    注意：函数本名是英文 calculate_total_age_from_split_json
    但在 tools 定义中，我们将使用中文名 "计算年龄总和的函数"
    """
    print("[函数被调用] calculate_total_age_from_split_json")
    df = pd.read_json(StringIO(input_json), orient='split')
    total_age = df['Age'].sum()
    return json.dumps({"total_age": str(total_age)})


# 本地测试
result = calculate_total_age_from_split_json(df_complex_json)
print("本地函数测试结果:", result)


# ============================================
# 3. 函数仓库：建立"对外名称"到"实现函数"的映射
# ============================================
# 【核心实验点】
# 键（key）: "计算年龄总和的函数" —— 这是给大模型看的名字（中文、任意字符串）
# 值（value）: calculate_total_age_from_split_json —— 这是实际的 Python 函数
#
# 大模型只知道 "计算年龄总和的函数" 这个名字
# 它返回这个名字，我们通过字典查找找到实际的函数执行

function_repository = {
    # 对外接口名（中文）     内部实现函数（英文）
    "计算年龄总和的函数": calculate_total_age_from_split_json,
    # 可以继续添加更多映射，如：
    # "get_age_sum": calculate_total_age_from_split_json,  # 英文别名
    # "年龄求和": calculate_total_age_from_split_json,      # 另一个中文别名
}


# ============================================
# 4. 构建消息并调用 API
# ============================================
messages = [
    {
        "role": "system",
        "content": "你是一位优秀的数据分析师, 现在有这样一个数据集input_json：%s，数据集以JSON形式呈现" % df_complex_json
    },
    {
        "role": "user",
        "content": "请在数据集input_json上执行计算所有人年龄总和函数"
    }
]

response = client.chat.completions.create(
    model=ALI_TONGYI_PLUS_MODEL,
    messages=messages,
    tools=[{
        "type": "function",
        "function": {
            # 【关键】这里的 name 使用中文，与 function_repository 的 key 一致
            # 与 Python 函数本名 calculate_total_age_from_split_json 完全不同！
            "name": "计算年龄总和的函数",
            "description": "计算年龄总和的函数，会从给定的JSON格式字符串中解析出DataFrame，计算所有人的年龄总和，并以JSON格式返回结果。",
            "parameters": {
                "type": "object",
                "properties": {
                    "input_json": {
                        "type": "string",
                        "description": "包含待计算年龄总和的数据集",
                    },
                },
                "required": ["input_json"],
            }
        }
    }],
    tool_choice="auto"
)

print('\n=== 第一次 API 调用结果 ===')
print('发送给大模型的消息: ', messages)
print('大模型的消息内容: ', response.choices[0].message)


# ============================================
# 5. 解析响应并执行函数
# ============================================
# 注意：大模型返回的 function_name 是 "计算年龄总和的函数"（中文）
# 不是 calculate_total_age_from_split_json！

function_name = response.choices[0].message.tool_calls[0].function.name
print('\n=== 函数调用解析 ===')
print('大模型返回的函数名: ', function_name)  # 输出：计算年龄总和的函数
print('（注意：这是中文名，不是 Python 函数本名）')

function_args = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
print('函数参数:', function_args)

tool_calls_id = response.choices[0].message.tool_calls[0].id
print('Tool Call ID: ', tool_calls_id)


# ============================================
# 6. 通过映射查找并执行本地函数
# ============================================
# 使用大模型返回的中文名，从 function_repository 查找对应的 Python 函数
local_function_call = function_repository[function_name]
print('\n=== 本地函数执行 ===')
print('通过字典映射找到的函数: ', local_function_call)
print('函数实际名称: ', local_function_call.__name__)  # 输出：calculate_total_age_from_split_json

function_response = local_function_call(**function_args)
print('本地函数执行结果:', function_response)


# ============================================
# 7. 消息拼接与第二次 API 调用
# ============================================
messages.append(response.choices[0].message)
print('\n=== 消息拼接过程 ===')
print('追加模型响应后: ', messages)

messages.append({
    "role": "tool",
    "name": function_name,  # 注意：这里仍使用大模型返回的中文名
    "tool_call_id": tool_calls_id,
    "content": function_response
})

print('追加函数结果后: ', messages)

final_response = client.chat.completions.create(
    model=ALI_TONGYI_PLUS_MODEL,
    messages=messages,
)

print('\n=== 最终结果 ===')
print('Answer: ', final_response.choices[0].message.content)


# ============================================
# 实验结论与最佳实践：
# ============================================
# 1. 函数名解耦验证成功：
#    - tools 中的 name 可以是任意字符串（中文、英文、甚至带空格）
#    - 只要与 function_repository 的 key 匹配即可
#
# 2. 命名建议：
#    - 对外名称（tools.name）：使用中文业务术语，便于大模型理解
#      例如："查询用户订单", "生成销售报表"
#    - 内部名称（Python 函数）：使用英文，遵循代码规范
#      例如：query_user_orders, generate_sales_report
#
# 3. 多别名支持：
#    一个函数可以注册多个别名，适应不同场景：
#    function_repository = {
#        "查询订单": query_orders,
#        "get_orders": query_orders,
#        "order_query": query_orders,
#    }
#
# 4. LangChain 中的对应概念：
#    在 LangChain 中，@tool 装饰器默认使用函数名作为 tool.name
#    但可以通过 name 参数自定义：
#    @tool(name="计算年龄总和的函数")
#    def calculate_total_age_from_split_json(...):
#        ...
