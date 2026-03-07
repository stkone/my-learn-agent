"""
12306火车票查询Agent - 多工具Function Calling实现

核心架构：
- 多工具协作：check_tick(查票) + check_date(获取当前日期)
- 动态函数调用：通过inspect实现参数自适应匹配
- 多轮对话循环：支持工具链式调用（如先查日期再查票）

执行流程：
用户输入 → LLM决策 → 工具A调用 → 结果反馈 → LLM再决策 → 工具B调用 → ... → 生成回复
"""
import inspect
import json
from datetime import datetime

import pandas as pd
import requests

from common_agent.models import get_normal_client, ALI_TONGYI_PLUS_MODEL

# ============================================
# 步骤1: 初始化LLM客户端
# ============================================
client = get_normal_client()

# ============================================
# 步骤2: 定义工具函数（Tool Functions）
# ============================================

def check_tick(date, start, end):
    """
    工具1：查询12306火车票信息

    功能：
    - 调用12306官方API获取指定日期、出发站、到达站的车次信息
    - 解析返回数据，提取车次、出发/到达时间、可预订状态
    - 区分高铁(G字头)和普通列车，返回结构化DataFrame

    参数：
        date: 查询日期，格式YYYY-MM-DD
        start: 出发站编码（如BJP=北京，SHH=上海）
        end: 到达站编码

    返回值：
        pandas.DataFrame: 包含车次信息的表格
    """
    print('开始访问12306接口:',date, start, end)
    url = 'https://kyfw.12306.cn/otn/leftTicket/queryG?leftTicketDTO.train_date={}&leftTicketDTO.from_station={}&leftTicketDTO.to_station={}&purpose_codes=ADULT'.format(
        date, start, end)
    headers = {
        "Accept": "*/*",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "If-Modified-Since": "0",
        "Referer": "https://kyfw.12306.cn/otn/leftTicket/init?linktypeid=dc&fs=^%^E4^%^B8^%^8A^%^E6^%^B5^%^B7,SHH&ts=^%^E5^%^8C^%^97^%^E4^%^BA^%^AC,BJP&date=2025-07-03&flag=N,N,Y",
        "Sec-Fetch-Dest": "empty",
        "Sec-Fetch-Mode": "cors",
        "Sec-Fetch-Site": "same-origin",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.5845.97 Safari/537.36 SE 2.X MetaSr 1.0",
        "X-Requested-With": "XMLHttpRequest",
        "sec-ch-ua": "^\\^Not)A;Brand^^;v=^\\^24^^, ^\\^Chromium^^;v=^\\^116^^",
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": "^\\^Windows^^"
    }
    cookies = {
        "_uab_collina": "175144477944438320557093",
        "JSESSIONID": "3D658D5D08A9CA7B82498DD10544A58C",
        "route": "9036359bb8a8a461c164a04f8f50b252",
        "BIGipServerotn": "1473839370.24610.0000",
        "BIGipServerpassport": "1005060362.50215.0000",
        "guidesStatus": "off",
        "highContrastMode": "defaltMode",
        "cursorStatus": "off",
        "_jc_save_fromStation": "^%^u4E0A^%^u6D77^%^2CSHH",
        "_jc_save_toStation": "^%^u5317^%^u4EAC^%^2CBJP",
        "_jc_save_fromDate": "2025-07-03",
        "_jc_save_toDate": "2025-07-02",
        "_jc_save_wfdc_flag": "dc"
    }

    session = requests.session()
    res = session.get(url, headers=headers, cookies=cookies)

    data = res.json()
    print('12306接口返回，并准备后续处理:', data)

    # 解析API返回数据：result是车次列表，每项是"|"分隔的字符串
    result = data["data"]["result"]

    lis = []
    for index in result:
        # 数据清洗：将中文"有/无"转为英文，便于后续处理
        index_list = index.replace('有', 'Yes').replace('无', 'No').split('|')
        train_number = index_list[3]  # 车次号

        # 区分高铁(G字头)和普通列车，提取不同字段
        if 'G' in train_number:
            time_1 = index_list[8]   # 出发时间
            time_2 = index_list[9]   # 到达时间
            # prince_seat = index_list[25]   # 特等座（预留）
            # first_class_seat = index_list[31]  # 一等座（预留）
            # second_class = index_list[30]  # 二等座（预留）
            dit = {
                '车次': train_number,
                '出发时间': time_1,
                '到站时间': time_2,
                "是否可以预定": index_list[11],
            }
            lis.append(dit)
        else:
            time_1 = index_list[8]   # 出发时间
            time_2 = index_list[9]   # 到达时间
            dit = {
                '车次': train_number,
                '出发时间': time_1,
                '到站时间': time_2,
                "是否可以预定": index_list[11],
            }
            lis.append(dit)

    # 转换为DataFrame便于展示和后续处理
    content = pd.DataFrame(lis)
    return content

def check_date():
    """
    工具2：获取当前系统日期

    功能：
    - 返回当前日期，用于处理"今天"、"明天"等相对时间查询
    - 与check_tick配合，实现"查询今天北京到上海的票"这类自然语言查询

    返回值：
        datetime.date: 当前日期
    """
    today = datetime.now().date()
    return today

# ============================================
# 步骤3: 定义函数映射字典（函数名 → 函数对象）
# ============================================
# 设计意图：
# - 解耦LLM输出的函数名与本地函数实现
# - 支持动态函数调用，避免冗长的if-elif链
# - 便于后续扩展新工具，只需在此注册即可
function_map = {
    "check_tick": check_tick,
    "check_date": check_date
}

# ============================================
# 步骤4: 定义LLM交互函数（核心决策层）
# ============================================
def get_completion(messages, model=ALI_TONGYI_PLUS_MODEL):
    """
    调用LLM生成工具调用请求或自然语言回复

    执行流程：
    1. 将对话历史发送给LLM
    2. LLM根据上下文决定：
       - 如需查票：生成check_tick工具调用（含date/start/end参数）
       - 如需获取日期：生成check_date工具调用
       - 如已获取足够信息：直接生成自然语言回复

    Tools定义说明：
    - check_tick: 查票工具，需date(日期)、start(出发站编码)、end(到达站编码)
    - check_date: 获取当前日期，无参数

    与LangChain对比：
    - 本实现：手动构建tools JSON Schema
    - LangChain 0.3: @tool装饰器自动生成Schema
    - LangChain 1.0: create_agent内置工具绑定
    """
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,  # 确定性输出，保证工具调用一致性
        max_tokens=1024,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "check_tick",
                    "description": "给定日期查询有没有票",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "date": {
                                "type": "string",
                                "description": "日期",
                            },
                            "start": {
                                "type": "string",
                                "description": "出发站的地址编码",
                            },
                            "end": {
                                "type": "string",
                                "description": "终点站的地址编码",
                            }
                        },
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "check_date",
                    "description": "返回当前的日期",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "str": {
                                "type": "string",
                                "description": "返回今天的日期",
                            }
                        }
                    }
                }
            }
        ]
    )
    return response.choices[0].message


# ============================================
# 步骤5: 主执行流程（多轮Function Calling循环）
# ============================================

# 5.1 初始化对话上下文
# system prompt注入站点编码知识，帮助LLM将"北京"映射为"BJP"
prompt = "查询今天北京到上海的票"
messages = [
    {"role": "system", "content": "你是一个地图通，你可以找到任何地址，找到地址后可以参考的地址编码有<北京：BJP；上海：SHH；天津：TJP；长沙：CSQ；>"},
    {"role": "user", "content": prompt}
]

# 5.2 首次调用LLM
# LLM分析用户意图："今天"→需要调用check_date获取日期，"北京到上海"→需要调用check_tick查票
response = get_completion(messages)
messages.append(response)  # 将LLM响应（可能是tool_calls）加入历史
print("=====大模型回复=====")
print(response)

# 5.3 多轮工具调用循环
# 场景示例：
# 第1轮：LLM调用check_date获取今天日期 → 本地执行 → 结果反馈
# 第2轮：LLM获得日期后，调用check_tick查票 → 本地执行 → 结果反馈
# 第3轮：LLM获得票务信息，生成自然语言回复 → 循环结束
while (response.tool_calls is not None):
    for tool_call in response.tool_calls:
        # 解析LLM生成的工具调用参数
        args = json.loads(tool_call.function.arguments)
        print("参数：", args)

        # 动态函数调用：通过函数名从function_map获取函数对象
        function_name = tool_call.function.name
        if function_name in function_map:
            print(f"Call: {function_name}")
            func = function_map[function_name]

            # 使用inspect内省库动态获取函数签名，实现参数自适应
            # 核心逻辑：
            # - 如果函数需要参数且LLM提供了参数 → 使用args调用
            # - 如果函数需要参数但LLM未提供 → 尝试无参调用（使用默认值）
            # - 如果函数无参数 → 直接调用
            sig = inspect.signature(func)
            params = sig.parameters
            if params:  # 函数有参数
                if args:
                    result = func(**args)
                else:
                    result = func()  # 使用函数默认值
            else:  # 函数无参数（如check_date）
                result = func()

        print(f"=====函数{function_name}返回=====")
        print(result)

        # 将工具执行结果以标准格式追加到messages
        # role="tool"是OpenAI Function Calling协议要求
        messages.append({
            "tool_call_id": tool_call.id,  # 关联对应的tool_call
            "role": "tool",
            "name": tool_call.function.name,
            "content": str(result)  # 必须转为字符串
        })

    # 5.4 再次调用LLM，让其基于工具结果做下一步决策
    response = get_completion(messages)
    print("=====大模型回复2=====")
    print(response)
    messages.append(response)  # 追加LLM的新响应

# 5.5 输出最终结果
print("=====最终回复=====")
print(response.content)