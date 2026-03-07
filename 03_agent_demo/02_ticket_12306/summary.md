



# 12306火车票查询Agent架构解析

> 基于多工具Function Calling的实现方案，核心设计目标：**解耦工具逻辑与对话流程，实现动态可扩展的工具链调用**

## 一、整体架构设计

```mermaid
graph LR
A[用户输入] --> B(LLM决策层)
B -->|需要日期| C[check_date工具]
B -->|需要查票| D[check_tick工具]
C --> E[返回当前日期]
D --> F[12306 API调用]
E --> G[结果反馈]
F --> G
G --> B
B -->|生成最终回复| H[用户输出]
```

### 核心设计理念
1. **工具解耦原则**  
   - 工具函数与对话流程完全分离
   - 通过`function_map`字典实现动态函数路由
   - 新增工具仅需两步：定义函数 + 注册到映射表

2. **参数自适应机制**  
   采用`inspect.signature`动态匹配函数参数，解决：
   - 参数缺失时使用默认值
   - 参数类型自动转换
   - 未来工具扩展无需修改核心调度逻辑

3. **工具链式调用**  
   支持多轮工具协作（如先查日期再查票），突破单次Function Calling限制

## 二、关键模块解析

### 1. 工具函数设计（核心业务层）
| 函数 | 输入 | 输出 | 设计要点 |
|------|------|------|----------|
| `check_tick` | date,start,end | pandas.DataFrame | • 12306 API封装• 高铁/普列差异化处理• 中文状态值转换(有/无→Yes/No) |
| `check_date` | 无 | datetime.date | • 系统日期标准化• 为相对时间查询提供基准 |

**关键代码片段**：
```python
# 站点编码预处理（系统提示注入）
system_prompt = "...参考地址编码有<北京：BJP；上海：SHH；...>"

# 数据清洗核心逻辑
index_list = index.replace('有', 'Yes').replace('无', 'No').split('|')
```

### 2. LLM交互层（决策中枢）
```python
tools=[
  {
    "name": "check_tick",
    "parameters": {
      "properties": {
        "date": {"description": "日期", "type": "string"},
        "start": {"description": "出发站编码", "type": "string"},
        "end": {"description": "到达站编码", "type": "string"}
      },
      "type": "object"
    }
  },
  {
    "name": "check_date",
    "parameters": {"properties": {}, "type": "object"}  # 无参设计
  }
]
```
**设计创新点**：
- **双工具互补**：`check_date`解决相对时间语义（"今天"/"明天"）
- **参数精简化**：仅暴露必要参数（屏蔽内部实现细节）
- **强类型约束**：明确日期字符串格式要求(YYYY-MM-DD)

### 3. 执行引擎（流程控制层）
```python
while response.tool_calls is not None:
    for tool_call in response.tool_calls:
        # 1. 参数解析
        args = json.loads(tool_call.function.arguments)
        
        # 2. 动态函数调用（核心！）
        func = function_map[tool_call.function.name]
        result = func(**args) if args else func()
        
        # 3. 结果标准化反馈
        messages.append({
            "role": "tool",
            "content": str(result),
            "tool_call_id": tool_call.id
        })
    
    # 4. 链式决策
    response = get_completion(messages)
```
**关键机制**：
- **工具执行隔离**：每个工具在独立上下文中运行
- **结果透明化**：强制`str(result)`保证LLM可读性
- **状态延续性**：完整保留对话历史(messages)

## 三、与LangChain对比分析

| 维度 | 本方案 | LangChain 0.3 | LangChain 1.x |
|------|--------|---------------|---------------|
| **工具注册** | 手动function_map | `@tool`装饰器 | `create_tool` |
| **参数绑定** | inspect动态匹配 | pydantic模型 | 内置参数解析 |
| **执行控制** | 显式while循环 | AgentExecutor | AgentExecutor |
| **扩展成本** | ★★☆ (低) | ★★★ (中) | ★★★★ (高) |
| **调试友好度** | ★★★★ (显式流程) | ★★☆ (黑盒) | ★★ (黑盒) |

**优势场景**：
- 需要精细控制工具调用顺序
- 要求最小化外部依赖
- 需要深度定制工具执行逻辑

## 四、优化建议

1. **错误处理增强**
   ```python
   try:
       result = func(**args)
   except TypeError as e:
       # 处理参数不匹配异常
       result = f"参数错误: {str(e)}"
   ```

2. **工具结果结构化**
   ```python
   # 当前
   content: str(result)
   
   # 建议
   content: json.dumps({
       "success": True,
       "data": result.to_dict() if isinstance(result, pd.DataFrame) else str(result)
   })
   ```

3. **会话状态管理**
   - 增加上下文超时机制
   - 添加工具调用深度限制（防无限循环）

4. **安全加固**
   - 站点编码白名单校验
   - 12306 API调用频率限制
   - 参数注入防护（如日期格式校验）

> **总结**：该实现用<150行核心代码完成多工具协作Agent，体现**显式优于隐式**的设计哲学。在保证灵活性的同时，通过动态参数匹配和链式调用机制，为复杂业务场景提供可扩展架构。特别适合需要精细控制工具链的垂直领域应用。