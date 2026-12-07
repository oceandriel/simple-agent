# SimpleAgent —— 零依赖极简教学版 AI Agent

这是一个专为**理解 AI Agent 底层原理**而设计的最小可行实现（仅使用 Python 标准库，零第三方依赖）。

---

## 1. Agent 的核心公式

本质上，一个单 Agent 并不神秘，它由 4 个模块组成：

```text
Agent = LLM (大脑/推理) + Memory (上下文记忆) + Tools (工具/手脚) + Loop (控制循环)
```

每次你向 Agent 提问，内部实际发生的是下面这个 `while` 循环（即 **ReAct / Function Calling Loop**）：

```text
用户输入 (user)
   │
   ▼
┌──────────────────────────────────────────┐
│  1. 把 [messages] + [tools schema] 发给 LLM │
└──────────────────┬───────────────────────┘
                   │
                   ▼
          LLM 返回了 tool_calls ?
             ├── 否 ──▶ 直接返回文本结果，结束本轮！
             │
             ▼ 是
┌──────────────────────────────────────────┐
│  2. 本地宿主程序执行工具 (Action)           │
│  3. 把工具结果作为 role="tool" 写回 Memory │
│     (Observation)                        │
└──────────────────┬───────────────────────┘
                   │
                   └───────▶ 回到第 1 步，让 LLM 结合观察结果继续思考
```

---

## 2. 项目文件结构（建议按顺序阅读代码）

1. [tools.py](tools.py)：**手脚** —— 如何用 JSON Schema 描述工具，如何分发执行，以及为什么工具报错也要返回给 LLM（而不是直接崩溃）。
2. [memory.py](memory.py)：**短期记忆** —— `system`、`user`、`assistant`、`tool` 四种消息角色如何组装成 `messages` 数组，以及滑动窗口裁剪时的配对保护。
3. [llm.py](llm.py)：**大脑** —— 统一的 `chat(messages, tools)` 接口，包含：
   - `MockLLM`：无需 API Key 的离线教学模拟大脑（同样严格遵守“无状态”，仅根据传入的 `messages` 决策）。
   - `OpenAICompatibleLLM`：基于标准库 `urllib` 对接任何兼容 OpenAI 协议的模型（OpenAI、DeepSeek、通义千问、Ollama 等）。
4. [agent.py](agent.py)：**核心循环** —— `SimpleAgent.run()` 几十行核心控制流 + `max_steps` 熔断保护。
5. [main.py](main.py)：**交互与调试终端** —— 支持 `/memory` 和 `/tools` 命令，让你直接看到发给大模型的原始 JSON。

---

## 3. 快速运行

### 方式 A：离线直接体验（无需 API Key）

运行内置的多步 ReAct 循环演示：

```powershell
python main.py --demo
```

进入交互式学习终端：

```powershell
python main.py
```

进入交互模式后，强烈建议你输入一句多步骤任务，例如：
`查一下当前时间，再计算 (18 + 22) * 5，并保存到 demo.txt`

然后输入调试命令：
- `/memory`：亲眼看看 `messages` 数组里是如何一层层叠加 `user -> assistant(tool_calls) -> tool -> assistant` 的。
- `/tools`：看看发给大模型的工具说明书长什么样。
- `/clear`：清空当前记忆。

### 方式 B：接入真实大模型 API

以 DeepSeek 或其他 OpenAI 兼容接口为例（PowerShell）：

```powershell
$env:LLM_API_KEY = "你的_API_KEY"
$env:LLM_BASE_URL = "https://api.deepseek.com/v1"
$env:LLM_MODEL = "deepseek-chat"
python main.py
```

### 运行单元测试

```powershell
python -m unittest discover -s tests -v
```
