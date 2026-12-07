"""
llm.py - Agent 的“大脑”（大模型接口抽象：支持离线 Mock 与真实 OpenAI 兼容 API）

核心原理：
无论是本地模拟的 MockLLM，还是 OpenAI / DeepSeek / 通义千问 / Ollama，
对外暴露的接口都是一致的：
    输入: messages (历史对话) + tools (可用工具列表)
    输出: LLMResponse(content=文本回复, tool_calls=想调用的工具列表)

LLM 本身不执行任何工具，它只负责“决策”：
- 如果信息足够，直接返回 content（最终回答）；
- 如果需要外部信息或能力，返回 tool_calls（请求宿主程序去执行）。
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    """表示 LLM 发起的一次工具调用请求。"""

    id: str
    name: str
    arguments_json: str

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments_json,
            },
        }


@dataclass
class LLMResponse:
    """统一的大模型返回结构。"""

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    thought: str | None = None  # 仅用于教学演示，展示决策理由


class BaseLLM(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse: ...


class MockLLM:
    """
    零依赖、无需 API Key 的教学用模拟大模型。

    设计要点：它像真实 LLM 一样保持“完全无状态”——
    只根据传入的 `messages`（特别是最近一条 user 消息以及随后的 tool 观察结果）来决定下一步动作。
    """

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        # 1. 找到最近一条用户输入，以及本轮已经产生的所有工具调用结果
        last_user_idx = -1
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                last_user_idx = i
                break

        user_text = messages[last_user_idx].get("content", "") if last_user_idx >= 0 else ""
        turn_tool_results: dict[str, str] = {}
        for msg in messages[last_user_idx + 1 :]:
            if msg.get("role") == "tool":
                turn_tool_results[msg.get("name", "")] = msg.get("content", "")

        available_names = {t["function"]["name"] for t in tools}
        lower_text = user_text.lower()
        step_num = len(turn_tool_results) + 1

        # 2. 按需逐步决策调用工具（Thought -> Action）
        wants_time = any(k in lower_text for k in ("时间", "几点", "日期", "time", "date"))
        if wants_time and "get_current_time" in available_names and "get_current_time" not in turn_tool_results:
            return LLMResponse(
                thought="用户询问或需要当前时间，我无法凭空得知实时时间，必须调用 get_current_time 工具。",
                tool_calls=[
                    ToolCall(
                        id=f"mock_call_{step_num}",
                        name="get_current_time",
                        arguments_json="{}",
                    )
                ],
            )

        expr = self._extract_math_expression(user_text)
        if expr and "calculator" in available_names and "calculator" not in turn_tool_results:
            return LLMResponse(
                thought=f"识别到数学表达式 '{expr}'，为避免心算出错，调用 calculator 工具精确计算。",
                tool_calls=[
                    ToolCall(
                        id=f"mock_call_{step_num}",
                        name="calculator",
                        arguments_json=json.dumps({"expression": expr}, ensure_ascii=False),
                    )
                ],
            )

        wants_write = any(k in lower_text for k in ("保存", "写入", "记下来", "笔记", "save", "write"))
        if wants_write and "write_note" in available_names and "write_note" not in turn_tool_results:
            filename = self._extract_filename(user_text) or "agent_note.txt"
            lines = [f"任务: {user_text}"]
            if "get_current_time" in turn_tool_results:
                lines.append(f"记录时间: {turn_tool_results['get_current_time']}")
            if "calculator" in turn_tool_results:
                lines.append(f"计算结果: {turn_tool_results['calculator']}")
            if len(lines) == 1:
                lines.append("备注: 由 SimpleAgent 自动记录。")
            note_content = "\n".join(lines)

            return LLMResponse(
                thought=f"前置信息已收集完毕，现在调用 write_note 把结果写入 '{filename}'。",
                tool_calls=[
                    ToolCall(
                        id=f"mock_call_{step_num}",
                        name="write_note",
                        arguments_json=json.dumps(
                            {"filename": filename, "content": note_content},
                            ensure_ascii=False,
                        ),
                    )
                ],
            )

        wants_read = any(k in lower_text for k in ("读取", "查看", "打开", "read"))
        if wants_read and "read_note" in available_names and "read_note" not in turn_tool_results:
            filename = self._extract_filename(user_text) or "agent_note.txt"
            return LLMResponse(
                thought=f"用户想要查看笔记 '{filename}'，调用 read_note 工具读取内容。",
                tool_calls=[
                    ToolCall(
                        id=f"mock_call_{step_num}",
                        name="read_note",
                        arguments_json=json.dumps({"filename": filename}, ensure_ascii=False),
                    )
                ],
            )

        # 3. 如果已经有工具执行结果，汇总为最终回答（不再发出 tool_calls，循环结束）
        if turn_tool_results:
            summary_parts = ["已完成任务，工具执行结果如下："]
            for tool_name, result in turn_tool_results.items():
                summary_parts.append(f"- [{tool_name}] -> {result}")
            return LLMResponse(
                thought="所有需要的工具观察结果都已拿到，可以给用户生成最终答复。",
                content="\n".join(summary_parts),
            )

        # 4. 无需工具的普通闲聊兜底
        return LLMResponse(
            thought="这是一个普通对话请求，无需调用外部工具，直接回答。",
            content=(
                "你好！我是处于 **MockLLM（离线演示模式）** 下的教学 Agent。\n"
                "你可以试试下面这些指令来观察 ReAct 工具调用循环：\n"
                "1. 现在几点了？\n"
                "2. 帮我计算 (125 + 75) * 3\n"
                "3. 查一下当前时间，再计算 (18 + 22) * 5，并保存到 demo.txt\n"
                "4. 读取 demo.txt\n"
                "提示：设置环境变量 LLM_API_KEY 后即可切换为真实大模型。"
            ),
        )

    @staticmethod
    def _extract_math_expression(text: str) -> str | None:
        # 匹配包含至少一个运算符的算式，例如 (18 + 22) * 5 或 2**10
        candidates = re.findall(r"[\d\.\(\)\s\+\-\*/%]+", text)
        for cand in candidates:
            cleaned = cand.strip()
            if any(op in cleaned for op in ("+", "-", "*", "/", "%")) and re.search(r"\d", cleaned):
                return cleaned
        return None

    @staticmethod
    def _extract_filename(text: str) -> str | None:
        match = re.search(r"([A-Za-z0-9_\-]+\.(?:txt|md|json))", text)
        return match.group(1) if match else None


class OpenAICompatibleLLM:
    """
    使用 Python 标准库 urllib 调用任何兼容 OpenAI Chat Completions 协议的大模型。
    支持：OpenAI、DeepSeek、通义千问、Moonshot、Ollama 等。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 60,
    ) -> None:
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.timeout = timeout

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM API 请求失败 ({e.code}): {detail}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"无法连接到 LLM API ({self.base_url}): {e.reason}") from e

        message = raw["choices"][0]["message"]
        parsed_calls: list[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function", {})
            parsed_calls.append(
                ToolCall(
                    id=tc.get("id", ""),
                    name=fn.get("name", ""),
                    arguments_json=fn.get("arguments", "{}"),
                )
            )

        return LLMResponse(
            content=message.get("content"),
            tool_calls=parsed_calls,
        )
