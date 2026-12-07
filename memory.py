"""
memory.py - Agent 的“短期记忆”（上下文消息列表管理）

核心原理：
1. LLM 本身是无状态的（Stateless），它不记得上一轮发生了什么。
2. Agent 之所以看起来“有记忆”，是因为每次调用 LLM 时，都会把历史消息数组（messages）完整发给它。
3. 消息通常有四种角色：
   - system: 设定 Agent 的身份、规则和行为准则
   - user: 用户的输入
   - assistant: LLM 的回复（可能包含文本，也可能包含 tool_calls 请求）
   - tool: 工具执行后返回给 LLM 的观察结果（Observation）
4. 由于模型上下文长度有限，工程中通常会做滑动窗口截断或摘要（这里展示最基础的窗口裁剪）。
"""

from __future__ import annotations

from typing import Any


class ConversationMemory:
    """管理发往 LLM 的 messages 列表。"""

    def __init__(self, system_prompt: str, max_history: int = 30) -> None:
        self.system_prompt = system_prompt
        self.max_history = max_history
        self._history: list[dict[str, Any]] = []

    def add_user(self, content: str) -> None:
        self._history.append({"role": "user", "content": content})
        self._trim_if_needed()

    def add_assistant(
        self,
        content: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        msg: dict[str, Any] = {"role": "assistant"}
        if content is not None:
            msg["content"] = content
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self._history.append(msg)
        self._trim_if_needed()

    def add_tool_result(self, tool_call_id: str, name: str, content: str) -> None:
        self._history.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": name,
                "content": content,
            }
        )
        self._trim_if_needed()

    def get_messages(self) -> list[dict[str, Any]]:
        """组装完整上下文：system_prompt 永远放在最前面。"""
        return [{"role": "system", "content": self.system_prompt}, *self._history]

    def clear(self) -> None:
        self._history.clear()

    def _trim_if_needed(self) -> None:
        """
        简单的滑动窗口裁剪，保留最近的 max_history 条消息。
        注意：截断时要避免把 assistant(tool_calls) 和紧随其后的 tool 结果拆散，
        否则 OpenAI 等 API 会报 tool_call_id 不匹配的错误。
        """
        if len(self._history) <= self.max_history:
            return
        trimmed = self._history[-self.max_history :]
        # 如果开头刚好截断在孤立的 tool 消息上，顺便跳过它，保持消息配对完整
        while trimmed and trimmed[0].get("role") == "tool":
            trimmed.pop(0)
        self._history = trimmed
