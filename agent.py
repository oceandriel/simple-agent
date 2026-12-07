"""
agent.py - Agent 的核心引擎（ReAct / Tool-Calling 循环）

核心原理：
Agent = LLM（大脑） + Memory（记忆） + Tools（手脚） + Loop（控制循环）。

很多人以为 Agent 很神秘，其实核心代码就是一个 while 循环：
    while step < max_steps:
        1. 把当前 memory.get_messages() 和 tools 发给 LLM
        2. 如果 LLM 没有返回 tool_calls -> 任务完成，返回最终文本
        3. 如果 LLM 返回了 tool_calls -> 本地执行工具，把结果作为 role="tool" 追加进 memory
        4. 继续下一轮循环，让 LLM 看到工具结果后再做下一步决策
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from llm import BaseLLM, LLMResponse
from memory import ConversationMemory
from tools import ToolRegistry

DEFAULT_SYSTEM_PROMPT = (
    "你是一个乐于助人、严谨的 AI Agent。"
    "当遇到需要实时信息、精确计算或文件读写的问题时，请优先调用提供给你的工具，不要编造结果。"
    "拿到工具执行结果后，再基于事实回答用户。"
)


@dataclass
class AgentStepLog:
    """记录单步循环的执行轨迹，方便学习与调试。"""

    step: int
    thought: str | None = None
    tool_calls: list[tuple[str, str]] = field(default_factory=list)
    observations: list[tuple[str, str]] = field(default_factory=list)
    final_answer: str | None = None


class SimpleAgent:
    """最小化、可观测的 ReAct / Function-Calling Agent。"""

    def __init__(
        self,
        llm: BaseLLM,
        registry: ToolRegistry,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 8,
        verbose: bool = True,
        logger: Callable[[str], None] = print,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.memory = ConversationMemory(system_prompt=system_prompt)
        self.max_steps = max_steps
        self.verbose = verbose
        self.logger = logger

    def run(self, user_input: str) -> str:
        """执行一次用户任务，返回最终答复。"""
        self.memory.add_user(user_input)
        tool_schemas = self.registry.get_schemas()

        for step in range(1, self.max_steps + 1):
            self._log(f"\n{'─' * 50}")
            self._log(f"[Step {step}] 调用 LLM 进行推理（当前上下文消息数: {len(self.memory.get_messages())}）")

            response: LLMResponse = self.llm.chat(
                messages=self.memory.get_messages(),
                tools=tool_schemas,
            )

            if response.thought:
                self._log(f"  [Thought] {response.thought}")

            # 情况 A：LLM 不需要调用工具 -> 循环终止，输出最终结果
            if not response.tool_calls:
                answer = response.content or ""
                self.memory.add_assistant(content=answer)
                self._log(f"  [Final Answer] LLM 决定结束循环并回复用户。")
                return answer

            # 情况 B：LLM 请求调用一个或多个工具 -> 记录请求 -> 执行工具 -> 写回 Observation
            self.memory.add_assistant(
                content=response.content,
                tool_calls=[tc.to_openai_dict() for tc in response.tool_calls],
            )

            for tc in response.tool_calls:
                self._log(f"  [Action] 调用工具 `{tc.name}` 参数: {tc.arguments_json}")
                observation = self.registry.execute(tc.name, tc.arguments_json)
                self._log(f"  [Observation] 工具返回: {observation}")
                self.memory.add_tool_result(
                    tool_call_id=tc.id,
                    name=tc.name,
                    content=observation,
                )

        # 防止死循环的安全熔断
        fallback = f"已达到最大推理步数限制（max_steps={self.max_steps}），任务提前中止。"
        self.memory.add_assistant(content=fallback)
        self._log(f"\n[Warning] {fallback}")
        return fallback

    def _log(self, msg: str) -> None:
        if self.verbose:
            self.logger(msg)
