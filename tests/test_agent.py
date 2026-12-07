"""
tests/test_agent.py - 验证 SimpleAgent 各核心组件的行为
"""

import tempfile
import unittest
from pathlib import Path
import sys

# 确保可直接导入上一级目录的模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent import SimpleAgent
from llm import LLMResponse, MockLLM, ToolCall
from memory import ConversationMemory
from tools import calculator, create_default_registry


class TestTools(unittest.TestCase):
    def test_calculator_safe_eval(self) -> None:
        self.assertEqual(calculator("(18 + 22) * 5"), "200")
        self.assertEqual(calculator("2 ** 10"), "1024")
        self.assertEqual(calculator("-5 + 2.5"), "-2.5")

    def test_calculator_rejects_arbitrary_code(self) -> None:
        with self.assertRaises(ValueError):
            calculator("__import__('os').system('echo hi')")

    def test_registry_returns_error_as_observation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            registry = create_default_registry(Path(tmp))
            # 未知工具不应抛异常，而应返回 Error 字符串给 LLM
            res1 = registry.execute("nonexistent_tool", "{}")
            self.assertTrue(res1.startswith("Error:"))
            # 非法 JSON 参数也不应崩溃
            res2 = registry.execute("calculator", "{bad json")
            self.assertTrue(res2.startswith("Error:"))
            # 路径穿越应被阻止
            res3 = registry.execute(
                "write_note",
                '{"filename": "../../evil.txt", "content": "x"}',
            )
            # NotePad 使用 Path(filename).name 提取基名，因此不会逃出 tmp 目录
            self.assertIn("evil.txt", res3)
            self.assertTrue((Path(tmp) / "evil.txt").exists())


class TestMemory(unittest.TestCase):
    def test_trim_does_not_orphan_tool_messages(self) -> None:
        mem = ConversationMemory(system_prompt="sys", max_history=3)
        mem.add_user("u1")
        mem.add_assistant(
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]
        )
        mem.add_tool_result("c1", "t", "obs1")
        mem.add_assistant(content="final1")

        # 最近 3 条原本是 [assistant(tool_calls), tool, assistant]，未截断 tool；
        # 再加一条 user，窗口变成 [tool, assistant, user]，开头的孤立 tool 应被自动跳过。
        mem.add_user("u2")
        roles = [m["role"] for m in mem.get_messages()]
        self.assertEqual(roles[0], "system")
        self.assertNotEqual(roles[1], "tool")


class TestSimpleAgent(unittest.TestCase):
    def test_mock_llm_multistep_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            registry = create_default_registry(tmp_path)
            agent = SimpleAgent(llm=MockLLM(), registry=registry, verbose=False)

            answer = agent.run("查一下当前时间，再计算 (18 + 22) * 5，并保存到 out.txt")
            self.assertIn("200", answer)
            self.assertIn("get_current_time", answer)
            self.assertIn("write_note", answer)

            saved = (tmp_path / "out.txt").read_text(encoding="utf-8")
            self.assertIn("200", saved)
            self.assertIn("记录时间:", saved)

            # 检查完整消息历史是否包含 tool_calls 和 tool observation
            roles = [m["role"] for m in agent.memory.get_messages()]
            self.assertIn("tool", roles)
            self.assertEqual(roles[-1], "assistant")

    def test_max_steps_guard(self) -> None:
        class InfiniteToolLLM:
            def chat(self, messages, tools):
                return LLMResponse(
                    tool_calls=[ToolCall(id="loop", name="get_current_time", arguments_json="{}")]
                )

        with tempfile.TemporaryDirectory() as tmp:
            registry = create_default_registry(Path(tmp))
            agent = SimpleAgent(
                llm=InfiniteToolLLM(),
                registry=registry,
                max_steps=3,
                verbose=False,
            )
            answer = agent.run("loop forever")
            self.assertIn("max_steps=3", answer)


if __name__ == "__main__":
    unittest.main()
