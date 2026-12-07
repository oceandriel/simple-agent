"""
main.py - 交互式入口 & 演示脚本

用法：
1. 直接运行内置多步演示（无需 API Key）：
   python main.py --demo

2. 进入交互式学习终端：
   python main.py
   在终端内你可以输入普通任务，也可以输入调试命令查看 Agent 内部状态：
   - /memory : 打印当前完整上下文 messages（直观看到 system/user/assistant/tool 四种消息）
   - /tools  : 打印发给 LLM 的工具 JSON Schema
   - /clear  : 清空短期记忆
   - /exit   : 退出

3. 连接真实大模型（OpenAI / DeepSeek / 通义千问 / Ollama 等）：
   设置环境变量 LLM_API_KEY（以及可选 LLM_BASE_URL、LLM_MODEL）后运行即可。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from agent import SimpleAgent
from llm import BaseLLM, MockLLM, OpenAICompatibleLLM
from tools import create_default_registry


def build_llm(force_mock: bool = False) -> tuple[BaseLLM, str]:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not force_mock and api_key:
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        return OpenAICompatibleLLM(api_key=api_key, base_url=base_url, model=model), (
            f"OpenAICompatibleLLM (model={model}, base_url={base_url})"
        )
    return MockLLM(), "MockLLM (离线教学演示模式，无需 API Key)"


def run_demo(agent: SimpleAgent) -> None:
    task = "查一下当前时间，再计算 (18 + 22) * 5，并把结果保存到 demo_result.txt"
    print("=" * 60)
    print("SimpleAgent 多步 ReAct 循环演示")
    print("=" * 60)
    print(f"用户任务: {task}")
    answer = agent.run(task)
    print("\n" + "=" * 60)
    print("最终输出:")
    print(answer)
    print("=" * 60)
    print("\n提示：运行 `python main.py` 可进入交互模式，输入 `/memory` 可查看完整的底层消息流。")


def run_repl(agent: SimpleAgent, llm_label: str) -> None:
    print("=" * 60)
    print("SimpleAgent 交互式学习终端")
    print(f"当前大脑: {llm_label}")
    print(f"已加载工具: {', '.join(agent.registry.list_names())}")
    print("内置调试命令: /memory (看上下文) | /tools (看工具Schema) | /clear (清空记忆) | /exit (退出)")
    print("=" * 60)

    while True:
        try:
            user_input = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue
        if user_input in {"/exit", "/quit", "exit", "quit"}:
            print("再见！")
            break
        if user_input == "/memory":
            print("\n--- 当前 Memory (完整 messages 数组) ---")
            print(json.dumps(agent.memory.get_messages(), ensure_ascii=False, indent=2))
            continue
        if user_input == "/tools":
            print("\n--- 发送给 LLM 的 Tools JSON Schema ---")
            print(json.dumps(agent.registry.get_schemas(), ensure_ascii=False, indent=2))
            continue
        if user_input == "/clear":
            agent.memory.clear()
            print("已清空对话记忆。")
            continue

        answer = agent.run(user_input)
        print(f"\nAgent > {answer}")


def main() -> int:
    # Windows 控制台下确保 UTF-8 输出不乱码
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="极简教学版 AI Agent")
    parser.add_argument("--demo", action="store_true", help="运行一次多步工具调用演示并退出")
    parser.add_argument("--mock", action="store_true", help="强制使用离线 MockLLM")
    args = parser.parse_args()

    llm, label = build_llm(force_mock=args.mock)
    registry = create_default_registry()
    agent = SimpleAgent(llm=llm, registry=registry, verbose=True)

    if args.demo:
        run_demo(agent)
    else:
        run_repl(agent, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
