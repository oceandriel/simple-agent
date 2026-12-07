"""
tools.py - Agent 的“手脚”（工具注册与安全执行）

核心原理：
1. LLM 本身只能输出文本，无法直接读写文件、做精确数学计算或获取实时时间。
2. 我们通过 JSON Schema 把每个 Python 函数的功能和参数“描述”给 LLM。
3. 当 LLM 决定调用某个工具时，会返回工具名和 JSON 参数；由本地宿主程序负责真正执行并把结果（Observation）喂回给 LLM。
"""

from __future__ import annotations

import ast
import json
import operator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


@dataclass
class Tool:
    """封装单个工具的元数据与实际执行函数。"""

    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., str]

    def to_openai_schema(self) -> dict[str, Any]:
        """转换为 OpenAI / 通用大模型标准的 function calling schema。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """工具注册中心：管理所有可用工具，并负责分发执行。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get_schemas(self) -> list[dict[str, Any]]:
        """导出所有工具描述，随每次请求一起发送给 LLM。"""
        return [t.to_openai_schema() for t in self._tools.values()]

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def execute(self, name: str, arguments_json: str) -> str:
        """
        根据工具名与 JSON 参数执行工具。

        关键原理：工具执行失败时，不要让整个程序崩溃！
        而是把错误信息作为字符串（Observation）返回给 LLM，让 LLM 有机会自己纠错并重试。
        """
        if name not in self._tools:
            return f"Error: 未知工具 '{name}'。可用工具: {', '.join(self._tools.keys())}"

        try:
            args = json.loads(arguments_json) if arguments_json else {}
            if not isinstance(args, dict):
                return "Error: 工具参数必须是 JSON 对象。"
        except json.JSONDecodeError as e:
            return f"Error: 参数 JSON 解析失败: {e}"

        tool = self._tools[name]
        try:
            result = tool.func(**args)
            return str(result)
        except TypeError as e:
            return f"Error: 工具 '{name}' 参数不匹配: {e}"
        except Exception as e:
            return f"Error: 工具 '{name}' 执行异常: {e}"


# ---------------------------------------------------------------------------
# 下面提供几个简单、直观的内置工具实现
# ---------------------------------------------------------------------------

_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_ast(node: ast.AST) -> float:
    """用 AST 白名单安全求值数学表达式，避免直接使用危险的 eval()。"""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        return _SAFE_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
        return _SAFE_OPERATORS[type(node.op)](_eval_ast(node.operand))
    raise ValueError(f"不支持的表达式节点: {type(node).__name__}")


def calculator(expression: str) -> str:
    """计算四则运算及幂运算表达式，例如 '(12 + 8) * 3'。"""
    tree = ast.parse(expression, mode="eval")
    result = _eval_ast(tree)
    # 如果是整数结果，去掉多余的 .0
    if result.is_integer():
        return str(int(result))
    return str(round(result, 8))


def get_current_time() -> str:
    """获取当前本地日期和时间。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class NotePad:
    """受限于指定目录的简单记事本工具（演示沙箱路径安全校验）。"""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir.resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, filename: str) -> Path:
        # 只允许文件名，不允许路径穿越（如 ../../etc/passwd）
        clean_name = Path(filename).name
        if not clean_name or clean_name in {".", ".."}:
            raise ValueError("非法文件名")
        target = (self.base_dir / clean_name).resolve()
        if target.parent != self.base_dir:
            raise ValueError("禁止访问记事本目录之外的路径")
        return target

    def write_note(self, filename: str, content: str) -> str:
        path = self._safe_path(filename)
        path.write_text(content, encoding="utf-8")
        return f"已成功写入笔记 '{path.name}'（共 {len(content)} 字符）。"

    def read_note(self, filename: str) -> str:
        path = self._safe_path(filename)
        if not path.exists():
            return f"Error: 笔记 '{path.name}' 不存在。"
        return path.read_text(encoding="utf-8")


def create_default_registry(notes_dir: Path | None = None) -> ToolRegistry:
    """创建包含默认示例工具的注册表。"""
    registry = ToolRegistry()
    notepad = NotePad(notes_dir or (Path(__file__).parent / "workspace_notes"))

    registry.register(
        Tool(
            name="calculator",
            description="精确计算数学表达式（支持 + - * / // % ** 和括号）。当需要数学计算时必须使用它，不要心算。",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，例如 '(25 * 4) + 18'",
                    }
                },
                "required": ["expression"],
            },
            func=calculator,
        )
    )

    registry.register(
        Tool(
            name="get_current_time",
            description="获取当前系统的本地日期与时间（格式 YYYY-MM-DD HH:MM:SS）。",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
            func=get_current_time,
        )
    )

    registry.register(
        Tool(
            name="write_note",
            description="将文本内容保存到本地笔记文件中。",
            parameters={
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "笔记文件名，例如 'todo.txt'",
                    },
                    "content": {
                        "type": "string",
                        "description": "要写入的文本内容",
                    },
                },
                "required": ["filename", "content"],
            },
            func=notepad.write_note,
        )
    )

    registry.register(
        Tool(
            name="read_note",
            description="读取之前保存的本地笔记文件内容。",
            parameters={
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "要读取的笔记文件名，例如 'todo.txt'",
                    }
                },
                "required": ["filename"],
            },
            func=notepad.read_note,
        )
    )

    return registry
