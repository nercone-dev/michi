"""Conversion of chat datasets (OpenAI-style `messages`) to records."""

import json
from typing import Any, Dict, List, Optional

from .record import Record, RecordDict, Turn


class Chat:
    """Converts lists of `{"role", "content", ...}` messages.

    - `system` → `system`; `user` → `other`; `assistant` → `self`;
      `tool` (or `ipython`, `function`) → an `other` turn holding a
      `tool_result` block.
    - The model's reasoning comes from `reasoning_content` or from a
      leading `<think>...</think>` in its content, and goes into `thoughts`.
    - OpenAI-style `tool_calls` become `tool_call` blocks; the offered tools
      become a `system` turn of `{"tools": [...]}`.
    """

    ROLES: Dict[str, str] = {"system": "system", "user": "other", "human": "other", "assistant": "self", "gpt": "self"}
    TOOL_ROLES = ("tool", "ipython", "function")

    @staticmethod
    def tool_spec(t: Any) -> Optional[Dict[str, Any]]:
        """One offered tool as `{"name", "description", "parameters"}`."""
        if isinstance(t, str):
            try:
                t = json.loads(t)
            except ValueError:
                return None
        if not isinstance(t, dict):
            return None
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            t = t["function"]
        if "name" not in t:
            return None
        spec: Dict[str, Any] = {"name": t["name"]}
        if t.get("description"):
            spec["description"] = t["description"]
        if t.get("parameters") is not None:
            spec["parameters"] = t["parameters"]
        return spec

    @staticmethod
    def arguments(a: Any) -> Any:
        if isinstance(a, str):
            try:
                return json.loads(a)
            except ValueError:
                return a
        return a

    @staticmethod
    def record(messages: List[Dict[str, Any]], tools: Optional[List[Any]] = None, system: Optional[str] = None) -> Optional[RecordDict]:
        turns: List[Turn] = []
        specs = [s for s in (Chat.tool_spec(t) for t in (tools or [])) if s is not None]
        if system:
            turns.append(Record.turn("system", [Record.data(system)]))
        if specs:
            turns.append(Record.tools_turn(specs))
        last_call: Dict[str, str] = {}
        for m in messages:
            role = str(m.get("role") or m.get("from") or "")
            content = m.get("content", m.get("value"))
            if role in Chat.TOOL_ROLES:
                name = m.get("name") or last_call.get(str(m.get("tool_call_id", ""))) or last_call.get("", "tool")
                if isinstance(content, str):
                    content = Chat.arguments(content)
                turns.append(Record.turn("other", [Record.tool_result(str(name), content)]))
                continue
            if role not in Chat.ROLES:
                return None
            r = Chat.ROLES[role]
            text = content if isinstance(content, str) else ("" if content is None else json.dumps(content, ensure_ascii=False))
            thought: Optional[str] = m.get("reasoning_content") or None
            if r == "self":
                inline, text = Record.split_think(text)
                thought = thought or inline
            elif "<think>" in text:
                return None
            if r == "system" and specs and not text.strip():
                continue
            contents = [Record.data(text)] if text.strip() else []
            for c in m.get("tool_calls") or []:
                f = c.get("function", c)
                name = str(f.get("name", ""))
                if not name:
                    return None
                contents.append(Record.tool_call(name, Chat.arguments(f.get("arguments", {}))))
                last_call[str(c.get("id", ""))] = name
                last_call[""] = name
            if r == "self" and not contents and not thought:
                return None
            thoughts = [Record.data(thought.strip())] if thought and thought.strip() else None
            turns.append(Record.turn(r, contents, thoughts))
        return Record.conversation(turns)

    @staticmethod
    def pair(question: str, answer: str, thought: Optional[str] = None) -> Optional[RecordDict]:
        if not question or not answer:
            return None
        return Record.conversation([
            Record.turn("other", [Record.data(question)]),
            Record.turn("self", [Record.data(answer)], [Record.data(thought)] if thought else None),
        ])
