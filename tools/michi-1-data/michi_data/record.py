"""Records of the `jsonl` input format of `michi prepare`.

A record is a document `{"text": ...}` or a conversation
`{"turns": [{"role", "thoughts"?, "contents"}]}` with the roles `system`,
`self` (the model) and `other`. Tool calls follow `docs/inference.md`
("Tools").
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .media import Audio, Content, Image

RecordDict = Dict[str, Any]
Turn = Dict[str, Any]


class Record:
    """Builds records and measures their size in tokens."""

    THINK = re.compile(r"^\s*<think>(.*?)</think>\s*", re.S)

    @staticmethod
    def document(text: Optional[str]) -> Optional[RecordDict]:
        if not text or not text.strip():
            return None
        return {"text": text}

    @staticmethod
    def data(text: str) -> Content:
        return {"type": "data", "text": text}

    @staticmethod
    def turn(role: str, contents: List[Content], thoughts: Optional[List[Content]] = None) -> Turn:
        t: Turn = {"role": role, "contents": contents}
        if thoughts:
            t["thoughts"] = thoughts
        return t

    @staticmethod
    def conversation(turns: List[Turn]) -> Optional[RecordDict]:
        turns = [t for t in turns if t["contents"] or t.get("thoughts")]
        if not any(t["role"] == "self" for t in turns):
            return None
        return {"turns": turns}

    @staticmethod
    def json_block(value: Any) -> Content:
        return Record.data(json.dumps(value, ensure_ascii=False, separators=(",", ":")))

    @staticmethod
    def tools_turn(tools: List[Any]) -> Turn:
        return Record.turn("system", [Record.json_block({"tools": tools})])

    @staticmethod
    def tool_call(name: str, arguments: Any) -> Content:
        return Record.json_block({"tool_call": {"name": name, "arguments": arguments}})

    @staticmethod
    def tool_result(name: str, content: Any) -> Content:
        return Record.json_block({"tool_result": {"name": name, "content": content}})

    @staticmethod
    def split_think(text: str) -> Tuple[Optional[str], str]:
        """Split a leading `<think>...</think>` block off a reply."""
        m = Record.THINK.match(text)
        if not m:
            return None, text
        return m.group(1).strip(), text[m.end():]

    @staticmethod
    def tokens(r: RecordDict) -> int:
        """Size in tokens: UTF-8 bytes of the text plus media tokens, plus a
        few structure tokens per turn and block (an estimate within a few
        tokens of what `michi prepare` writes)."""
        if "text" in r:
            return len(r["text"].encode("utf-8")) + 2
        n = 0
        for t in r["turns"]:
            n += 3  # turn start, role, turn end
            for c in t.get("thoughts", []) + t["contents"]:
                n += 2 + Record.content_tokens(c)
        return n

    @staticmethod
    def content_tokens(c: Content) -> int:
        if c["type"] == "visual":
            return Image.tokens(c)
        if c["type"] == "audio":
            return Audio.tokens(c)
        return len(c["text"].encode("utf-8"))

    @staticmethod
    def media_tokens(r: RecordDict) -> int:
        if "text" in r:
            return 0
        return sum(Record.content_tokens(c) for t in r["turns"] for c in t["contents"] if c["type"] != "data")
