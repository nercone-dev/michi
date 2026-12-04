"""Benchmark task files for `michi tasks` (`docs/inference.md`, "Benchmark
tasks"). The benchmarks are held out: none of their sources is in a pool.

Tasks that need code execution (HumanEval+, MBPP+, LiveCodeBench) or
instruction checkers (IFEval) are not converted: `michi tasks` has no
sandbox or checker for them.
"""

import csv
import hashlib
import io
import json
import os
from typing import Any, Callable, Dict, Iterable, List, Tuple

from .chat import Chat
from .hub import Hub, Row
from .record import Record

Task = Dict[str, Any]


class Tasks:

    @staticmethod
    def _ask(suite: str, question: str, **fields: Any) -> Task:
        t: Task = {"suite": suite, "turns": [{"role": "other", "contents": [{"type": "data", "text": question}]}]}
        t.update(fields)
        return t

    @staticmethod
    def _choices(suite: str, question: str, choices: List[str], answer: int) -> Task:
        return Tasks._ask(suite, question, choices=[str(c) for c in choices], answer=answer)

    @staticmethod
    def gsm8k(r: Row) -> Iterable[Task]:
        answer = r["answer"].split("####")[-1].strip().replace(",", "")
        yield Tasks._ask("gsm8k", r["question"], answer=answer, match="number")

    @staticmethod
    def mgsm_ja(r: Row) -> Iterable[Task]:
        yield Tasks._ask("mgsm-ja", r["question"], answer=str(r["answer_number"]), match="number")

    @staticmethod
    def math500(r: Row) -> Iterable[Task]:
        yield Tasks._ask("math500", r["problem"] + "\n\nPut the final answer inside \\boxed{}.", answer="\\boxed{%s}" % r["answer"], match="contains")

    @staticmethod
    def mmlu(r: Row) -> Iterable[Task]:
        yield Tasks._choices("mmlu", r["question"], r["choices"], int(r["answer"]))

    @staticmethod
    def mmlu_pro(r: Row) -> Iterable[Task]:
        yield Tasks._choices("mmlu-pro", r["question"], r["options"], int(r["answer_index"]))

    @staticmethod
    def arc(suite: str) -> Callable[[Row], Iterable[Task]]:
        def convert(r: Row) -> Iterable[Task]:
            labels = r["choices"]["label"]
            if r["answerKey"] in labels:
                yield Tasks._choices(suite, r["question"], r["choices"]["text"], labels.index(r["answerKey"]))
        return convert

    @staticmethod
    def mmmlu_ja(r: Row) -> Iterable[Task]:
        letters = ["A", "B", "C", "D"]
        if r.get("Answer") in letters:
            yield Tasks._choices("mmmlu-ja", r["Question"], [r[x] for x in letters], letters.index(r["Answer"]))

    @staticmethod
    def gpqa(r: Row) -> Iterable[Task]:
        options = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        # A fixed shuffle per question, so the correct answer is not always first.
        k = hashlib.blake2b(r["Question"].encode("utf-8"), digest_size=1).digest()[0] % 4
        options = options[k:] + options[:k]
        yield Tasks._choices("gpqa-diamond", r["Question"].strip(), [o.strip() for o in options], (4 - k) % 4)

    @staticmethod
    def when2call(r: Row) -> Iterable[Task]:
        """When2Call's multiple-choice test: which reply (a tool call, a
        follow-up question, "cannot answer", or a direct answer) fits. The
        tools and the tool-call reply are written as in training (`Chat`)."""
        specs = [s for s in (Chat.tool_spec(t) for t in r.get("tools") or []) if s is not None]
        options = r.get("answers") or {}
        order = sorted(options)
        if r.get("correct_answer") not in order:
            return
        turns = [Record.tools_turn(specs)] if specs else []
        turns.append(Record.turn("other", [Record.data(r["question"])]))
        yield {"suite": "when2call", "turns": turns, "choices": [Tasks._reply(options[k]) for k in order],
               "answer": order.index(r["correct_answer"])}

    @staticmethod
    def _reply(v: Any) -> str:
        """A When2Call answer as the model's reply text: a tool call (a JSON
        object with `name` and `arguments`) becomes a `tool_call` block."""
        call = Chat.arguments(v)
        if isinstance(call, dict) and "name" in call and "arguments" in call:
            return Record.tool_call(str(call["name"]), Chat.arguments(call["arguments"]))["text"]
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def suites() -> Dict[str, Tuple[str, List[str], Callable[[Row], Iterable[Task]]]]:
        return {
            "gsm8k": ("openai/gsm8k", ["main/test-*.parquet"], Tasks.gsm8k),
            "mgsm-ja": ("juletxara/mgsm", ["ja/test-*.parquet"], Tasks.mgsm_ja),
            "math500": ("HuggingFaceH4/MATH-500", ["test.jsonl"], Tasks.math500),
            "mmlu": ("cais/mmlu", ["all/test-*.parquet"], Tasks.mmlu),
            "mmlu-pro": ("TIGER-Lab/MMLU-Pro", ["data/test-*.parquet"], Tasks.mmlu_pro),
            "arc-challenge": ("allenai/ai2_arc", ["ARC-Challenge/test-*.parquet"], Tasks.arc("arc-challenge")),
            "arc-easy": ("allenai/ai2_arc", ["ARC-Easy/test-*.parquet"], Tasks.arc("arc-easy")),
            "mmmlu-ja": ("openai/MMMLU", ["test/mmlu_JA-JP.csv"], Tasks.mmmlu_ja),
            "gpqa-diamond": ("Idavidrein/gpqa", ["gpqa_diamond.csv"], Tasks.gpqa),
            "when2call": ("nvidia/When2Call", ["test/when2call_test_mcq.jsonl"], Tasks.when2call),
        }

    @staticmethod
    def write(out_dir: str) -> None:
        hub = Hub()
        os.makedirs(out_dir, exist_ok=True)
        for suite, (repo, patterns, convert) in Tasks.suites().items():
            n = 0
            with open(os.path.join(out_dir, suite + ".jsonl"), "w", encoding="utf-8") as f:
                for file in hub.files(repo, patterns):
                    rows: Iterable[Row]
                    if file.endswith(".csv"):
                        with hub.fs.open(hub.path(repo, file), "r", encoding="utf-8") as fh:
                            rows = list(csv.DictReader(io.StringIO(fh.read())))
                    else:
                        rows = hub.rows(repo, file)
                    for r in rows:
                        for t in convert(r):
                            f.write(json.dumps(t, ensure_ascii=False) + "\n")
                            n += 1
            print("%s: %d tasks" % (suite, n), flush=True)
