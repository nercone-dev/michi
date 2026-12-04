"""Writes the JSONL files of a pool, one pair (train, val) per part.

Each part runs in its own process and stops when its target size is
reached or its source is exhausted. A finished part leaves a `.done`
file with its counts, so that a build that is started again only runs
the parts that did not finish.

Held-out records: a record whose hash falls in 1/256 of the hash space
is never written to any training file, in any pool; it goes to the
validation file of the part until that is full. So the validation sets
never overlap any training data, also across pools that read the same
source.
"""

import hashlib
import json
import multiprocessing
import os
import sys
import time
import traceback
from typing import Dict, List, Optional, Tuple

from .hub import Hub
from .pools import Part, Pool
from .record import Record, RecordDict
from .sources import Sources


class Builder:
    LOG_EVERY: float = 60.0

    def __init__(self, pool: Pool, out_dir: str) -> None:
        self.pool = pool
        self.out_dir = out_dir

    def dir(self, split: str) -> str:
        return os.path.join(self.out_dir, self.pool.name, split)

    @staticmethod
    def held_out(line: str) -> bool:
        """One record in 256, by the first byte of its hash."""
        return hashlib.blake2b(line.encode("utf-8"), digest_size=8).digest()[0] == 0

    def size(self, r: RecordDict) -> int:
        return 1 if self.pool.groups else Record.tokens(r)

    def done_path(self, name: str) -> str:
        return os.path.join(self.dir("train"), name + ".done")

    def status(self) -> List[Tuple[str, float, Optional[Dict[str, float]]]]:
        out = []
        for name, target, _ in self.pool.parts():
            info = None
            if os.path.exists(self.done_path(name)):
                with open(self.done_path(name)) as f:
                    info = json.load(f)
            out.append((name, target, info))
        return out

    def run_part(self, name: str, target: float, part: Part) -> Dict[str, float]:
        """Write one part; returns its counts."""
        Sources.hub = Hub()
        limit = part.max_tokens or self.pool.max_tokens
        # At most what the held-out share of the part's own reading gives:
        # a small part would otherwise read far past its target to fill it.
        val_target = min(self.pool.val_tokens, target / 256)
        os.makedirs(self.dir("train"), exist_ok=True)
        os.makedirs(self.dir("val"), exist_ok=True)
        train_path = os.path.join(self.dir("train"), name + ".jsonl")
        val_path = os.path.join(self.dir("val"), name + ".jsonl")
        n_train = n_val = 0.0
        records = dropped = media = 0
        last = time.time()
        log = os.path.join(self.dir("train"), name + ".log")
        with open(train_path + ".part", "w", encoding="utf-8") as ft, \
                open(val_path + ".part", "w", encoding="utf-8") as fv, open(log, "a", encoding="utf-8") as flog:
            flog.write("start %s target %.0f\n" % (name, target))
            for r in part.source.records(Sources.hub, self.pool.reverse):
                if not self.pool.groups and "turns" in r:
                    n = Record.tokens(r)
                    if (limit is not None and n > limit) or (part.min_tokens is not None and n < part.min_tokens):
                        dropped += 1
                        continue
                line = json.dumps(r, ensure_ascii=False, separators=(",", ":"))
                n = self.size(r)
                if Builder.held_out(line):
                    if n_val < val_target:
                        fv.write(line + "\n")
                        n_val += n
                    if n_train >= target and n_val >= val_target:
                        break
                    continue
                if n_train >= target:
                    # Full: keep reading only to fill the validation file.
                    if n_val >= val_target:
                        break
                    continue
                ft.write(line + "\n")
                n_train += n
                records += 1
                if not self.pool.groups:
                    media += Record.media_tokens(r)
                if n_train >= target and n_val >= val_target:
                    break
                if time.time() - last > Builder.LOG_EVERY:
                    last = time.time()
                    flog.write("%s %.0f / %.0f (%.1f%%), val %.0f, records %d, dropped %d\n"
                               % (time.strftime("%H:%M:%S"), n_train, target, 100 * n_train / target, n_val, records, dropped))
                    flog.flush()
        os.replace(train_path + ".part", train_path)
        if n_val > 0:
            os.replace(val_path + ".part", val_path)
        else:
            os.remove(val_path + ".part")
        info = {"target": target, "train": n_train, "val": n_val, "records": records, "dropped": dropped, "media_tokens": media}
        with open(self.done_path(name), "w") as f:
            json.dump(info, f)
        return info

    def _child(self, index: int) -> None:
        name, target, part = self.pool.parts()[index]
        try:
            info = self.run_part(name, target, part)
            short = " (SHORT: source exhausted)" if info["train"] < 0.99 * target else ""
            print("done %s/%s: %.0f of %.0f%s" % (self.pool.name, name, info["train"], target, short), flush=True)
        except Exception:
            print("FAILED %s/%s:\n%s" % (self.pool.name, name, traceback.format_exc()), flush=True)
            sys.exit(1)

    def run(self, jobs: int, only: Optional[List[str]] = None) -> bool:
        """Build every unfinished part, `jobs` at a time, largest first.
        Returns whether all parts are finished."""
        todo = [i for i, (name, _, _) in enumerate(self.pool.parts())
                if not os.path.exists(self.done_path(name)) and (only is None or name in only)]
        todo.sort(key=lambda i: -self.pool.parts()[i][1])
        ctx = multiprocessing.get_context("fork")
        running: List[multiprocessing.process.BaseProcess] = []
        ok = True
        while todo or running:
            while todo and len(running) < jobs:
                p = ctx.Process(target=self._child, args=(todo.pop(0),))
                p.start()
                running.append(p)
            time.sleep(2)
            for p in [p for p in running if not p.is_alive()]:
                ok = ok and p.exitcode == 0
                running.remove(p)
        return ok and all(info is not None for _, _, info in self.status())
