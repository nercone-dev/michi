"""Command line: build the pools, write the shards, convert the benchmarks.

    python -m michi_data build POOL --work DIR [--jobs N] [--only PART ...]
    python -m michi_data status POOL --work DIR
    python -m michi_data prepare POOL --work DIR --data DIR [--michi PATH]
    python -m michi_data tasks --out DIR
"""

import argparse
import glob
import os
import subprocess
import sys
from typing import List

from .build import Builder
from .pools import Pools
from .tasks import Tasks


class Main:

    @staticmethod
    def build(args: argparse.Namespace) -> int:
        b = Builder(Pools.get(args.pool), args.work)
        ok = b.run(args.jobs, args.only)
        Main.print_status(b)
        return 0 if ok else 1

    @staticmethod
    def print_status(b: Builder) -> None:
        for name, target, info in b.status():
            if info is None:
                print("%-45s %14.0f  -" % (name, target))
            else:
                short = "  SHORT" if info["train"] < 0.99 * target else ""
                print("%-45s %14.0f  %14.0f  val %10.0f  dropped %8d%s" % (name, target, info["train"], info["val"], info["dropped"], short))

    @staticmethod
    def status(args: argparse.Namespace) -> int:
        Main.print_status(Builder(Pools.get(args.pool), args.work))
        return 0

    @staticmethod
    def prepare(args: argparse.Namespace) -> int:
        """Run `michi prepare` on the pool's train and val files."""
        pool = Pools.get(args.pool)
        b = Builder(pool, args.work)
        missing = [name for name, _, info in b.status() if info is None]
        if missing:
            print("unfinished parts: " + ", ".join(missing), file=sys.stderr)
            return 1
        for split in ("train", "val"):
            inputs: List[str] = sorted(glob.glob(os.path.join(b.dir(split), "*.jsonl")))
            if not inputs:
                continue
            out = os.path.join(args.data, pool.name, split)
            cmd = [args.michi, "prepare", "--format", "groups" if pool.groups else "jsonl", "--out", out]
            if pool.loss_roles:
                cmd += ["--loss-roles", pool.loss_roles]
            os.makedirs(out, exist_ok=True)
            print(" ".join(cmd[:6]) + " ... (%d inputs)" % len(inputs), flush=True)
            if subprocess.call(cmd + inputs) != 0:
                return 1
        return 0

    @staticmethod
    def tasks(args: argparse.Namespace) -> int:
        Tasks.write(args.out)
        return 0

    @staticmethod
    def main(argv: List[str]) -> int:
        ap = argparse.ArgumentParser(prog="michi_data")
        sub = ap.add_subparsers(dest="command", required=True)
        p = sub.add_parser("build")
        p.add_argument("pool")
        p.add_argument("--work", required=True)
        p.add_argument("--jobs", type=int, default=4)
        p.add_argument("--only", nargs="*")
        p.set_defaults(func=Main.build)
        p = sub.add_parser("status")
        p.add_argument("pool")
        p.add_argument("--work", required=True)
        p.set_defaults(func=Main.status)
        p = sub.add_parser("prepare")
        p.add_argument("pool")
        p.add_argument("--work", required=True)
        p.add_argument("--data", required=True)
        p.add_argument("--michi", default="target/release/michi")
        p.set_defaults(func=Main.prepare)
        p = sub.add_parser("tasks")
        p.add_argument("--out", required=True)
        p.set_defaults(func=Main.tasks)
        args = ap.parse_args(argv)
        return int(args.func(args))


if __name__ == "__main__":
    sys.exit(Main.main(sys.argv[1:]))
