#!/bin/bash
# series.sh
#
# Runs the whole Michi 1 series in order (docs/training.md, "Order of the
# runs"): Base, Small, Embedding, Medium, Large, each model grown from the
# previous one. Can be started again at any time: a finished run (its
# `latest` names its last step) and an existing grown model are skipped,
# and an unfinished run resumes from its newest checkpoint.
#
# Before a run, waits for its data to be marked ready (`data/<pool>/.ready`,
# written by tools/michi-1-data/prepare.sh). Writes
# `runs/michi-1-<model>.finished` when a model's last run is done. Logs go
# to `runs/series.log` and, per run, `runs/<config>.log`. Stops at the
# first run that fails. To keep it running after logging out:
#
#   setsid nohup tools/michi-1-train/series.sh > /dev/null 2>&1 < /dev/null &
#
# Environment (defaults in brackets):
#   MICHI_REPO  the repository [two directories above this script]
#   MICHI       the michi binary [$MICHI_REPO/target/release/michi]
#   WAIT        seconds between checks for data [300]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=${MICHI_REPO:-$(cd "$here/../.." && pwd)}
michi=${MICHI:-$repo/target/release/michi}
wait=${WAIT:-300}
cd "$repo"
mkdir -p runs

log() { echo "$(date '+%F %T') $*" | tee -a runs/series.log; }

finished() { # finished CONFIG
    local out steps
    out=$(sed -n 's/^out_dir = "\(.*\)"/\1/p' "$1")
    steps=$(sed -n 's/^steps = \([0-9]*\)/\1/p' "$1")
    [ -f "$out/latest" ] && [ "$(cat "$out/latest")" = "$(printf 'step-%08d' "$steps")" ]
}

wait_data() { # wait_data POOL
    while [ ! -f "data/$1/.ready" ]; do sleep "$wait"; done
}

train() { # train CONFIG POOL...
    local cfg=configs/michi-1/$1.toml
    shift
    if finished "$cfg"; then log "skip $cfg (finished)"; return; fi
    for p in "$@"; do wait_data "$p"; done
    log "start $cfg"
    "$michi" train "$cfg" >> "runs/$(basename "$cfg" .toml).log" 2>&1 || true
    finished "$cfg" || { log "FAILED $cfg"; exit 1; }
    log "done $cfg"
}

grow() { # grow FROM MODEL OUT
    if [ -f "$3/latest" ]; then log "skip grow $3"; return; fi
    log "grow $1 -> $2"
    "$michi" grow --from "$1" --model "$2" --out "$3" >> runs/grow.log 2>&1 || { log "FAILED grow $3"; exit 1; }
}

train 0-base pretrain
train 0-base-anneal anneal
train 0-base-sft sft
touch runs/michi-1-base.finished

grow runs/michi-1-base michi-1-small runs/michi-1-small-grown
train 1-small pretrain
train 1-small-anneal anneal
train 1-small-sft sft
touch runs/michi-1-small.finished
train 4-embedding pairs
touch runs/michi-1-embedding.finished

grow runs/michi-1-small michi-1-medium runs/michi-1-medium-grown
train 2-medium pretrain
train 2-medium-anneal anneal-codemath
train 2-medium-sft sft
touch runs/michi-1-medium.finished

grow runs/michi-1-medium michi-1-large runs/michi-1-large-grown
train 3-large pretrain
train 3-large-anneal anneal-long
train 3-large-sft sft
touch runs/michi-1-large.finished
log "series finished"
