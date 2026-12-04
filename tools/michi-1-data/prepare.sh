#!/bin/bash
# prepare.sh POOL...
#
# Converts each built pool to the training data of the repository
# (`python -m michi_data prepare`, which runs `michi prepare`) and then
# marks it ready with `data/<pool>/.ready`, the file that
# tools/michi-1-train/series.sh waits for. A pool already marked ready is
# skipped.
#
# Environment (defaults in brackets):
#   MICHI_REPO        the repository [two directories above this script]
#   MICHI             the michi binary [$MICHI_REPO/target/release/michi]
#   MICHI_WORK        work directory [~/michi-work]
#   MICHI_POOLS       where the pools were written [$MICHI_WORK/pools]
#   MICHI_DATA_CACHE  downloads kept between runs [$MICHI_WORK/cache]
#   PYTHON            Python with the dependencies of pyproject.toml
#                     [$MICHI_WORK/venv/bin/python]
set -euo pipefail
if [ $# -lt 1 ]; then
    echo "usage: $0 POOL..." >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=${MICHI_REPO:-$(cd "$here/../.." && pwd)}
michi=${MICHI:-$repo/target/release/michi}
work=${MICHI_WORK:-$HOME/michi-work}
pools=${MICHI_POOLS:-$work/pools}
python=${PYTHON:-$work/venv/bin/python}
export MICHI_DATA_CACHE=${MICHI_DATA_CACHE:-$work/cache}

for pool in "$@"; do
    if [ -f "$repo/data/$pool/.ready" ]; then
        echo "$(date '+%F %T') skip $pool (ready)"
        continue
    fi
    echo "$(date '+%F %T') prepare $pool"
    PYTHONPATH="$here" "$python" -m michi_data prepare "$pool" --work "$pools" --data "$repo/data" --michi "$michi"
    touch "$repo/data/$pool/.ready"
    echo "$(date '+%F %T') ready $pool"
done
