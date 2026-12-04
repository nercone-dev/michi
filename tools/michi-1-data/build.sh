#!/bin/bash
# build.sh POOL JOBS [PART...]
#
# Builds the pool POOL with JOBS parts at a time (`python -m michi_data
# build`). Parts that finished before are kept; unfinished ones (a
# `.jsonl.part` file left by a stopped build) are removed and written
# again from the start. Runs in the foreground; to keep it running after
# logging out:
#
#   setsid nohup tools/michi-1-data/build.sh pretrain 8 > build-pretrain.log 2>&1 < /dev/null &
#
# Environment (defaults in brackets):
#   MICHI_WORK        work directory [~/michi-work]
#   MICHI_POOLS       where the pools are written [$MICHI_WORK/pools]
#   MICHI_DATA_CACHE  downloads kept between runs [$MICHI_WORK/cache]
#   PYTHON            Python with the dependencies of pyproject.toml
#                     [$MICHI_WORK/venv/bin/python]
set -euo pipefail
if [ $# -lt 2 ]; then
    echo "usage: $0 POOL JOBS [PART...]" >&2
    exit 2
fi
pool=$1; jobs=$2; shift 2
here=$(cd "$(dirname "$0")" && pwd)
work=${MICHI_WORK:-$HOME/michi-work}
pools=${MICHI_POOLS:-$work/pools}
python=${PYTHON:-$work/venv/bin/python}
export MICHI_DATA_CACHE=${MICHI_DATA_CACHE:-$work/cache}

# Removing the unfinished parts of a build that is still running would
# break it.
if pgrep -f "[m]ichi_data build $pool " > /dev/null; then
    echo "$0: a build of $pool is already running" >&2
    exit 1
fi
for f in "$pools/$pool"/train/*.jsonl.part; do
    [ -e "$f" ] || continue
    n=$(basename "$f" .jsonl.part)
    rm -f "$pools/$pool/train/$n.jsonl.part" "$pools/$pool/val/$n.jsonl.part" "$pools/$pool/train/$n.log"
done
PYTHONPATH="$here" exec "$python" -m michi_data build "$pool" --work "$pools" --jobs "$jobs" "$@"
