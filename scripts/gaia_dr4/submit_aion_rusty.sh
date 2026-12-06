#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 || $# > 3 )) || [[ $# -eq 3 && ${3:-} != --quality ]]; then
    printf 'Usage: %s ESA_RUN_DIRECTORY MMU_DATASET_DIRECTORY [--quality]\n' "$0" >&2
    exit 2
fi
GAIA_DR4_ROOT=$(cd -- "$1" && pwd -P)
mmu_root=$(cd -- "$2" && pwd -P)
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
GAIA_DR4_REPO=$PWD
GAIA_DR4_PYTHON=${GAIA_DR4_PYTHON:-$GAIA_DR4_ROOT/venv/bin/python}
export GAIA_DR4_ROOT GAIA_DR4_REPO GAIA_DR4_PYTHON

"$GAIA_DR4_PYTHON" -c 'import hats_import, lsdb, pyarrow, urllib3, filelock'
job_prefix=aion
projection=--aion-scalars
publish=esa-publish-aion
join_memory=24G
if [[ ${3:-} == --quality ]]; then
    status=$("$GAIA_DR4_PYTHON" -m scripts.gaia_dr4.build --root "$GAIA_DR4_ROOT" \
        publish-quality --mmu-root "$mmu_root" --check)
    if [[ "$status" == published ]]; then
        printf 'Already enriched: %s/Gaia_dr4_aion\n' "$mmu_root"
        exit 0
    fi
    job_prefix=aion-quality
    projection=--aion-quality
    publish=esa-publish-aion-quality
    join_memory=32G
elif test ! -s "$GAIA_DR4_ROOT/work/esa/full/esa-plan.json"; then
    printf 'Missing ESA plan: %s/work/esa/full/esa-plan.json\n' "$GAIA_DR4_ROOT" >&2
    exit 1
elif [[ -e "$mmu_root/Gaia_dr4_aion" || -L "$mmu_root/Gaia_dr4_aion" ]]; then
    printf 'Output already exists: %s/Gaia_dr4_aion\n' "$mmu_root" >&2
    exit 1
fi
logs="$GAIA_DR4_ROOT/logs"
mkdir -p -- "$logs"
runner=scripts/gaia_dr4/slurm_rusty.sh

prep=$(sbatch --parsable --partition=genx --job-name="gaia-$job_prefix-join" \
    --array='0-31%4' --time=12:00:00 --cpus-per-task=4 --mem="$join_memory" \
    --output="$logs/%x-%A_%a.log" \
    "$runner" esa-prepare full "$projection" --shards 32 --workers 8)
prep=${prep%%;*}
printf '%s\n' "$prep" > "$GAIA_DR4_ROOT/$job_prefix-join.job.id"
printf 'Join job: %s\n' "$prep"

build=$(sbatch --parsable --partition=genx --job-name="gaia-$job_prefix-hats" \
    --dependency="afterok:$prep" --kill-on-invalid-dep=yes \
    --time=2-00:00:00 --cpus-per-task=16 --mem=128G \
    --output="$logs/%x-%j.log" "$runner" "$publish" "$mmu_root")
build=${build%%;*}
printf '%s\n' "$build" > "$GAIA_DR4_ROOT/$job_prefix-build.job.id"
printf 'HATS job: %s\nOutput: %s/Gaia_dr4_aion\n' "$build" "$mmu_root"
