#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    printf 'Usage: %s ESA_RUN_DIRECTORY MMU_DATASET_DIRECTORY\n' "$0" >&2
    exit 2
fi
GAIA_DR4_ROOT=$(cd -- "$1" && pwd -P)
mmu_root=$(cd -- "$2" && pwd -P)
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
GAIA_DR4_REPO=$PWD
GAIA_DR4_PYTHON=${GAIA_DR4_PYTHON:-$GAIA_DR4_ROOT/venv/bin/python}
export GAIA_DR4_ROOT GAIA_DR4_REPO GAIA_DR4_PYTHON

test -s "$GAIA_DR4_ROOT/work/esa/full/esa-plan.json"
if [[ -e "$mmu_root/Gaia_dr4_aion" || -L "$mmu_root/Gaia_dr4_aion" ]]; then
    printf 'Output already exists: %s/Gaia_dr4_aion\n' "$mmu_root" >&2
    exit 1
fi
"$GAIA_DR4_PYTHON" -c 'import hats_import, lsdb, pyarrow, urllib3, filelock'
logs="$GAIA_DR4_ROOT/logs"
mkdir -p -- "$logs"
runner=scripts/gaia_dr4/slurm_rusty.sh

prep=$(sbatch --parsable --partition=genx --job-name=gaia-aion-join \
    --array='0-31%4' --time=12:00:00 --cpus-per-task=4 --mem=24G \
    --output="$logs/%x-%A_%a.log" \
    "$runner" esa-prepare full --aion-scalars --shards 32 --workers 8)
prep=${prep%%;*}
printf '%s\n' "$prep" > "$GAIA_DR4_ROOT/aion-join.job.id"
printf 'Join job: %s\n' "$prep"

build=$(sbatch --parsable --partition=genx --job-name=gaia-aion-hats \
    --dependency="afterok:$prep" --kill-on-invalid-dep=yes \
    --time=2-00:00:00 --cpus-per-task=16 --mem=128G \
    --output="$logs/%x-%j.log" "$runner" esa-publish-aion "$mmu_root")
build=${build%%;*}
printf '%s\n' "$build" > "$GAIA_DR4_ROOT/aion-build.job.id"
printf 'HATS job: %s\nOutput: %s/Gaia_dr4_aion\n' "$build" "$mmu_root"
