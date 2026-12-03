#!/bin/bash
#SBATCH --job-name=lsst-dp2-net
#SBATCH --partition=gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00

set -euo pipefail

if (($# < 2 || $# > 3)); then
    echo "Usage: $0 RUN_DIRECTORY {sia|tap} [TASK_LIMIT]" >&2
    exit 2
fi
: "${RSP_TOKEN:?Export a Rubin access token before submitting}"
run=$(realpath -e -- "$1")
mode=$2
case "$mode" in
    sia|tap) ;;
    *) echo "Invalid discovery mode: $mode" >&2; exit 2 ;;
esac
for file in catalog/objects.parquet download_manifest.sqlite; do
    if [[ ! -s "$run/$file" ]]; then
        echo "Refusing to resume without the existing $run/$file" >&2
        exit 2
    fi
done
if [[ ! -d "$run/coadds" || ! -f scripts/lsst_dp2/download_coadds.py ]]; then
    echo "Use sbatch --chdir=CHECKOUT and the existing run directory" >&2
    exit 2
fi

args=(--discovery "$mode"
    --catalog "$run/catalog/objects.parquet"
    --mirror-root "$run/coadds"
    --manifest "$run/download_manifest.sqlite"
    --workers "${DP2_WORKERS:-4}"
    --requests-per-minute "${DP2_RPM:-68}"
    --max-attempts 20)
if (($# == 3)); then
    args+=(--task-limit "$3")
fi

# Use the same lock as the previous Rusty resume chain.
exec flock -n -E 75 "$run/.download.lock" \
    "${MMU_PYTHON:-$HOME/MultimodalUniverse/.venv/bin/python}" -u \
    -m scripts.lsst_dp2.download_coadds "${args[@]}"
