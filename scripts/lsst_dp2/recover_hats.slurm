#!/bin/bash
#SBATCH --job-name=dp22-recover
#SBATCH --partition=gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=768G
#SBATCH --time=6-23:00:00

set -euo pipefail
umask 077
unset RSP_TOKEN
source_dir=${1:?Supply the original production run directory}
test -s "$source_dir/inputs/plan.json"
git diff --quiet HEAD -- scripts/lsst_dp2 mmu
git log -1 --oneline
export TMPDIR="$source_dir/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
export DASK_TEMPORARY_DIRECTORY="$TMPDIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONFAULTHANDLER=1
exec "$HOME/MultimodalUniverse/.venv/bin/python" -u -m scripts.lsst_dp2.recover_hats "$source_dir"

