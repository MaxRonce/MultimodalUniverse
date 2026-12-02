#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
base=${GAIA_DR4_BASE:-/mnt/ceph/users/polymathic/external_data/astro/Gaia_DR4}
if ! python=$(command -v python3.11); then
    printf 'Load Python with module load python/3.11 and run this command again.\n' >&2
    exit 2
fi

GAIA_DR4_ROOT=$(mktemp -d "$base/esa-tmp.XXXXXX")
GAIA_DR4_PYTHON="$GAIA_DR4_ROOT/venv/bin/python"
export GAIA_DR4_ROOT GAIA_DR4_PYTHON
mkdir -p "$GAIA_DR4_ROOT/logs"
printf 'Run directory: %s\n' "$GAIA_DR4_ROOT"

if ! command -v uv >/dev/null && command -v module >/dev/null; then
    module load uv 2>/dev/null || true
fi
if command -v uv >/dev/null; then
    uv venv --python "$python" "$GAIA_DR4_ROOT/venv"
    install=(uv pip install --python "$GAIA_DR4_PYTHON" --link-mode copy)
else
    "$python" -m venv --without-pip "$GAIA_DR4_ROOT/venv"
    curl --fail --silent --show-error --location --retry 3 --max-time 120 \
        --proto '=https' --proto-redir '=https' \
        --output "$GAIA_DR4_ROOT/get-pip.py" https://bootstrap.pypa.io/get-pip.py
    "$GAIA_DR4_PYTHON" "$GAIA_DR4_ROOT/get-pip.py" --no-setuptools --no-wheel
    install=("$GAIA_DR4_PYTHON" -m pip install)
fi
"${install[@]}" --only-binary=:all: \
    'numpy>=1.26,<3' 'pyarrow>=24,<25' 'filelock>=3.25,<4' 'urllib3>=2.2,<3'
"$GAIA_DR4_PYTHON" -m scripts.gaia_dr4.esa --help >/dev/null

job=$(sbatch --parsable --partition=gen --job-name=gaia-esa-fast \
    --array='0-31%4' --time=2-00:00:00 --cpus-per-task=1 --mem=24G \
    --output="$GAIA_DR4_ROOT/logs/%x-%A_%a.log" \
    scripts/gaia_dr4/slurm_rusty.sh esa-prepare full --shards 32 --workers 8)
job=${job%%;*}
printf '%s\n' "$job" > "$GAIA_DR4_ROOT/job.id"
printf 'Job %s\nDossier %s\n' "$job" "$GAIA_DR4_ROOT"
squeue -j "$job"
