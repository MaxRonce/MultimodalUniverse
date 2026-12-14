#!/usr/bin/env bash
set -euo pipefail

: "${ROMAN_ROOT:?Set ROMAN_ROOT to a shared writable directory}"
mkdir -p "$ROMAN_ROOT/logs"
ROMAN_ROOT="$(cd "$ROMAN_ROOT" && pwd -P)"
export ROMAN_ROOT
cd "$(dirname "$0")"
export ROMAN_PRESET="${ROMAN_PRESET:-all-curated}"
export ROMAN_PILOT="${ROMAN_PILOT:-0}"
export ROMAN_JOBS="${ROMAN_JOBS:-8}"
export WANDB_PROJECT="${WANDB_PROJECT:-mmu-roman}"
export WANDB_MODE="${WANDB_MODE:-online}"

compatible_python() {
    command -v "$1" >/dev/null && "$1" -c 'import sys; sys.exit(sys.version_info < (3, 11))'
}

if [[ -z "${ROMAN_PYTHON:-}" ]]; then
    venv="$ROMAN_ROOT/venv"
    if [[ -d "$venv" ]] && ! compatible_python "$venv/bin/python"; then
        echo "Existing venv cannot run the Roman stack. Using a separate environment."
        venv="$ROMAN_ROOT/venv-roman"
    fi
    if [[ ! -x "$venv/bin/python" ]]; then
        for interpreter in "${PYTHON:-}" python3.12 python3.11 python3; do
            if compatible_python "$interpreter"; then
                "$interpreter" -m venv "$venv"
                break
            fi
        done
    fi
    if [[ ! -x "$venv/bin/python" ]]; then
        echo "Bootstrapping Python 3.12 on shared storage"
        export UV_PYTHON_INSTALL_DIR="$ROMAN_ROOT/managed-python"
        uv_bin="$(command -v uv || true)"
        if [[ -z "$uv_bin" ]]; then
            uv_bin="$ROMAN_ROOT/bootstrap/bin/uv"
            if [[ ! -x "$uv_bin" ]]; then
                bootstrap_python=python3
                if [[ -x "$ROMAN_ROOT/venv/bin/python" ]]; then
                    bootstrap_python="$ROMAN_ROOT/venv/bin/python"
                fi
                "$bootstrap_python" -m pip install --target "$ROMAN_ROOT/bootstrap" 'uv>=0.6'
            fi
        fi
        "$uv_bin" venv --python 3.12 --seed "$venv"
    fi
    export ROMAN_PYTHON="$venv/bin/python"
    "$ROMAN_PYTHON" -m pip install --upgrade 'pip>=24'
    "$ROMAN_PYTHON" -m pip install -r requirements-coadds.txt
fi
if ! compatible_python "$ROMAN_PYTHON"; then
    echo "Roman needs Python >=3.11. Set ROMAN_PYTHON to a compatible environment." >&2
    exit 1
fi
"$ROMAN_PYTHON" -c 'import sys, astroquery, roman_datamodels
from astroquery.mast import MastMissions
from packaging.version import Version
print("Python", sys.version.split()[0], "astroquery", astroquery.__version__, "roman_datamodels", roman_datamodels.__version__)
if Version(astroquery.__version__) < Version("0.4.12") or not MastMissions(mission="roman_wfi").get_dataset_kwd():
    raise SystemExit("Install astroquery >=0.4.12 for Roman WFI support")'
echo "$ROMAN_PYTHON" > "$ROMAN_ROOT/python-path.txt"
"$ROMAN_PYTHON" -m unittest -bq test_mosaics
action=plan
if [[ "${ROMAN_PREFETCH:-0}" == 1 && "${ROMAN_PLAN_ONLY:-0}" != 1 ]]; then action=prefetch; fi
"$ROMAN_PYTHON" mosaics.py "$action" "$ROMAN_ROOT" --preset "$ROMAN_PRESET" \
    --pilot "$ROMAN_PILOT" --jobs "$ROMAN_JOBS"
if [[ "${ROMAN_PLAN_ONLY:-0}" == 1 ]]; then exit 0; fi
if [[ "$WANDB_MODE" == online && -t 0 && -z "${WANDB_API_KEY:-}" ]]; then
    "$ROMAN_PYTHON" -m wandb login
fi
sbatch --job-name=roman-l3 --chdir="$PWD" --export=ALL \
    --cpus-per-task="$ROMAN_JOBS" --mem-per-cpu=5G --time=24:00:00 \
    --output="$ROMAN_ROOT/logs/coadds-%j.log" "$@" coadds.slurm
