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
if [[ -z "${ROMAN_PYTHON:-}" ]]; then
    venv="$ROMAN_ROOT/venv"
    if [[ ! -x "$venv/bin/python" ]]; then
        interpreter="${PYTHON:-python3.12}"
        if ! command -v "$interpreter" >/dev/null && [[ -z "${PYTHON:-}" ]]; then
            interpreter=python3
        fi
        "$interpreter" -m venv "$venv"
    fi
    export ROMAN_PYTHON="$venv/bin/python"
    "$ROMAN_PYTHON" -m pip install -r requirements-coadds.txt
fi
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
