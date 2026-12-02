#!/usr/bin/env bash
set -euo pipefail

# Slurm runs a spooled copy of this script, outside the checkout.
cd -- "${GAIA_DR4_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
export GAIA_DR4_ROOT=${GAIA_DR4_ROOT:-/mnt/ceph/users/polymathic/external_data/astro/Gaia_DR4}
python=${GAIA_DR4_PYTHON:-$GAIA_DR4_ROOT/.venv/bin/python}
stage=${1:?Specify download, coordinates, prepare, build, esa-prepare, or esa-build}
selection=${2:-}

if [[ "$selection" == array || "$selection" == array-full ]]; then
    task=${SLURM_ARRAY_TASK_ID:?Submit this stage as a Slurm array}
    if [[ "$selection" == array-full && "$stage" != download ]]; then
        echo 'array-full is only supported for download' >&2
        exit 2
    fi
    if [[ "$selection" == array-full && "$task" == 0 ]]; then
        selection=astrometry
    else
        (( task >= 1 && task <= 10 )) || { echo 'Expected an XP Slurm task from 1 to 10' >&2; exit 2; }
        printf -v selection 'part%02d' "$task"
    fi
fi

build=("$python" -m scripts.gaia_dr4.build --root "$GAIA_DR4_ROOT")
case "$stage" in
    download) exec bash scripts/gaia_dr4/download_rusty.sh download "$selection" ;;
    coordinates) exec "${build[@]}" coordinates ;;
    prepare)
        mode=full
        extra=()
        if [[ "$selection" == pilot ]]; then
            mode=pilot
            extra=(--max-rows "${GAIA_DR4_PILOT_ROWS:-50000}")
        fi
        exec "${build[@]}" prepare --run "$GAIA_DR4_ROOT/work/$mode" --part "$selection" "${extra[@]}"
        ;;
    esa-prepare)
        case "$selection" in pilot|full) ;; *) echo 'Specify pilot or full' >&2; exit 2 ;; esac
        shift 2
        exec "$python" -m scripts.gaia_dr4.esa --root "$GAIA_DR4_ROOT" --mode "$selection" "$@"
        ;;
    build|esa-build)
        case "$selection" in pilot|full) ;; *) echo 'Specify pilot or full' >&2; exit 2 ;; esac
        shift 2
        workers=${GAIA_DR4_WORKERS:-${SLURM_CPUS_PER_TASK:-4}}
        work="$GAIA_DR4_ROOT/work/$selection"
        output="$GAIA_DR4_ROOT/hats"
        if [[ "$stage" == esa-build ]]; then
            work="$GAIA_DR4_ROOT/work/esa/$selection"
            output="$GAIA_DR4_ROOT/hats/esa"
        fi
        if [[ -n "${SLURM_TMPDIR:-}" ]]; then
            export DASK_TEMPORARY_DIRECTORY=${DASK_TEMPORARY_DIRECTORY:-$SLURM_TMPDIR}
        fi
        exec "${build[@]}" build --mode "$selection" --run "$work" \
            --output "$output" --workers "$workers" \
            --code-revision "$(git rev-parse HEAD)" "$@"
        ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
