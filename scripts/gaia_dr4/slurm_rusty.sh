#!/usr/bin/env bash
set -euo pipefail

# Slurm runs a spooled copy of this script, outside the checkout.
cd -- "${GAIA_DR4_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
export GAIA_DR4_ROOT=${GAIA_DR4_ROOT:-/mnt/ceph/users/polymathic/external_data/astro/Gaia_DR4}
python=${GAIA_DR4_PYTHON:-$GAIA_DR4_ROOT/.venv/bin/python}
stage=${1:?Specify a Gaia DR4 stage}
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
    lc-prepare|lc-build)
        case "$selection" in pilot|full) ;; *) echo 'Specify pilot or full' >&2; exit 2 ;; esac
        shift 2
        lightcurves=("$python" -u -m scripts.gaia_dr4.lightcurves --root "$GAIA_DR4_ROOT")
        if [[ "$stage" == lc-prepare ]]; then
            exec "${lightcurves[@]}" prepare --mode "$selection" "$@"
        fi
        if [[ -n "${SLURM_TMPDIR:-}" ]]; then
            export DASK_TEMPORARY_DIRECTORY=${DASK_TEMPORARY_DIRECTORY:-$SLURM_TMPDIR}
        fi
        export DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP=${DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP:-120s}
        exec "${lightcurves[@]}" build --mode "$selection" \
            --workers "${SLURM_CPUS_PER_TASK:-4}" --code-revision "$(git rev-parse HEAD)" "$@"
        ;;
    esa-publish-aion|esa-publish-aion-quality)
        mmu_root=${2:?Specify the MMU dataset root}
        name=Gaia_dr4_aion
        work="$GAIA_DR4_ROOT/work/esa/full-aion"
        output="$GAIA_DR4_ROOT/mmu-hats-aion"
        if [[ "$stage" == esa-publish-aion-quality ]]; then
            work+=-quality
            output+=-quality
            status=$("${build[@]}" publish-quality --mmu-root "$mmu_root" --check)
            if [[ "$status" == published ]]; then
                printf 'Already published: %s/%s\n' "$mmu_root" "$name"
                exit 0
            fi
        fi
        collection="$output/$name"
        final="$mmu_root/$name"
        mkdir -p -- "$output"
        if [[ "$stage" == esa-publish-aion && ( -e "$final" || -L "$final" ) ]]; then
            printf 'Output already exists: %s\n' "$final" >&2
            exit 1
        fi
        if [[ $(stat -c %d -- "$output") != "$(stat -c %d -- "$mmu_root")" ]]; then
            echo 'The staging and MMU directories must be on the same filesystem' >&2
            exit 1
        fi
        if [[ ! -s "$collection/gaia-dr4-xp-build.json" ]]; then
            resume=()
            if [[ -f "$output/_hats_ingest_scratch/hats_import_$name/.mmu_hats_owned.json" ]]; then
                resume=(--resume)
            fi
            bash scripts/gaia_dr4/slurm_rusty.sh esa-build full \
                --run "$work" \
                --output "$output" --catalog-name "$name" "${resume[@]}"
        fi
        if [[ "$stage" == esa-publish-aion-quality ]]; then
            "${build[@]}" publish-quality --mmu-root "$mmu_root"
            printf 'Published: %s\nPrevious catalog: %s/mmu-backups/%s\n' "$final" "$GAIA_DR4_ROOT" "$name"
            exit 0
        fi
        mv -nT -- "$collection" "$final"
        if [[ -e "$collection" || ! -s "$final/gaia-dr4-xp-build.json" ]]; then
            printf 'Publication failed: %s\n' "$final" >&2
            exit 1
        fi
        printf 'Published: %s\n' "$final"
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
