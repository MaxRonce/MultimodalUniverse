#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 || $# > 3 )); then
    printf 'Usage: %s ZTF_ROOT MMU_ROOT [all|build-only]\n' "$0" >&2
    exit 2
fi

mode=${3:-all}
case "$mode" in
    all|build-only) ;;
    *) printf 'Expected all or build-only, got %s\n' "$mode" >&2; exit 2 ;;
esac

root=$(cd -- "$1" && pwd -P)
mmu_root=$(cd -- "$2" && pwd -P)
run="$root/runs/mmu-v1.6-clean30"
target="$mmu_root/MMU_ZTF_DR24_LightCurves"
logs="$run/logs"
partition=${ZTF_SLURM_PARTITION:-genx}
concurrency=${ZTF_PREP_CONCURRENCY:-8}
build_workers=${ZTF_HATS_WORKERS:-8}
build_memory=${ZTF_HATS_MEMORY:-128G}
shards=128

if [[ ! "$concurrency" =~ ^[1-9][0-9]{0,2}$ ]] || (( concurrency > shards )); then
    printf 'ZTF_PREP_CONCURRENCY must be between 1 and %s\n' "$shards" >&2
    exit 2
fi
if [[ ! "$build_workers" =~ ^[1-9][0-9]*$ ]]; then
    echo 'ZTF_HATS_WORKERS must be a positive integer' >&2
    exit 2
fi
if [[ ! -s "$root/download-complete.txt" ]]; then
    printf 'Download completion marker is missing under %s\n' "$root" >&2
    exit 1
fi

ZTF_PYTHON=${ZTF_PYTHON:-$root/venv/bin/python}
if [[ "$ZTF_PYTHON" != /* || ! -x "$ZTF_PYTHON" ]]; then
    printf 'Set ZTF_PYTHON to an absolute, executable Python with the MMU HATS dependencies: %s\n' \
        "$ZTF_PYTHON" >&2
    exit 1
fi
export ZTF_PYTHON

mkdir -p -- "$logs"
exec 9>"$run/submit.lock"
flock -n 9
if [[ $(stat -c %d -- "$run") != "$(stat -c %d -- "$mmu_root")" ]]; then
    echo 'Staging and publication must share a filesystem' >&2
    exit 1
fi
if [[ -e "$target" || -L "$target" ]]; then
    printf 'Collection path already exists: %s\n' "$target" >&2
    exit 1
fi

active=$(squeue --noheader --user="$(id -un)" --format='%A %F')
for stage in plan prepare build; do
    receipt="$run/$stage.job.id"
    if [[ -s "$receipt" ]]; then
        id=$(cat -- "$receipt")
        if awk -v id="$id" '$1 == id || $2 == id { found = 1 } END { exit !found }' <<< "$active"; then
            printf 'Job %s (%s) is already in Slurm for %s\n' "$id" "$stage" "$run" >&2
            exit 1
        fi
    fi
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
runner=scripts/ztf_dr24/rusty.sh
submit() {
    local stage=$1 job
    shift
    job=$(sbatch --parsable --partition="$partition" --export=ALL "$@") || return
    job=${job%%;*}
    if [[ ! "$job" =~ ^[0-9]+$ ]]; then
        printf 'Unexpected Slurm job ID: %s\n' "$job" >&2
        return 1
    fi
    printf '%s\n' "$job" > "$run/$stage.job.id"
    printf '%s\n' "$job"
}

dependency=()
if [[ "$mode" == all ]]; then
    plan=$(submit plan --job-name=ztf-clean30-plan --cpus-per-task=1 --mem=8G --time=02:00:00 \
        --output="$logs/plan-%j.log" "$runner" plan --root "$root" --run "$run" \
        --quality clean --min-points 30 --shards "$shards")
    printf 'Plan: %s\n' "$plan"
    prepare=$(submit prepare --job-name=ztf-clean30-prep --dependency="afterok:$plan" \
        --kill-on-invalid-dep=yes --array="0-$((shards-1))%$concurrency" \
        --cpus-per-task=2 --mem=16G --time=1-00:00:00 --output="$logs/prepare-%A_%a.log" \
        "$runner" prepare --run "$run")
    printf 'Preparation array: %s\n' "$prepare"
    dependency=(--dependency="afterok:$prepare" --kill-on-invalid-dep=yes)
elif [[ ! -s "$run/plan.json" || ! -d "$run/receipts" ]]; then
    printf 'A completed preparation is required for build-only: %s\n' "$run" >&2
    exit 1
fi

build=$(submit build --job-name=ztf-clean30-hats "${dependency[@]}" \
    --cpus-per-task="$build_workers" --mem="$build_memory" --time=2-00:00:00 \
    --output="$logs/build-%j.log" "$runner" build --run "$run" \
    --workers "$build_workers" --publish-to "$mmu_root")
printf 'Build: %s\nWork: %s\nCollection: %s\n' "$build" "$run" "$target"
