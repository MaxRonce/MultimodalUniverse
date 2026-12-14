#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 || $# > 3 )); then
    printf 'Usage: %s pilot WORK_ROOT [ESA_REGION] | (full|build-only) WORK_ROOT MMU_ROOT\n' "$0" >&2
    exit 2
fi
mode=$1
partition=${GAIA_DR4_SLURM_PARTITION:-genx}
mkdir -p -- "$2"
GAIA_DR4_ROOT=$(cd -- "$2" && pwd -P)
case "$mode" in
    pilot)
        array_options=()
        prepare_options=(--workers 1)
        if [[ -n ${3:-} ]]; then
            prepare_options+=(--region "$3")
        fi
        build_options=()
        prep_cpus=1 prep_mem=8G prep_time=02:00:00
        build_cpus=4 build_mem=24G build_time=04:00:00
        prepare_log="gaia-lc-pilot-prepare-%j.log"
        target="$GAIA_DR4_ROOT/pilot/hats/MMU_Gaia_DR4_LightCurves_pilot"
        ;;
    full|build-only)
        mode=full
        mmu_root=$(cd -- "${3:?Specify the MMU root}" && pwd -P)
        target="$mmu_root/MMU_Gaia_DR4_LightCurves"
        if [[ -e "$target" || -L "$target" ]]; then
            printf 'Output already exists: %s\n' "$target" >&2
            exit 1
        fi
        if [[ $(stat -c %d -- "$GAIA_DR4_ROOT") != "$(stat -c %d -- "$mmu_root")" ]]; then
            echo 'Work and publication directories must be on the same filesystem' >&2
            exit 1
        fi
        array_options=(--array='0-63%4')
        prepare_options=(--workers 4 --shards 64)
        build_options=(--publish-to "$mmu_root")
        prep_cpus=4 prep_mem=32G prep_time=12:00:00
        # A reducer materializes and sorts an entire partition of nested arrays.
        build_cpus=8 build_mem=128G build_time=2-00:00:00
        prepare_log="gaia-lc-full-prepare-%A_%a.log"
        ;;
    *) printf 'Expected pilot, full or build-only, got %s\n' "$mode" >&2; exit 2 ;;
esac

if [[ $1 == build-only && ( ! -s "$GAIA_DR4_ROOT/full/esa-plan.json" || ! -d "$GAIA_DR4_ROOT/full/prepared" ) ]]; then
    printf 'Missing full ESA plan or prepared data under %s/full\n' "$GAIA_DR4_ROOT" >&2
    exit 1
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
GAIA_DR4_REPO=$PWD
GAIA_DR4_PYTHON=${GAIA_DR4_PYTHON:-$GAIA_DR4_ROOT/venv/bin/python}
export GAIA_DR4_REPO GAIA_DR4_ROOT GAIA_DR4_PYTHON
"$GAIA_DR4_PYTHON" -c 'import duckdb, pyarrow, hats_import, lsdb, urllib3'

logs="$GAIA_DR4_ROOT/logs"
mkdir -p -- "$logs"
runner=scripts/gaia_dr4/slurm_rusty.sh
dependency=()
if [[ $1 != build-only ]]; then
    prep=$(sbatch --parsable --partition="$partition" --job-name="gaia-lc-$mode-prep" \
        --cpus-per-task="$prep_cpus" --mem="$prep_mem" --time="$prep_time" \
        --output="$logs/$prepare_log" "${array_options[@]}" \
        "$runner" lc-prepare "$mode" "${prepare_options[@]}")
    prep=${prep%%;*}
    printf '%s\n' "$prep" > "$GAIA_DR4_ROOT/$mode-prepare.job.id"
    printf 'Preparation job: %s\n' "$prep"
    dependency=(--dependency="afterok:$prep" --kill-on-invalid-dep=yes)
fi
build=$(sbatch --parsable --partition="$partition" --job-name="gaia-lc-$mode-build" \
    "${dependency[@]}" \
    --cpus-per-task="$build_cpus" --mem="$build_mem" --time="$build_time" \
    --output="$logs/gaia-lc-$mode-build-%j.log" "$runner" lc-build "$mode" "${build_options[@]}")
build=${build%%;*}
printf '%s\n' "$build" > "$GAIA_DR4_ROOT/$mode-build.job.id"
printf 'Build job: %s\nOutput: %s\n' "$build" "$target"
