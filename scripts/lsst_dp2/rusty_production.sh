#!/usr/bin/env bash
# Run with bash from the Rusty login node. Keep the checkout fixed until gather finishes.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
repo=$PWD
export RAW=/mnt/ceph/users/polymathic/mronceray
export ROOT=${DP2_PROD_ROOT:-$RAW/lsst_dp2_prod_i22_v1}
export PY=$HOME/MultimodalUniverse/.venv/bin/python
[[ -x "$PY" && "$ROOT" == "$RAW"/lsst_dp2_prod_i22_* ]] || exit 2
mkdir -p "$ROOT"/{logs,tmp}
log=$ROOT/logs
action=${1:-inventory}
export DP2_ARRAY_SIZE=${DP2_ARRAY_SIZE:-32}
if [[ "$action" == build || "$action" == resume ]]; then
    parallel=${DP2_PARALLEL:-32}
    if ! [[ "$DP2_ARRAY_SIZE" =~ ^[1-9][0-9]{0,2}$ && "$parallel" =~ ^[1-9][0-9]{0,2}$ ]]; then
        echo 'Use positive integers (1-999) for DP2_ARRAY_SIZE and DP2_PARALLEL' >&2
        exit 2
    fi
    if (( parallel > DP2_ARRAY_SIZE )); then parallel=$DP2_ARRAY_SIZE; fi
fi
if [[ "$action" == status ]]; then
    squeue -u "$USER" -n dp22-inv,dp22-tap,dp22-img,dp22-hats -o '%.22i %.12j %.2t %.12M %.30R'
    [[ ! -f "$ROOT/coverage.json" ]] || cat "$ROOT/coverage.json"
    if [[ -f "$ROOT/inputs/plan.json" ]]; then
        "$PY" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print("Receipts:",sum(1 for _ in p.glob("shards/*/validation.json")),"/",len(json.loads((p/"inputs/plan.json").read_text())["shards"]))' "$ROOT"
    fi
    for stage in inv tap hats; do
        if [[ -s "$log/$stage.id" ]]; then
            id=$(cat "$log/$stage.id")
            tail -n 4 "$log/$stage-$id."{out,err} 2>/dev/null || true
        fi
    done
    [[ ! -f "$ROOT/validation_report.json" ]] || head -n 12 "$ROOT/validation_report.json"
    exit 0
fi
case "$action" in inventory|build|resume|gather) ;; *) echo 'Use inventory, build, resume, gather or status'; exit 2;; esac
exec 9>"$ROOT/.submit.lock"
flock -n 9 || exit 1
jobs=$(squeue -h -u "$USER" -n dp22-inv,dp22-tap,dp22-img,dp22-hats -o '%i')
if [[ -n "$jobs" ]]; then echo "Production jobs already queued: $jobs"; exit 1; fi
if [[ -e "$ROOT/validation_report.json" ]]; then echo 'Final report exists; inspect it first'; exit 1; fi
git diff --quiet HEAD -- scripts/lsst_dp2 mmu || { echo 'Modified builder; use a clean checkout'; exit 1; }
export REV=$(git rev-parse HEAD)
export PARTIAL=${DP2_ALLOW_PARTIAL:-0}
unset RSP_TOKEN
worker='
set -eu
umask 077
[ "$(git rev-parse HEAD)" = "$REV" ]
git diff --quiet HEAD -- scripts/lsst_dp2 mmu
export TMPDIR="$ROOT/tmp/$SLURM_JOB_ID" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR"
export DASK_TEMPORARY_DIRECTORY="$TMPDIR"
set -- "$STAGE" --root "$ROOT" --raw "$RAW"
if [ "$PARTIAL" = 1 ]; then set -- "$@" --allow-partial; fi
exec "$PY" -u -m scripts.lsst_dp2.rusty_production "$@"
'
submit(){
    local label=$1 stage=$2 suffix=%j
    shift 2
    if [[ "$label" == img ]]; then suffix=%A_%a; fi
    export STAGE="$stage"
    id=$(sbatch --parsable --export=ALL --chdir="$repo" -p gen -N1 -n1 \
        --job-name="dp22-$label" --output="$log/$label-$suffix.out" \
        --error="$log/$label-$suffix.err" "$@" --wrap="$worker")
    id=${id%%;*}
    echo "$id" > "$log/$label.id"
    echo "$label=$id"
}
if [[ "$action" == inventory || "$action" == build ]]; then
    read -rsp 'Rubin read:tap token: ' RSP_TOKEN
    echo
    [[ -n "$RSP_TOKEN" ]]
    export RSP_TOKEN
    if [[ "$action" == inventory ]]; then
        submit inv inventory -c 2 --mem=16G -t 03:00:00
        exit
    fi
fi
[[ "${DP2_SPACE_CONFIRMED:-0}" == 1 ]] || { echo 'Confirm project quota and peak scratch budget first'; exit 1; }
if [[ "$action" == gather && ! -f "$ROOT/validation_report.json" ]]; then
    "$PY" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); plan=json.loads((p/"inputs/plan.json").read_text()); sys.exit(0 if all((p/"shards"/str(s["index"]).zfill(5)/"validation.json").exists() for s in plan["shards"]) else "Missing receipts; use resume")' "$ROOT"
fi
dep=()
if [[ "$action" == build ]]; then
    submit tap prepare -c 4 --mem=32G -t 3-00:00:00
    unset RSP_TOKEN
    dep=(--dependency="afterok:$id" --kill-on-invalid-dep=yes)
else
    [[ -f "$ROOT/inputs/plan.json" ]] || { echo 'Run build to finish TAP first'; exit 1; }
fi
if [[ "$action" != gather ]]; then
    submit img extract -c 8 --mem=48G -t 6-23:00:00 --array="0-$((DP2_ARRAY_SIZE-1))%$parallel" "${dep[@]}"
    dep=(--dependency="afterok:$id" --kill-on-invalid-dep=yes)
fi
submit hats gather -c 32 --mem=384G -t 6-23:00:00 "${dep[@]}"
