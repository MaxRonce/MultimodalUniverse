#!/usr/bin/env bash
# Submit the full DAG or execute one of its Slurm stages.
set -euo pipefail

phase=${1:?Use submit, download, build, seed, sweeps, plan, coadds, extract, or ingest}
shift
script=scripts/legacy_north/slurm.sh
: "${NORTH_RAW:?Set NORTH_RAW to a shared archive cache}"
: "${NORTH_RUN:?Set NORTH_RUN to a shared build directory}"
: "${NORTH_OUT:?Set NORTH_OUT to a shared HATS output parent}"
for path in "$NORTH_RAW" "$NORTH_RUN" "$NORTH_OUT"; do
    if [[ "$path" != /* ]]; then
        printf 'North paths must be absolute: %s\n' "$path" >&2
        exit 2
    fi
done

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ "$phase" == submit || "$phase" == download || "$phase" == build ]]; then
    cd "$(dirname "${BASH_SOURCE[0]}")/../.."
else
    cd "${SLURM_SUBMIT_DIR:-$PWD}"
fi
python_cmd=(python -m scripts.legacy_north.build --raw "$NORTH_RAW" --run "$NORTH_RUN")

sweep_tasks=${NORTH_SWEEP_TASKS:-48}
transfer_tasks=${NORTH_TRANSFER_TASKS:-32}
extract_tasks=${NORTH_EXTRACT_TASKS:-96}
hats_nodes=${NORTH_HATS_NODES:-8}
hats_processes=${NORTH_HATS_PROCESSES:-12}
hats_cpus=${NORTH_HATS_CPUS:-16}
hats_memory=${NORTH_HATS_MEM:-128G}
hats_worker_memory=${NORTH_HATS_WORKER_MEM:-8GiB}
for value in "$sweep_tasks" "$transfer_tasks" "$extract_tasks" "$hats_nodes" "$hats_processes" "$hats_cpus"; do
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        printf 'Expected a positive integer in the North allocation: %s\n' "$value" >&2
        exit 2
    fi
done

submit() {
    local stage=$1 result
    shift
    result=$(sbatch --parsable --export=ALL --kill-on-invalid-dep=yes --job-name="north-$stage" \
        --output="$NORTH_RUN/logs/$stage-%A_%a.log" "${site_options[@]}" "$@" "$script" "$stage") || return
    printf '%s\n' "${result%%;*}"
}

case "$phase" in
    submit|download|build)
        site_options=("$@")
        mkdir -p "$NORTH_RUN/logs" "$NORTH_OUT"
        dependencies=()
        if [[ "$phase" != build ]]; then
            seed_job=$(submit seed --cpus-per-task=1 --mem=2G --time="${NORTH_SEED_TIME:-00:20:00}")
            printf 'seed %s\n' "$seed_job"
            sweeps_job=$(submit sweeps --dependency="afterok:$seed_job" \
                --array="0-$((sweep_tasks - 1))%${NORTH_SWEEP_ACTIVE:-8}" \
                --cpus-per-task="${NORTH_SWEEP_WORKERS:-4}" --mem="${NORTH_SWEEP_MEM:-12G}" \
                --time="${NORTH_SWEEP_TIME:-06:00:00}")
            printf 'sweeps %s\n' "$sweeps_job"
            plan_job=$(submit plan --dependency="afterok:$sweeps_job" --cpus-per-task=1 \
                --mem=8G --time="${NORTH_PLAN_TIME:-00:30:00}")
            printf 'plan %s\n' "$plan_job"
            coadds_job=$(submit coadds --dependency="afterok:$plan_job" \
                --array="0-$((transfer_tasks - 1))%${NORTH_TRANSFER_ACTIVE:-8}" \
                --cpus-per-task="${NORTH_TRANSFER_CPUS:-4}" --mem="${NORTH_TRANSFER_MEM:-8G}" \
                --time="${NORTH_TRANSFER_TIME:-24:00:00}")
            printf 'coadds %s\n' "$coadds_job"
            dependencies=(--dependency="afterok:$coadds_job")
        fi
        if [[ "$phase" != download ]]; then
            if [[ "$phase" == build && ! -s "$NORTH_RUN/plan.json" ]]; then
                echo 'Run the download stages before submitting the build.' >&2
                exit 2
            fi
            extract_job=$(submit extract "${dependencies[@]}" \
                --array="0-$((extract_tasks - 1))%${NORTH_EXTRACT_ACTIVE:-24}" \
                --cpus-per-task="${NORTH_EXTRACT_CPUS:-8}" --mem="${NORTH_EXTRACT_MEM:-24G}" \
                --time="${NORTH_EXTRACT_TIME:-24:00:00}")
            printf 'extract %s\n' "$extract_job"
            hats_job=$(submit ingest --dependency="afterok:$extract_job" \
                --nodes="$hats_nodes" --ntasks-per-node=1 --cpus-per-task="$hats_cpus" \
                --mem="$hats_memory" --time="${NORTH_HATS_TIME:-48:00:00}")
            printf 'ingest %s\n' "$hats_job"
        fi
        ;;
    seed)
        args=()
        if [[ -n ${NORTH_ARCHIVE_URL:-} ]]; then args+=(--archive "$NORTH_ARCHIVE_URL"); fi
        if [[ -n ${NORTH_PILOT_SWEEP:-} ]]; then args+=(--sweep "$NORTH_PILOT_SWEEP"); fi
        exec "${python_cmd[@]}" seed --release "${NORTH_RELEASE:-dr11}" "${args[@]}" "$@"
        ;;
    sweeps)
        exec "${python_cmd[@]}" sweeps --task "${SLURM_ARRAY_TASK_ID:-0}" --tasks "$sweep_tasks" \
            --workers "${NORTH_SWEEP_WORKERS:-4}" "$@"
        ;;
    plan)
        args=()
        if [[ -n ${NORTH_PILOT_BRICKS:-} ]]; then args+=(--max-bricks "$NORTH_PILOT_BRICKS"); fi
        exec "${python_cmd[@]}" plan --batch-rows "${NORTH_SHARD_ROWS:-2048}" "${args[@]}" "$@"
        ;;
    coadds)
        exec "${python_cmd[@]}" coadds --task "${SLURM_ARRAY_TASK_ID:-0}" --tasks "$transfer_tasks" \
            --workers "${NORTH_TRANSFERS_PER_TASK:-16}" "$@"
        ;;
    extract)
        exec "${python_cmd[@]}" extract --task "${SLURM_ARRAY_TASK_ID:-0}" --tasks "$extract_tasks" \
            --workers "${SLURM_CPUS_PER_TASK:-${NORTH_EXTRACT_CPUS:-8}}" \
            --row-group "${NORTH_ROW_GROUP:-24}" --compression "${NORTH_EXTRACT_ZSTD:-1}" "$@"
        ;;
    dask-worker)
        : "${NORTH_SCHEDULER_FILE:?Scheduler file is set by the ingest job}"
        spill=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/north-dask-${SLURM_JOB_ID}-${SLURM_PROCID}
        mkdir -p "$spill"
        exec dask worker --scheduler-file "$NORTH_SCHEDULER_FILE" --no-dashboard \
            --nworkers "$hats_processes" --nthreads 1 --memory-limit "$hats_worker_memory" \
            --local-directory "$spill"
        ;;
    ingest)
        : "${SLURM_JOB_ID:?Submit ingestion with sbatch or use the Python CLI for a local build}"
        allocated_nodes=${SLURM_JOB_NUM_NODES:-1}
        if (( hats_processes >= ${SLURM_CPUS_PER_TASK:-1} )); then
            echo 'Reserve at least one CPU per node beyond NORTH_HATS_PROCESSES for Dask overhead.' >&2
            exit 2
        fi
        mkdir -p "$NORTH_RUN/schedulers" "$NORTH_RUN/logs"
        export NORTH_SCHEDULER_FILE
        NORTH_SCHEDULER_FILE=$(mktemp -d "$NORTH_RUN/schedulers/job-$SLURM_JOB_ID.XXXXXX")/scheduler.json
        scheduler_pid= workers_pid=
        stop_cluster() {
            if [[ -n "$workers_pid" ]]; then kill "$workers_pid" 2>/dev/null || true; fi
            if [[ -n "$scheduler_pid" ]]; then kill "$scheduler_pid" 2>/dev/null || true; fi
            wait "${workers_pid:-0}" "${scheduler_pid:-0}" 2>/dev/null || true
        }
        trap stop_cluster EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM
        dask scheduler --scheduler-file "$NORTH_SCHEDULER_FILE" --no-dashboard \
            >"$NORTH_RUN/logs/scheduler-$SLURM_JOB_ID.log" 2>&1 &
        scheduler_pid=$!
        for ((i = 0; i < 120; i++)); do
            if [[ -s "$NORTH_SCHEDULER_FILE" ]]; then break; fi
            kill -0 "$scheduler_pid"
            sleep 1
        done
        if [[ ! -s "$NORTH_SCHEDULER_FILE" ]]; then
            echo "Dask scheduler did not publish $NORTH_SCHEDULER_FILE" >&2
            exit 1
        fi
        srun --overlap --kill-on-bad-exit=1 --nodes="$allocated_nodes" --ntasks="$allocated_nodes" \
            --ntasks-per-node=1 --output="$NORTH_RUN/logs/worker-%j-%t.log" bash "$script" dask-worker &
        workers_pid=$!
        args=()
        if [[ ${NORTH_HATS_RESUME:-0} == 1 ]]; then args+=(--resume); fi
        "${python_cmd[@]}" ingest --output-root "$NORTH_OUT" \
            --ingest-scratch "${NORTH_HATS_TMP:-$NORTH_RUN/hats-workspace}" \
            --scheduler-file "$NORTH_SCHEDULER_FILE" --workers "$((allocated_nodes * hats_processes))" \
            --verify-workers "${NORTH_VERIFY_WORKERS:-8}" \
            --highest-order "${NORTH_HIGHEST_ORDER:-10}" --lowest-order "${NORTH_LOWEST_ORDER:-4}" \
            --pixel-threshold "${NORTH_PIXEL_THRESHOLD:-1024}" --hats-batch "${NORTH_HATS_BATCH:-16}" \
            --compression "${NORTH_HATS_ZSTD:-3}" "${args[@]}" "$@"
        ;;
    *) printf 'Unknown North stage: %s\n' "$phase" >&2; exit 2 ;;
esac
