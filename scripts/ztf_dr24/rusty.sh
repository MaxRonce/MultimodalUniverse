#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    download)
        if (( $# != 2 )); then
            echo 'Usage: rusty.sh download ROOT' >&2
            exit 2
        fi
        root=$2
        source_uri=s3://ipac-irsa-ztf/ztf/enhanced/dr24/lc/hats/
        aws_cli=${ZTF_AWS:-aws}
        mkdir -p -- "$root/raw"
        exec 9>"$root/download.lock"
        flock -n 9
        marker="$root/download-complete.txt"
        if [[ -f "$marker" ]]; then
            if [[ $(cat -- "$marker") != "$source_uri" ]]; then
                printf 'Unexpected download marker: %s\n' "$marker" >&2
                exit 1
            fi
            printf 'Mirror already complete at %s/raw\n' "$root"
            exit 0
        fi
        AWS_RETRY_MODE=${AWS_RETRY_MODE:-standard} AWS_MAX_ATTEMPTS=${AWS_MAX_ATTEMPTS:-10} \
            "$aws_cli" s3 sync "$source_uri" "$root/raw/" \
            --region us-east-1 --no-sign-request --no-progress
        test -s "$root/raw/collection.properties"
        printf '%s\n' "$source_uri" > "$marker.tmp"
        mv -- "$marker.tmp" "$marker"
        printf 'Mirror complete at %s/raw\n' "$root"
        ;;
    plan|prepare|build)
        # Submit from the MMU checkout so the same modules are available on the worker.
        cd -- "${SLURM_SUBMIT_DIR:-$PWD}"
        if [[ $1 == prepare && -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
            set -- "$@" --shard "$SLURM_ARRAY_TASK_ID"
        fi
        exec "${ZTF_PYTHON:-python}" -u -m scripts.ztf_dr24.build "$@"
        ;;
    *)
        echo 'Usage: rusty.sh {download|plan|prepare|build} ...' >&2
        exit 2
        ;;
esac
