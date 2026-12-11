#!/usr/bin/env bash
set -euo pipefail

aws_for_download() {
    local root=$1 candidate
    candidate=${ZTF_AWS:-$root/tools/bin/aws}
    if [[ -z ${ZTF_AWS:-} && ! -x "$candidate" ]]; then
        candidate=aws
    fi
    if ! command -v "$candidate" >/dev/null; then
        printf 'AWS CLI introuvable (%s). Depuis le noeud de connexion, lancer :\n' "$candidate" >&2
        printf '  bash scripts/ztf_dr24/rusty.sh setup-aws %q\n' "$root" >&2
        return 127
    fi
    printf '%s\n' "$candidate"
}

case "${1:-}" in
    setup-aws)
        if (( $# != 2 )); then
            echo 'Usage: rusty.sh setup-aws ROOT' >&2
            exit 2
        fi
        mkdir -p -- "$2/tools/bin"
        tools_dir=$(cd -- "$2/tools" && pwd -P)
        exec 9>"$tools_dir/setup-aws.lock"
        flock 9
        aws_cli="$tools_dir/bin/aws"
        if [[ ! -x "$aws_cli" ]]; then
            arch=$(uname -m)
            case "$arch" in
                x86_64|aarch64) ;;
                *) printf 'Architecture AWS CLI non prise en charge : %s\n' "$arch" >&2; exit 1 ;;
            esac
            tmp=$(mktemp -d)
            trap 'rm -rf -- "$tmp"' EXIT
            curl --fail --location --silent --show-error --retry 3 \
                "https://awscli.amazonaws.com/awscli-exe-linux-$arch.zip" --output "$tmp/awscliv2.zip"
            unzip -q "$tmp/awscliv2.zip" -d "$tmp"
            "$tmp/aws/install" --install-dir "$tools_dir/aws-cli" --bin-dir "$tools_dir/bin" --update
        fi
        "$aws_cli" --version
        ;;
    download)
        if (( $# != 2 )); then
            echo 'Usage: rusty.sh download ROOT' >&2
            exit 2
        fi
        root=$2
        source_uri=s3://ipac-irsa-ztf/ztf/enhanced/dr24/lc/hats/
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
        aws_cli=$(aws_for_download "$root")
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
        echo 'Usage: rusty.sh {setup-aws|download|plan|prepare|build} ...' >&2
        exit 2
        ;;
esac
