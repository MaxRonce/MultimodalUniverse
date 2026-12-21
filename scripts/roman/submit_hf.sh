#!/usr/bin/env bash
# Run from the login node. Never pass a token on the command line.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
base=/mnt/ceph/users/polymathic/mronceray/roman
export ROMAN_HF_WORK="$base/quality/hf-release"
work="$ROMAN_HF_WORK"
mkdir -p "$work"
py="$work/venv/bin/python"
case "${1:-push}" in
  watch)
    id=$(cat "$work/last-job")
    [[ "$id" =~ ^[0-9]+$ ]]
    while true; do
      date
      sacct -X -j "$id" --format=JobID,State,Elapsed,Timelimit,ExitCode || true
      if [[ -f "$work/status.json" ]]; then
        "$py" -m json.tool "$work/status.json"
      fi
      tail -n 4 "$work/$id.log" 2>/dev/null || true
      active=$(squeue -h --me -j "$id" -o '%T' 2>/dev/null || true)
      [[ -n "$active" ]] || break
      sleep 30
    done
    exit 0 ;;
  preview) export ROMAN_HF_PREVIEW=1 ;;
  push) export ROMAN_HF_PREVIEW=0 ;;
  *) echo "Use preview, push or watch"; exit 2 ;;
esac
exec 8>"$work/submit.lock"
flock -n 8 || exit 1
if [[ -n $(squeue --me -h -n roman-hf -o '%i') ]]; then
    echo "Roman HF job already queued. Use watch."; exit 1
fi
if [[ ! -f "$work/ready" ]]; then
    "$(cat "$base/inventory/hats-python-path.txt")" -m venv "$work/venv"
    "$py" -m pip install 'huggingface_hub>=1.4,<2' 'numpy>=1.26,<3' 'pyarrow>=18,<26'
    "$py" -m pip freeze > "$work/requirements.lock"
    touch "$work/ready"
fi
export HF_ENDPOINT=https://huggingface.co
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_ETAG_TIMEOUT=60
export HF_HUB_DOWNLOAD_TIMEOUT=180
export HF_XET_NUM_CONCURRENT_RANGE_GETS=4
if [[ $ROMAN_HF_PREVIEW == 0 ]]; then
    if ! "$py" -c 'from huggingface_hub import get_token; import sys; sys.exit(not get_token())'; then
        "$work/venv/bin/hf" auth login
    fi
    "$py" -c 'import inspect; from huggingface_hub import HfApi,get_token; a=HfApi(token=get_token()); print("HF user",a.whoami()["name"]); a.auth_check(repo_id="MaxRonce/MMU_Roman_WFI",repo_type="dataset",**({"write":True} if "write" in inspect.signature(a.auth_check).parameters else {}))'
fi
export ROMAN_HF_SCRIPT="$PWD/push_roman_hf.py"
test -s "$ROMAN_HF_SCRIPT"
id=$(sbatch --parsable --export=ALL --job-name=roman-hf --partition=gen \
    --time=6-00:00:00 --mem=48G --cpus-per-task=8 --output="$work/%j.log" <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$ROMAN_HF_WORK"
export HF_XET_CACHE="${SLURM_TMPDIR:-/tmp}/roman-xet-$SLURM_JOB_ID"
export OMP_NUM_THREADS=1
exec flock -n upload.lock ./venv/bin/python -u "$ROMAN_HF_SCRIPT"
SBATCH
)
id=${id%%;*}
echo "$id" > "$work/last-job"
echo "Submitted $id"
echo "tail -F $work/$id.log"
echo "Card: $work/README.md"
