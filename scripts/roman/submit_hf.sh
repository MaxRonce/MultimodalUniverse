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
      if [[ -f "$work/status.json" ]] && grep -Fq "\"job\": \"$id\"" "$work/status.json"; then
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
    export ROMAN_HF_KEY
    ROMAN_HF_KEY=$(mktemp "$work/.hf-job-XXXXXXXX")
    chmod 600 "$ROMAN_HF_KEY"
    trap 'rm -f -- "$ROMAN_HF_KEY"' EXIT
    "$py" - <<'PY'
import inspect, os
from huggingface_hub import HfApi, get_token
token = get_token()
if not token:
    raise SystemExit("No Hugging Face token available on login node")
api = HfApi(endpoint="https://huggingface.co", token=token)
print("HF user", api.whoami()["name"])
kw = {"write": True} if "write" in inspect.signature(api.auth_check).parameters else {}
api.auth_check(repo_id="MaxRonce/MMU_Roman_WFI", repo_type="dataset", **kw)
with open(os.environ["ROMAN_HF_KEY"], "w") as out:
    out.write(token)
PY
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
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
if [[ "$ROMAN_HF_PREVIEW" == 1 ]]; then
    exec flock -n upload.lock ./venv/bin/python -u "$ROMAN_HF_SCRIPT"
fi
# Consume the one-time credential before starting the inventory. No secret in sbatch.
exec ./venv/bin/python -u - <<'PY'
import fcntl, inspect, os, runpy, stat
from pathlib import Path
key = Path(os.environ.pop("ROMAN_HF_KEY"))
with key.open() as stream:
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise SystemExit("Unsafe HF credential permissions")
    key.unlink()
    token = stream.read().strip()
if not token:
    raise SystemExit("Empty job credential")
lock = open("upload.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
os.environ["HF_TOKEN"] = token
os.environ["HF_ENDPOINT"] = "https://huggingface.co"
from huggingface_hub import HfApi, get_token
if get_token() != token:
    raise SystemExit("Unexpected HF credential on compute node")
api = HfApi(token=token)
kw = {"write": True} if "write" in inspect.signature(api.auth_check).parameters else {}
api.auth_check(repo_id="MaxRonce/MMU_Roman_WFI", repo_type="dataset", **kw)
print("Compute node authenticated as", api.whoami()["name"], flush=True)
runpy.run_path(os.environ["ROMAN_HF_SCRIPT"], run_name="__main__")
PY
SBATCH
)
trap - EXIT
id=${id%%;*}
echo "$id" > "$work/last-job"
echo "Submitted $id"
echo "tail -F $work/$id.log"
echo "Card: $work/README.md"
