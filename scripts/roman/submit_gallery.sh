#!/usr/bin/env bash
# No args: render and upload. --upload JOBID: reuse an existing gallery.
set -euo pipefail
cd "$(dirname "$0")"
base=/mnt/ceph/users/polymathic/mronceray/roman
export ROMAN_QA="$base/quality/gallery_exports"
export ROMAN_WANDB_PY="$(cat "$base/inventory/python-path.txt")"
test -x "$ROMAN_WANDB_PY"
export WANDB_PROJECT=MMU-Roman
export WANDB_ENTITY="${WANDB_ENTITY:-maxronce-universit-de-tours}"
unset WANDB_RUN_ID WANDB_RESUME WANDB_NAME
export WANDB_MODE=online
export ROMAN_GALLERY_SOURCE=""
dep=()
if [[ $# == 2 && $1 == --upload && $2 =~ ^[0-9]+$ ]]; then
    export ROMAN_GALLERY_SOURCE="$2"
    active=$(squeue --me -h -n roman-gallery -o '%i')
    if grep -Fxq "$2" <<< "$active"; then
        dep=(--dependency="afterok:$2" --kill-on-invalid-dep=yes)
    elif [[ ! -s "$ROMAN_QA/$2/gallery.zip" ]]; then
        echo "Gallery $2 is incomplete and not queued. Check $ROMAN_QA/$2.log" >&2
        exit 1
    fi
elif [[ $# == 0 ]]; then
    export ROMAN_PY="$(cat "$base/inventory/hats-python-path.txt")"
    test -x "$ROMAN_PY"
else
    echo "Usage: bash submit_gallery.sh [--upload JOBID]" >&2
    exit 2
fi
mkdir -p "$ROMAN_QA"
job=$(sbatch --parsable --export=ALL --chdir="$PWD" --job-name=roman-gallery \
    "${dep[@]}" \
    --partition=gen --cpus-per-task=2 --mem=24G --time=06:00:00 \
    --output="$ROMAN_QA/%j.log" <<'JOB'
#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
folder="$ROMAN_QA/${ROMAN_GALLERY_SOURCE:-$SLURM_JOB_ID}"
if [[ -z "$ROMAN_GALLERY_SOURCE" ]]; then
    "$ROMAN_PY" -u export_gallery.py "$folder" --ref f158
fi
exec "$ROMAN_WANDB_PY" -u upload_gallery.py "$folder"
JOB
)
id=$(echo "$job" | cut -d ';' -f 1)
echo "Submitted $id"
echo "tail -F $ROMAN_QA/$id.log"
echo "W&B: cat $ROMAN_QA/${ROMAN_GALLERY_SOURCE:-$id}/wandb-url.txt"
