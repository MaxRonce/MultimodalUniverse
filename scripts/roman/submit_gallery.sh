#!/usr/bin/env bash
# Run from the repository root with bash scripts/roman/submit_gallery.sh.
set -euo pipefail
cd "$(dirname "$0")"
base=/mnt/ceph/users/polymathic/mronceray/roman
export ROMAN_QA="$base/quality/gallery_exports"
export ROMAN_PY="$(cat "$base/inventory/hats-python-path.txt")"
test -x "$ROMAN_PY"
mkdir -p "$ROMAN_QA"
job=$(sbatch --parsable --export=ALL --chdir="$PWD" --job-name=roman-gallery \
    --partition=gen --cpus-per-task=2 --mem=24G --time=06:00:00 \
    --output="$ROMAN_QA/%j.log" <<'JOB'
#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
exec "$ROMAN_PY" -u export_gallery.py "$ROMAN_QA/$SLURM_JOB_ID" --ref f158
JOB
)
id=$(echo "$job" | cut -d ';' -f 1)
echo "Submitted $id"
echo "tail -F $ROMAN_QA/$id.log"
echo "Gallery: $ROMAN_QA/$id/index.html"
echo "Download: $ROMAN_QA/$id/gallery.zip"
