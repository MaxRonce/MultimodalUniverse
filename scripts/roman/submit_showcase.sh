#!/usr/bin/env bash
# Run from the checkout on the login node. Supply the shared data root as argument 1.
set -euo pipefail
root="${1:?Usage: bash scripts/roman/submit_showcase.sh DATA_ROOT [LIMIT]}"
limit="${2:-50}"
here="$(cd "$(dirname "$0")" && pwd)"
roman="${ROMAN_CATALOG_PATH:-$root/$USER/roman/quality/hats/roman_wfi}"
[[ -d "$roman/dataset" ]] || { echo "Missing Roman catalogue: $roman" >&2; exit 1; }
[[ -d "$root/MultimodalUniverse_v1.6" ]] || { echo "Missing MMU v1.6 under $root" >&2; exit 1; }
[[ "$limit" =~ ^[1-9][0-9]*$ ]] || exit 2
out="${SHOWCASE_OUT:-$PWD/showcase-runs}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
py="${ROMAN_PYTHON:-python3}"
if ! "$py" -c 'import numpy, scipy, matplotlib, pyarrow.parquet' 2>/dev/null; then
    venv="$out/.venv"
    if [[ ! -x "$venv/bin/python" ]]; then "$py" -m venv "$venv"; fi
    py="$venv/bin/python"
    "$py" -m pip install numpy scipy matplotlib pyarrow
fi
py="$("$py" -c 'import sys; import numpy, scipy, matplotlib, pyarrow.parquet; print(sys.executable)')"
export SHOWCASE_PY="$py" SHOWCASE_SCRIPT="$here/roman_showcase.py" SHOWCASE_ROOT="$root"
export SHOWCASE_ROMAN="$roman" SHOWCASE_LIMIT="$limit" SHOWCASE_DIR="$out"
job=$(sbatch --parsable --export=ALL --job-name=roman-showcase -p "${ROMAN_PARTITION:-gen}" \
    --cpus-per-task=4 --mem=32G --time=02:00:00 --output="$out/%j.log" <<'JOB'
#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
exec "$SHOWCASE_PY" -u "$SHOWCASE_SCRIPT" --root "$SHOWCASE_ROOT" --roman "$SHOWCASE_ROMAN" \
    --limit "$SHOWCASE_LIMIT" --out "$SHOWCASE_DIR/$SLURM_JOB_ID"
JOB
)
id="${job%%;*}"
echo "Job $id"
echo "tail -f $out/$id.log"
echo "Outputs: $out/$id/"
