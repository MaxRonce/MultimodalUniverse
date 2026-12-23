#!/usr/bin/env bash
# Run from the checkout on the login node. Supply the shared data root as argument 1.
set -euo pipefail
root="${1:?Usage: bash scripts/roman/submit_showcase.sh DATA_ROOT [LIMIT]}"
limit="${2:-50}"
here="$(cd "$(dirname "$0")" && pwd)"
roman="${ROMAN_CATALOG_PATH:-$root/MultimodalUniverse_v1.6/MMU_Roman_WFI/roman_wfi}"
if [[ -z "${ROMAN_CATALOG_PATH:-}" && ! -d "$roman/dataset" ]]; then
    roman="$root/$USER/roman/quality/hats/roman_wfi/roman_wfi"
fi
if [[ ! -d "$roman/dataset" && -d "$roman/roman_wfi/dataset" ]]; then
    roman="$roman/roman_wfi"
fi
[[ -d "$roman/dataset" ]] || { echo "Missing Roman catalogue: $roman/dataset. Set ROMAN_CATALOG_PATH to the primary catalogue." >&2; exit 1; }
echo "Roman catalogue: $roman"
[[ -d "$root/MultimodalUniverse_v1.6" ]] || { echo "Missing MMU v1.6 under $root" >&2; exit 1; }
[[ "$limit" =~ ^[1-9][0-9]*$ ]] || exit 2
out="${SHOWCASE_OUT:-$PWD/showcase-runs}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
py="${ROMAN_PYTHON:-}"
if [[ -z "$py" ]]; then
    for marker in "$root/$USER/roman/inventory/"{python-path,hats-python-path}.txt; do
        [[ -s "$marker" ]] || continue
        candidate="$(cat "$marker")"
        [[ -x "$candidate" ]] || continue
        py="$candidate"
        if "$py" -c 'import numpy, scipy, matplotlib, pyarrow.parquet' 2>/dev/null; then break; fi
    done
fi
py="${py:-python3}"
if ! "$py" -c 'import numpy, scipy, matplotlib, pyarrow.parquet' 2>/dev/null; then
    venv="$out/.venv"
    if [[ ! -x "$venv/bin/python" ]]; then "$py" -m venv "$venv"; fi
    py="$venv/bin/python"
    "$py" -m pip install numpy scipy matplotlib pyarrow
fi
py="$("$py" -c 'import sys; import numpy, scipy, matplotlib, pyarrow.parquet; print(sys.executable)')"
export SHOWCASE_PY="$py" SHOWCASE_SCRIPT="$here/roman_showcase.py" SHOWCASE_ROOT="$root"
export SHOWCASE_ROMAN="$roman" SHOWCASE_LIMIT="$limit" SHOWCASE_DIR="$out"
export NATIVE_FROM="${NATIVE_FROM:-}"
if [[ -n "$NATIVE_FROM" ]]; then
    [[ "$NATIVE_FROM" =~ ^[0-9]+$ && -s "$out/$NATIVE_FROM/provenance.json" ]] || { echo "Missing prior job provenance"; exit 1; }
fi
job=$(sbatch --parsable --export=ALL --job-name=roman-showcase -p "${ROMAN_PARTITION:-gen}" \
    --cpus-per-task=4 --mem=32G --time=02:00:00 --output="$out/%j.log" <<'JOB'
#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
if [[ -n "$NATIVE_FROM" ]]; then
    exec "$SHOWCASE_PY" -u "$(dirname "$SHOWCASE_SCRIPT")/native_showcase.py" "$SHOWCASE_DIR/$NATIVE_FROM/provenance.json" "$SHOWCASE_DIR/$SLURM_JOB_ID"
fi
exec "$SHOWCASE_PY" -u "$SHOWCASE_SCRIPT" --root "$SHOWCASE_ROOT" --roman "$SHOWCASE_ROMAN" \
    --limit "$SHOWCASE_LIMIT" --out "$SHOWCASE_DIR/$SLURM_JOB_ID"
JOB
)
id="${job%%;*}"
echo "Job $id"
echo "tail -f $out/$id.log"
echo "Outputs: $out/$id/"
