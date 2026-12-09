# Roman WFI imaging for the Multimodal Universe

## Automatic galaxy dataset on Rusty

Run on the login node with Python 3.12, Slurm and a shared writable data volume:

```bash
git clone --branch feat/roman-wfi-cutouts --single-branch https://github.com/MaxRonce/MultimodalUniverse.git mmu-roman
cd mmu-roman
export ROMAN_ROOT="/mnt/ceph/users/$USER/roman-mmu-v1"
bash scripts/roman/submit_auto.sh
```

Set ROMAN_ROOT to your allocated shared volume if this example does not exist on your account. The launcher creates an environment there (or uses ROMAN_PYTHON), runs synthetic calibration/export tests, prints the total archive download size, then submits work, index, coadd and report with Slurm dependencies. The login node needs PyPI, RDox and MAST access. Workers need HTTPS access to MAST and NOIRLab TAP. Pass site-specific sbatch options after the script name. To resume, run the same command with the same root. Completed detector files and output chunks are reused. Use a fresh root after a code or selection change.

The default is all curated imaging, all eight eligible filters, no source or exposure cap, and up to eight concurrent array tasks (ROMAN_JOBS). ROMAN_PRESET=cosmos ROMAN_PILOT=8 on a separate root runs a small test. Actual sky coverage depends on the selected detector files.

For each detector the pipeline queries extended Legacy Surveys sources (DR10 Tractor REX, EXP, DEV, SER) in a cone enclosing the footprint, paginates by stable ls_id, and performs forced extraction at the catalogue coordinates. Fields outside Legacy Surveys contribute zero objects. Faint or compact Roman galaxies omitted by this optical morphological selection are missing. All exposures of a galaxy share a north-up east-left TAN grid, 160 by 160 pixels at 0.11 arcsec/pixel, with FITS CRPIX=(80.5,80.5) and CRVAL=(ra,dec). The flux conversion uses the exposure-specific L2 DN/s to MJy/sr factor and the output pixel solid angle. Bilinear interpolation propagates variance with squared coefficients. Any nonzero contribution from an invalid native pixel invalidates the sample. Inverse-variance coaddition assumes independent exposures. The exported ivar is diagonal; neighboring resampled pixels are correlated. Sky backgrounds remain in the flux. Commissioning PSFs can vary across exposures.

Shards follow the MMU HDF5 imaging convention under `$ROMAN_ROOT/mmu/healpix=*/` (nested nside=16). A row identifies one LS galaxy. `image_band`, `image_array`, `image_ivar`, `image_mask`, `image_scale` and `image_zeropoint` share a fixed eight-band axis. Flux is nJy/pixel, the AB zeropoint is 31.4 for a summed, sky-subtracted flux in nJy, and a true mask denotes an invalid pixel. Missing bands have zero weight, zero flux and a fully set mask. At least one of the central four pixels must be valid in at least one band. `center_covered` identifies such bands; `band_present` and `n_filters` count any valid footprint pixels. `n_exposures` counts contributing detector files per band. The index.sqlite appearance table links LS IDs to zero-based manifest.json file indices and projected rows.

Use `squeue -u "$USER"` to monitor jobs. The index job logs the unique count and uncompressed output estimate: eight planes each of float32 flux, float32 ivar and boolean mask take 1.8432 MB per galaxy. The run also keeps raw ASDF files and projected intermediates. After all jobs succeed, `summary.json` reports the number of unique galaxies, per-filter counts, histogram of filter coverage, input bytes and actual HDF5 bytes.

[Legacy Surveys Data Lab catalogue](https://datalab.noirlab.edu/data/legacy-surveys)

## Exposure-level workflow with an optional user catalogue

Build native 160 × 160 exposure-level stamps from public Roman commissioning observations. Input is the union of direct imaging visits in the selected RDox datasets. All eight WFI imaging filters are eligible. A source with a single available filter is retained. Grism and prism products require a separate extraction.

## Plan on Rusty

Run from scripts/roman with Python 3.12 on shared storage. The program reads the current STScI visit CSVs and queries MAST before downloading pixels.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v test_roman
export ROMAN_ROOT="$PWD/runs/galaxy-fields"
.venv/bin/python roman.py plan "$ROMAN_ROOT" --preset galaxy-fields
```

The planner reports bytes, detector file counts by band and missing visits. Presets:

| Preset | Input scope |
| --- | --- |
| galaxy-fields (default) | A, D, F (Abell 3128 and Fornax A), G, H, I and O: deep fields, tiling and galaxy pointings. Includes pre-final-focus visits. |
| all-curated | All official A–R imaging visit lists, including stellar and Galactic regions with potential background galaxies. |
| cosmos | G only, F062 and F158. |

The full manifest has no sampling cap. For a small pilot use a fresh root and ROMAN_PILOT=8; the planner samples across represented filters first. Observed filters depend on pointing. Review the commissioning conditions before pooling epochs.

## Extract and count galaxies

For the largest catalog-based sample, provide a **union galaxy catalog across your desired sky regions**, with one unique ID per astrophysical galaxy (including objects found in only one reference survey). CSV fields are object_id (string), ra, dec (ICRS degrees). Objects may be faint or undetected in a given Roman exposure. Each catalog object whose center is on the detector receives a stamp. Partial stamps are zero-weight padded. Supplying only a COSMOS catalog restricts the number of galaxies elsewhere regardless of the chosen preset.

```bash
export ROMAN_CATALOG=/shared/path/to/galaxies.csv
export ROMAN_PRESET=galaxy-fields
bash submit.sh
# after Slurm finishes
.venv/bin/python roman.py coverage "$ROMAN_ROOT"
.venv/bin/python roman.py estimate "$ROMAN_ROOT" --stamps 100000
```

For widest available area set ROMAN_PRESET=all-curated and a new ROMAN_ROOT before submission. Each array task processes a disjoint stride of detector files; ROMAN_JOBS controls concurrency. Pass local account/partition options to submit.sh. The optional fetch command can populate the raw cache on a transfer node if compute nodes lack outbound HTTPS. Reuse the same manifest, code and catalog when resuming; shards are locked and published atomically.

Without ROMAN_CATALOG, SEP finds sources per exposure at 5 sigma with at least five pixels. That mode includes stars/artifacts and does not identify unique galaxies. In catalog mode galaxy_coverage.csv gives one row per distinct ID with usable central pixels, eight band flags, n_filters and n_appearances. A partial result is explicitly named if any shard is pending. The files are native, unregistered single-band stamps: the coverage table describes availability rather than a resampled eight-channel cube. Use the saved WCS to align bands if necessary.

## Units and storage

Each shards/<parent>/ contains little-endian flux.npy (float32, nJy/pixel), ivar.npy (float32, nJy^-2) and dq.npy (uint32). One row is one appearance on one detector. All three arrays have shape (N,160,160). Each appearance uses 307200 bytes plus metadata. Raw ASDF inputs are retained. 100000 appearances therefore need 30.72 GB of pixel arrays, in addition to the L2 files.

Flux conversion uses the detector-specific photometric conversion times 1e15 times the local GWCS pixel area in steradians. This accounts for distortion through pixel-corner geometry. The native ERR receives the same factor before inversion. Invalid flux, nonpositive or nonfinite errors, and DO_NOT_USE or SATURATED pixels have ivar zero. The original in-detector DQ is kept. Padding has DO_NOT_USE. No sky subtraction or calibration-systematic uncertainty is included.

The output AB zeropoint is 31.4 for summed background-subtracted nJy. index.csv includes subpixel center, parent offsets, two local pixel scales, solid angle and native DN/s AB zeropoint at the pixel nearest the source, valid fraction and center_valid. metadata.json records input URI, band, detector, timing and calibration. parent_wcs.asdf stores the full WCS for the shard: evaluate at (x+x0,y+y0) for local pixel (x,y).

[RDox visit lists and caveats](https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets) · [WFI data products](https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products)
