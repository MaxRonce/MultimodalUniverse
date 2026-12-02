# Legacy Surveys DR11 North

Build `legacysurvey_dr11_north` from the official DR11 North sweeps and optical coadds. The preflight counts the actual extraction and measures the largest HEALPix pixel before HATS ingestion. The final step opens the catalog with LSDB and compares a stored cutout to the extraction Parquet. [Archive](https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr11/north/) · [DR11 data model](https://www.legacysurvey.org/dr11/files/)

## Selection and products

- The sweeps contain brick-primary sources. Keep DR11 North release `11011`, Tractor types `REX`, `EXP`, `DEV`, and `SER`, and the Galactic-extinction-corrected AB magnitude `z < 21`. Compute the cut as `FLUX_Z > MW_TRANSMISSION_Z × 10**0.6` with finite flux and positive finite transmission.
- Require `NOBS > 0` in each of `g`, `r` and `z`, and exclude catalog `MASKBITS` 0–7 and 11. These are the applicable optical cuts from [MMU Legacy South](https://github.com/MultimodalUniverse/MultimodalUniverse/blob/main/scripts/legacysurvey/build_parent_sample.py#L144-L168).
- Extract native `160 × 160` windows at `0.262` arcsec/pixel in the order `bass-g`, `bass-r`, `mzls-z`. The central pixel must be valid in all three bands. Per-band masks track finite science pixels with positive finite coadd IVAR and reject the corresponding saturation and `ALLMASK` bits as well as `BRIGHT` and `MEDIUM`. Uncovered or flagged pixels have zero flux and IVAR and `mask=False`. Catalog photometry retains its original units. Image flux is nJy/pixel, IVAR is its inverse square, and PSF FWHM is in arcseconds. The coadds have correlated pixel noise from their upstream resampling.
- `object_id` is `RELEASE:BRICKID:OBJID`. The catalog keeps the identifying columns, coordinates, optical photometry, PSF and morphology. The collection includes the primary HATS catalog and a 10 arcsec margin. See `north-build.json` in the output for exact counts, extraction bytes, and source inventory fingerprints.

## Run a pilot

Use Python 3.11 or 3.12. Run the commands from the repository root with the same environment on all nodes.

```bash
python -m pip install -r hats-requirements.txt astropy requests 'lsdb>=0.9,<0.10'

export NORTH_RAW=/shared/legacy-surveys/dr11/north
export NORTH_RUN=/shared/legacy-north/pilot
export NORTH_OUT=/shared/legacy-north/pilot-hats
north=(python -m scripts.legacy_north.build --raw "$NORTH_RAW" --run "$NORTH_RUN")

"${north[@]}" seed --sweep sweep-230p055-235p060.fits
"${north[@]}" sweeps --workers 2
"${north[@]}" plan --max-bricks 12
"${north[@]}" coadds --workers 8
"${north[@]}" extract --workers 4
"${north[@]}" ingest --output-root "$NORTH_OUT" --debug --workers 1
```

The pilot downloads one full sweep and seven checksum-verified FITS files per planned brick. Its raw cache can be shared with a production run. Give production its own `NORTH_RUN` and `NORTH_OUT` directories.

## Submit the full Slurm build

```bash
export NORTH_RAW=/shared/legacy-surveys/dr11/north
export NORTH_RUN=/shared/legacy-north/production
export NORTH_OUT=/shared/legacy-north/hats
export NORTH_HATS_TMP=/shared/legacy-north/ingestion
bash scripts/legacy_north/slurm.sh submit --account YOUR_ACCOUNT --partition YOUR_PARTITION
```

The wrapper submits `seed → sweeps → plan → coadds → extract → ingest` as Slurm dependencies. Pass site allocation options after `submit`. The last job starts a Dask scheduler and one worker launcher per allocated node, with one thread per worker process and node-local Dask spill. All stages must see the same repository, Python environment, and shared paths. The transfer nodes need HTTPS access to the archive. `NORTH_ARCHIVE_URL` can select an existing HTTPS mirror of the same North directory layout.

| Stage | Defaults | Controls |
| --- | --- | --- |
| Sweeps | 48 array tasks, 8 active, 4 workers per task | `NORTH_SWEEP_TASKS`, `NORTH_SWEEP_ACTIVE`, `NORTH_SWEEP_WORKERS` |
| Coadds | 32 array tasks, 8 active, 16 HTTP connections per task | `NORTH_TRANSFER_TASKS`, `NORTH_TRANSFER_ACTIVE`, `NORTH_TRANSFERS_PER_TASK` |
| Extraction | 96 array tasks, 24 active, 8 CPU processes per task | `NORTH_EXTRACT_TASKS`, `NORTH_EXTRACT_ACTIVE`, `NORTH_EXTRACT_CPUS`, `NORTH_EXTRACT_MEM` |
| HATS | 8 nodes, 12 processes per node, 128 GiB allocated per node | `NORTH_HATS_NODES`, `NORTH_HATS_PROCESSES`, `NORTH_HATS_CPUS`, `NORTH_HATS_MEM`, `NORTH_HATS_WORKER_MEM` |

The initial configuration allows 128 simultaneous optical transfers, 192 extraction CPU processes, and 96 Dask workers. Increase transfer concurrency only while it improves aggregate goodput and the upstream service and shared storage remain responsive. Extraction reads each FITS plane once per brick, with additional RAM needed for the uncompressed images. Leave CPU and RAM for the scheduler and client on their host. Set `NORTH_*_TIME` for the queue limits at your site.

Downloads use persistent HTTP connections, byte-range resume, streamed SHA256 verification and atomic promotion. The catalog scan emits scalar Parquet row groups by brick prefix, and the extraction processes spatial groups with bounded image row groups. The initial HATS layout uses orders 4–10, 1,024 rows per HEALPix partition, 16 rows per reader batch and ZSTD level 3. Set `NORTH_HIGHEST_ORDER`, `NORTH_PIXEL_THRESHOLD` and `NORTH_HATS_BATCH` based on the preflight and pilot memory use. Raising the highest order increases HATS' dense histogram memory by a factor of four per order.

## Retry and storage

Keep the raw cache, run and ingestion workspace on persistent storage. Failed sweeps, transfers and extraction tasks can be resubmitted with their original phase arguments. The wrapper prints IDs as it submits them. Re-running `submit` reuses verified data and completed extraction shards. To resume an HATS job that already created its managed workspace, resubmit with `NORTH_HATS_RESUME=1` and the same paths and layout. The shared writer keeps checkpoints through the LSDB verification. [HATS workspace and cleanup](../../docs/hats_integration.md)

The archive reports roughly 12 TB for all North coadds. This pipeline transfers the six optical science/IVAR files and one bitmask per selected brick. At full size, budget for the raw cache, extraction, ingestion workspace, primary catalog and margin simultaneously. Image flux and IVAR use 614,400 bytes per source before compression. Pilot output bytes and throughput give a better sizing estimate for an allocation than the uncompressed product size alone. [DR11 archive sizes](https://www.legacysurvey.org/dr11/description/)
