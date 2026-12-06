"""Project DZA Gaia DR4 archives and build a spatially indexed XP catalog."""

import argparse
import hashlib
import json
import tarfile
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from filelock import FileLock

XP_ROWS = 1_824_229_813
PARTS = tuple(f"part{i:02d}" for i in range(1, 11))
XP_FILES = {
    **{part: f"XpContinuousMeanSpectrum-{part}.tar" for part in PARTS},
    "pilot": "XpContinuousMeanSpectrum-000.tar",
}
ASTROMETRY = "AllSourceAstrometry.tar"
ARCHIVE_SOURCE = "https://gaia.dzastro.de/"
BANDS = ("bp", "rp")
POSITION_COLUMNS = ["source_id", "ra", "dec"]
INDEX_ORDER = 4
INDEX_SHIFT = 59 - 2 * INDEX_ORDER
INDEX_PIXELS = 12 * 4**INDEX_ORDER
BATCH_ROWS = 131_072
INDEX_FIELD = pa.field("source_pixel", pa.int32(), nullable=False)
POSITION_SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.int64(), nullable=False),
        pa.field(
            "ra",
            pa.float64(),
            metadata={"unit": "deg", "frame": "ICRS", "epoch": "J2017.5"},
        ),
        pa.field(
            "dec",
            pa.float64(),
            metadata={"unit": "deg", "frame": "ICRS", "epoch": "J2017.5"},
        ),
    ]
)
XP_SCHEMA = pa.schema(
    [
        *POSITION_SCHEMA,
        *[
            field
            for band in BANDS
            for field in (
                pa.field(f"{band}_basis_function_id", pa.int32()),
                pa.field(
                    f"{band}_coefficients",
                    pa.list_(pa.field("element", pa.float64())),
                    metadata={
                        "description": "Native Gaia DR4 mean XP coefficients in basis order"
                    },
                ),
            )
        ],
    ]
)
XP_INPUT_COLUMNS = ["source_id", *XP_SCHEMA.names[3:]]
AION_SCALAR_SCHEMA = pa.schema(
    [
        pa.field("parallax", pa.float64(), metadata={"unit": "mas"}),
        *[
            pa.field(f"phot_{band}_mean_flux", pa.float64(), metadata={"unit": "electron/s"})
            for band in ("g", "bp", "rp")
        ],
    ]
)
AION_QUALITY_FIELDS = {
    "positions": [
        pa.field(name, pa.float64(), metadata={"unit": "mas/yr"})
        for name in ("pmra", "pmdec")
    ] + [
        pa.field(name, pa.float32(), metadata={"unit": unit})
        for name, unit in (
            ("ra_error", "mas"),
            ("dec_error", "mas"),
            ("parallax_error", "mas"),
            ("pmra_error", "mas/yr"),
            ("pmdec_error", "mas/yr"),
        )
    ] + [
        pa.field("astrometric_gof_al", pa.float32()),
        pa.field("quality_flag", pa.uint8(), metadata={"description": "Gaia DR4 astrometric quality bitmask"}),
    ],
    "photometry": [
        pa.field(f"phot_{band}_mean_flux_error", pa.float32(), metadata={"unit": "electron/s"})
        for band in ("g", "bp", "rp")
    ],
    "xp_summary": [
        pa.field(f"{band}_n_measurements", pa.int16()) for band in BANDS
    ] + [
        pa.field(f"{band}_standard_deviation", pa.float32(), metadata={"unit": "electron/(pix s)"})
        for band in BANDS
    ],
}
AION_QUALITY_COLUMNS = [field.name for fields in AION_QUALITY_FIELDS.values() for field in fields]


class ArchiveInfo(NamedTuple):
    path: Path
    identity: dict


def archive_info(root, name):
    path = root / "raw" / "dza" / name
    receipt = root / "manifests" / f"{name}.sha256"
    if not path.is_file() or not receipt.is_file():
        raise ValueError(f"Download and validate {name} with download_rusty.sh first")
    digest, filename = receipt.read_text(encoding="utf-8").split(maxsplit=1)
    if len(digest) != 64 or filename.strip() != f"raw/dza/{name}":
        raise ValueError(f"Unexpected checksum receipt: {receipt}")
    size = path.stat()
    return ArchiveInfo(
        path,
        {
            "name": name,
            "sha256": digest,
            "bytes": size.st_size,
            "mtime_ns": size.st_mtime_ns,
        },
    )


def archive_batches(path, columns):
    # DZA ships individually readable, uncompressed TARs. PyArrow seeks within
    # each member and reads only the selected Parquet columns.
    with tarfile.open(path, mode="r:") as archive:
        for member in archive:
            if member.isfile() and member.name.endswith(".parquet"):
                with archive.extractfile(member) as parquet:
                    yield from pq.ParquetFile(parquet).iter_batches(
                        columns=columns, batch_size=BATCH_ROWS, use_threads=False
                    )


def source_pixels(ids):
    if ids.null_count:
        raise ValueError("Null Gaia source_id")
    values = ids.to_numpy(zero_copy_only=False)
    pixels = values >> INDEX_SHIFT
    if np.any((pixels < 0) | (pixels >= INDEX_PIXELS)):
        raise ValueError("Gaia source_id contains an invalid nested HEALPix index")
    return pixels


def indexed(batch, schema):
    arrays = [pc.cast(batch[field.name], field.type, safe=True) for field in schema]
    return pa.RecordBatch.from_arrays(
        [*arrays, pa.array(source_pixels(arrays[0]), type=pa.int32())],
        schema=schema.append(INDEX_FIELD),
    )


def write_shards(batches, directory, schema):
    options = ds.ParquetFileFormat().make_write_options(
        compression="zstd", compression_level=3
    )
    reader = pa.RecordBatchReader.from_batches(schema.append(INDEX_FIELD), batches)
    ds.write_dataset(
        reader,
        directory,
        format="parquet",
        file_options=options,
        partitioning=[INDEX_FIELD.name],
        max_partitions=INDEX_PIXELS,
        max_open_files=32,
        max_rows_per_file=1_048_576,
        min_rows_per_group=32_768,
        max_rows_per_group=BATCH_ROWS,
        use_threads=False,
    )


def atomic_json(path, payload):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf-8"
    ) as file:
        json.dump(payload, file, indent=2, sort_keys=True)
        file.write("\n")
    Path(file.name).replace(path)


def read_report(directory):
    return json.loads((directory / "provenance.json").read_text(encoding="utf-8"))


def esa_region_input(plan, region):
    identity = {"region": region, "manifests": plan["manifests"], "max_rows": plan["max_rows"]}
    for key in ("xp_plan_sha256", "aion_plan_sha256"):
        if key in plan:
            identity[key] = plan[key]
    return identity


def publish_shards(target, identity, build):
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.parent.parent / "_gaia_prepare_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    with FileLock(scratch / f"{target.name}.lock", timeout=0):
        if target.exists():
            report = read_report(target)
            if report["input"] != identity:
                raise ValueError(f"Completed output has different inputs: {target}")
            print(f"Reusing completed output {target}", flush=True)
            return report
        stage = Path(tempfile.mkdtemp(prefix=f"{target.name}-", dir=scratch))
        print(f"Preparing {target.name} in {stage}", flush=True)
        report = {"input": identity, **build(stage)}
        atomic_json(stage / "provenance.json", report)
        stage.rename(target)
        return report


def coordinates(root):
    archive = archive_info(root, ASTROMETRY)

    def build(stage):
        rows = 0

        def batches():
            nonlocal rows
            for batch in archive_batches(archive.path, POSITION_COLUMNS):
                rows += batch.num_rows
                yield indexed(batch, POSITION_SCHEMA)

        write_shards(batches(), stage / "data", POSITION_SCHEMA)
        if not rows:
            raise ValueError("No Gaia DR4 astrometric positions read")
        return {"position_rows": rows, "source_id_index_order": INDEX_ORDER}

    return publish_shards(root / "index" / "positions", archive.identity, build)


def load_pixel(path, pixel):
    files = sorted((path / "data" / str(pixel)).glob("*.parquet"))
    if not files:
        empty_ids = np.empty(0, dtype=np.int64)
        empty_coords = np.empty(0, dtype=np.float64)
        return empty_ids, empty_coords, empty_coords
    table = ds.dataset(files, format="parquet").to_table(columns=POSITION_COLUMNS)
    ids, ra, dec = [table[column].to_numpy() for column in POSITION_COLUMNS]
    order = np.argsort(ids)
    ids = ids[order]
    if np.any(ids[1:] == ids[:-1]):
        raise ValueError(f"Duplicate astrometric source_id in pixel {pixel}")
    return ids, ra[order], dec[order]


def positions_for(ids, lookup):
    pixels = np.asarray(source_pixels(ids))
    values = ids.to_numpy(zero_copy_only=False)
    ra = np.full(len(values), np.nan)
    dec = np.full(len(values), np.nan)
    order = np.argsort(pixels, kind="stable")
    sorted_pixels = pixels[order]
    cuts = np.flatnonzero(sorted_pixels[1:] != sorted_pixels[:-1]) + 1
    for group in np.split(order, cuts):
        if not len(group):
            continue
        position_ids, source_ra, source_dec = lookup(int(pixels[group[0]]))
        if not len(position_ids):
            continue
        found = np.searchsorted(position_ids, values[group])
        within = found < len(position_ids)
        group, found = group[within], found[within]
        same = position_ids[found] == values[group]
        ra[group[same]], dec[group[same]] = (
            source_ra[found[same]],
            source_dec[found[same]],
        )
    valid = (
        np.isfinite(ra) & np.isfinite(dec) & (ra >= 0) & (ra < 360) & (abs(dec) <= 90)
    )
    return ra, dec, valid


def prepare(root, run, part, max_rows):
    archive = archive_info(root, XP_FILES[part])
    position_path = root / "index" / "positions"
    position_report = read_report(position_path)
    if position_report["input"] != archive_info(root, ASTROMETRY).identity:
        raise ValueError(
            "The position index belongs to a different astrometry download"
        )
    identity = {
        "xp": archive.identity,
        "positions": position_report,
        "max_rows": max_rows,
    }

    @lru_cache(maxsize=2)
    def lookup(pixel):
        return load_pixel(position_path, pixel)

    def build(stage):
        batches = archive_batches(archive.path, XP_INPUT_COLUMNS)
        return prepare_xp_batches(stage, batches, lookup, max_rows)

    return publish_shards(run / "prepared" / part, identity, build)


def prepare_xp_batches(stage, input_batches, lookup, max_rows):
    seen = kept = 0
    lengths = {band: Counter() for band in BANDS}

    def batches(missing):
        nonlocal seen, kept
        for batch in input_batches:
            if max_rows is not None:
                batch = batch.slice(0, max_rows - seen)
            ids = batch["source_id"]
            ra, dec, valid = positions_for(ids, lookup)
            mask = pa.array(valid)
            if not valid.all():
                np.savetxt(missing, ids.to_numpy()[~valid], fmt="%d")
            seen += batch.num_rows
            kept += int(valid.sum())
            arrays = [ids, pa.array(ra), pa.array(dec)]
            for band in BANDS:
                coefficients = batch[f"{band}_coefficients"]
                reported = pc.value_counts(pc.list_value_length(coefficients.filter(mask)))
                for entry in reported.to_pylist():
                    length = entry["values"]
                    lengths[band]["null" if length is None else str(length)] += entry["counts"]
                arrays.extend([batch[f"{band}_basis_function_id"], coefficients])
            native = pa.RecordBatch.from_arrays(arrays, names=XP_SCHEMA.names)
            if valid.any():
                yield indexed(native.filter(mask), XP_SCHEMA)
            if max_rows is not None and seen >= max_rows:
                break

    with (stage / "missing_positions.txt").open("w", encoding="utf-8") as missing:
        write_shards(batches(missing), stage / "data", XP_SCHEMA)
    if not seen:
        raise ValueError(f"No XP rows found for {stage.name}")
    return {
        "xp_rows": seen,
        "rows": kept,
        "missing_positions": seen - kept,
        "lengths": lengths,
    }


def audit(run, mode, allow_missing, expected_rows, highest_order, pixel_threshold):
    from hats.pixel_math import healpix_shim as hp

    source = run / "prepared"
    plan_path = run / "esa-plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else None
    if plan is not None and plan["mode"] != mode:
        raise ValueError(f"ESA preparation mode differs from the requested build: {plan_path}")
    if plan is not None:
        parts = tuple(plan["regions"])
    else:
        parts = ("pilot",) if mode == "pilot" else PARTS
    present = {path.name for path in source.iterdir()} if source.is_dir() else set()
    if present != set(parts):
        raise ValueError(
            f"Expected {len(parts):,} completed parts in {source}. "
            f"Missing: {sorted(set(parts) - present)[:10]}. "
            f"Unexpected: {sorted(present - set(parts))[:10]}."
        )
    reports = {part: read_report(source / part) for part in parts}
    if plan is not None:
        for part, report in reports.items():
            if report["input"] != esa_region_input(plan, part):
                raise ValueError(f"Prepared ESA region has different inputs: {part}")
    else:
        if any(
            report["input"]["positions"] != reports[parts[0]]["input"]["positions"]
            for report in reports.values()
        ):
            raise ValueError("Prepared parts use different position indexes")
    if mode == "full" and any(
        report["input"]["max_rows"] is not None for report in reports.values()
    ):
        raise ValueError("A full build requires uncapped preparation for every archive")
    rows = sum(report["rows"] for report in reports.values())
    xp_rows = sum(report["xp_rows"] for report in reports.values())
    if expected_rows is not None and xp_rows != expected_rows:
        raise ValueError(f"Expected {expected_rows:,} XP rows, read {xp_rows:,}")
    if xp_rows != rows and not allow_missing:
        raise ValueError(
            f"{xp_rows - rows:,} XP sources lack a usable position. Inspect each "
            "missing_positions.txt before allowing the exclusions."
        )
    groups = defaultdict(list)
    for shard in sorted(source.rglob("*.parquet")):
        groups[int(shard.parent.name)].append(shard)
    spatial = np.zeros(12 * 4**highest_order, dtype=np.int64)
    audited = 0
    for pixel, shards in groups.items():
        ids = []
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(
                columns=POSITION_COLUMNS, batch_size=BATCH_ROWS
            ):
                identifiers = batch["source_id"]
                if np.any(source_pixels(identifiers) != pixel):
                    raise ValueError(f"Incorrect source_id partition: {shard}")
                ids.append(identifiers.to_numpy(zero_copy_only=False))
                indexes, counts = np.unique(
                    hp.radec2pix(
                        highest_order, batch["ra"].to_numpy(), batch["dec"].to_numpy()
                    ),
                    return_counts=True,
                )
                spatial[indexes] += counts
                audited += batch.num_rows
        ordered_ids = np.concatenate(ids)
        ordered_ids.sort()
        if np.any(ordered_ids[1:] == ordered_ids[:-1]):
            raise ValueError(f"Duplicate XP source_id in prepared pixel {pixel}")
    if not rows or rows != audited:
        raise ValueError(f"Prepared shards contain {audited:,} rows, expected {rows:,}")
    max_pixel_rows = int(spatial.max())
    if max_pixel_rows > pixel_threshold:
        raise ValueError(
            f"At order {highest_order}, the largest pixel has {max_pixel_rows:,} rows. "
            "Raise --pixel-threshold or --highest-order before ingesting."
        )
    lengths = {band: Counter() for band in BANDS}
    for report in reports.values():
        for band in BANDS:
            lengths[band].update(report["lengths"][band])
    result = {
        "rows": rows,
        "xp_rows": xp_rows,
        "missing_positions": xp_rows - rows,
        "max_pixel_rows": max_pixel_rows,
        "lengths": lengths,
        "parts": reports,
    }
    if plan is not None:
        result.update(
            esa_plan=plan, http_bytes=sum(report["http_bytes"] for report in reports.values())
        )
        if "aion_scalar_columns" in plan:
            result["aion_scalar_columns"] = plan["aion_scalar_columns"]
            for key in ("scalar_nulls", "scalar_unmatched_ids"):
                counts = Counter()
                for report in reports.values():
                    counts.update(report[key])
                result[key] = dict(counts)
    return result


def verify_sample(collection, source, expected_rows, columns):
    import hats
    import lsdb
    import pandas as pd

    primary = collection / collection.name
    if hats.read_hats(primary).catalog_info.total_rows != expected_rows:
        raise ValueError("HATS catalog row count differs from the prepared data")
    parts = sorted(source.iterdir())
    if len(parts) > 10:
        parts = [parts[i] for i in np.linspace(0, len(parts) - 1, num=10, dtype=int)]
    for part in parts:
        shard = next(iter(sorted(part.rglob("*.parquet"))), None)
        if shard is None:
            continue
        original = next(pq.ParquetFile(shard).iter_batches(batch_size=1)).to_pylist()[0]
        result = lsdb.open_catalog(
            collection,
            columns=columns,
            search_filter=lsdb.ConeSearch(
                ra=original["ra"], dec=original["dec"], radius_arcsec=1
            ),
        ).compute()
        matched = result[result["source_id"] == original["source_id"]]
        if len(matched) != 1:
            raise ValueError(
                f"LSDB could not retrieve {original['source_id']} exactly once"
            )
        output = matched.iloc[0]
        for key in columns:
            measured, expected = output[key], original[key]
            if expected is None:
                unchanged = pd.api.types.is_scalar(measured) and pd.isna(measured)
            elif key.endswith("_coefficients"):
                unchanged = np.array_equal(
                    np.asarray(measured, dtype=np.float64), expected, equal_nan=True
                )
            elif isinstance(expected, float) and np.isnan(expected):
                unchanged = pd.isna(measured)
            else:
                unchanged = measured is not pd.NA and measured == expected
            if not unchanged:
                raise ValueError(
                    f"LSDB read a different {key} for source {original['source_id']}"
                )


def verify_scalar_nulls(collection, expected):
    meta = pq.read_metadata(collection / collection.name / "dataset" / "_metadata")
    indices = {meta.schema.column(i).path: i for i in range(meta.num_columns)}
    counts = dict.fromkeys(expected, 0)
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        for name in counts:
            stats = group.column(indices[name]).statistics
            if stats is None or not stats.has_null_count:
                raise ValueError(f"Missing HATS null count for {name} in row group {i}")
            counts[name] += stats.null_count
    if counts != expected:
        raise ValueError(f"Published scalar null counts differ from the join reports: {counts}")


def publish_quality(root, mmu_root, *, check_only=False, expected_rows=XP_ROWS):
    name = "Gaia_dr4_aion"
    final = mmu_root / name
    backup = root / "mmu-backups" / name
    staged = root / "mmu-hats-aion-quality" / name
    parent_data = (root / "work/esa/full-aion/esa-plan.json").read_bytes()
    parent_plan = json.loads(parent_data)
    parent_digest = hashlib.sha256(parent_data).hexdigest()
    quality_columns = [*AION_SCALAR_SCHEMA.names, *AION_QUALITY_COLUMNS]

    def report_at(path):
        if path.is_symlink():
            raise ValueError(f"Expected a regular collection directory: {path}")
        report = json.loads((path / "gaia-dr4-xp-build.json").read_text(encoding="utf-8"))
        if report["rows"] != expected_rows or report["missing_positions"] != 0:
            raise ValueError(f"Unexpected source count or exclusions: {path}")
        return report

    with FileLock(mmu_root / f".{name}.publish.lock", timeout=60):
        if root.stat().st_dev != mmu_root.stat().st_dev:
            raise ValueError("The Gaia run and MMU publication must be on the same filesystem")
        active = final if final.exists() or final.is_symlink() else backup
        previous = report_at(active)
        upstream = previous["esa_plan"]
        if active == final and upstream.get("aion_plan_sha256") == parent_digest:
            if previous["aion_scalar_columns"] != quality_columns:
                raise ValueError(f"Existing quality catalog has different columns: {final}")
            return "published"
        if upstream != parent_plan or previous.get("aion_scalar_columns") != AION_SCALAR_SCHEMA.names:
            raise ValueError(f"Expected the original AION catalog from this run: {active}")
        if active == final and (backup.exists() or backup.is_symlink()):
            raise FileExistsError(f"Backup location is already occupied: {backup}")
        if check_only:
            return "pending"

        candidate = report_at(staged)
        if (candidate["esa_plan"].get("aion_plan_sha256") != parent_digest
                or candidate.get("aion_scalar_columns") != quality_columns):
            raise ValueError(f"Expected a validated quality build from this run: {staged}")
        for column in AION_SCALAR_SCHEMA.names:
            if candidate["scalar_nulls"][column] != previous["scalar_nulls"][column]:
                raise ValueError(f"The original null count changed for {column}")
        backup.parent.mkdir(parents=True, exist_ok=True)
        if len({path.stat().st_dev for path in (staged.parent, final.parent, backup.parent)}) != 1:
            raise ValueError("Staging, publication and backup must be on the same filesystem")
        if active == final:
            final.rename(backup)
        try:
            staged.rename(final)
        except BaseException:
            if not final.exists() and not final.is_symlink():
                backup.rename(final)
            raise
        return "published"


def ingest(args):
    from mmu.hats_import import (
        cleanup_hats_ingest_workspace,
        write_hats_from_parquet_dir,
    )

    row_count = args.expected_rows
    if row_count is None and args.mode == "full":
        row_count = XP_ROWS
    report = audit(
        args.run,
        args.mode,
        args.allow_missing_positions,
        row_count,
        args.highest_order,
        args.pixel_threshold,
    )
    default_name = "gaia_dr4_xp" if args.mode == "full" else "gaia_dr4_xp_pilot"
    name = args.catalog_name or default_name
    source = args.run / "prepared"
    collection = args.output / name
    options = {
        "output_path": args.output,
        "catalog_name": name,
        "n_workers": args.workers,
        "debug": args.debug,
        "pixel_threshold": args.pixel_threshold,
        "highest_healpix_order": args.highest_order,
        "chunksize": 65_536,
        "compression_level": 3,
        "sparse_mapping": True,
        "resume": args.resume,
        "retain_checkpoints": True,
    }
    if args.scheduler_file:
        from dask.distributed import Client

        with Client(scheduler_file=str(args.scheduler_file)) as client:
            client.wait_for_workers(args.workers, timeout="20m")
            write_hats_from_parquet_dir(source, client=client, **options)
    else:
        write_hats_from_parquet_dir(source, **options)
    verify_sample(
        collection, source, report["rows"], [*XP_SCHEMA.names, *report.get("aion_scalar_columns", [])]
    )
    if "scalar_nulls" in report:
        verify_scalar_nulls(collection, report["scalar_nulls"])
    atomic_json(
        collection / "gaia-dr4-xp-build.json",
        {
            **report,
            "archive_source": report.get("esa_plan", {}).get("source", ARCHIVE_SOURCE),
            "release": "Gaia DR4",
            "mode": args.mode,
            "xp_product": "XpContinuousMeanSpectrum",
            "positions_product": ASTROMETRY.removesuffix(".tar"),
            "highest_healpix_order": args.highest_order,
            "pixel_threshold": args.pixel_threshold,
            "code_revision": args.code_revision,
            "reference_epoch": "J2017.5",
        },
    )
    cleanup_hats_ingest_workspace(args.output, name)
    print(
        f"Validated {report['rows']:,} Gaia DR4 XP sources in {collection}", flush=True
    )


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("coordinates", help="Index projected astrometry by source_id")
    prep = stages.add_parser(
        "prepare", help="Prepare a single XP archive as Parquet shards"
    )
    prep.add_argument("--run", required=True, type=Path)
    prep.add_argument("--part", required=True, choices=XP_FILES)
    prep.add_argument(
        "--max-rows", type=positive, help="Limit the number of input rows in a pilot"
    )
    build = stages.add_parser(
        "build", help="Audit prepared data, ingest and verify the HATS collection"
    )
    build.add_argument("--run", required=True, type=Path)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--catalog-name", help="Directory and collection name below --output")
    build.add_argument("--mode", required=True, choices=("pilot", "full"))
    build.add_argument("--allow-missing-positions", action="store_true")
    build.add_argument("--expected-rows", type=positive)
    build.add_argument("--workers", type=positive, default=4)
    build.add_argument("--highest-order", type=int, choices=range(4, 12), default=9)
    build.add_argument("--pixel-threshold", type=positive, default=100_000)
    build.add_argument("--scheduler-file", type=Path)
    build.add_argument("--debug", action="store_true")
    build.add_argument("--resume", action="store_true")
    build.add_argument(
        "--code-revision", help="Git commit recorded in the catalog provenance"
    )
    publish = stages.add_parser("publish-quality", help="Activate the validated AION quality catalog")
    publish.add_argument("--mmu-root", required=True, type=Path)
    publish.add_argument("--check", action="store_true", help="Validate the current publication state")
    args = parser.parse_args(argv)
    if args.stage == "coordinates":
        print(json.dumps(coordinates(args.root), sort_keys=True), flush=True)
    elif args.stage == "prepare":
        if args.max_rows is not None and args.part != "pilot":
            parser.error("--max-rows is only available for the pilot")
        print(
            json.dumps(
                prepare(args.root, args.run, args.part, args.max_rows), sort_keys=True
            ),
            flush=True,
        )
    elif args.stage == "publish-quality":
        print(publish_quality(args.root, args.mmu_root, check_only=args.check), flush=True)
    else:
        if args.debug and args.scheduler_file:
            parser.error("--debug and --scheduler-file cannot be combined")
        ingest(args)


if __name__ == "__main__":
    main()
