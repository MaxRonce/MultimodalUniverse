"""Prepare a local IRSA ZTF DR24 mirror and build an MMU HATS collection."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from filelock import FileLock


SOURCE = "s3://ipac-irsa-ztf/ztf/enhanced/dr24/lc/hats/"
CATALOG = "MMU_ZTF_DR24_LightCurves"
BUILD_REPORT = "ztf-dr24-build.json"
PLAN_VERSION = 1
INPUT_COLUMNS = ["objectid", "filterid", "fieldid", "rcid", "objra", "objdec", "nepochs", "lightcurve"]
EPOCH_FIELDS = (
    ("hmjd", pa.float64(), {"unit": "d", "description": "Heliocentric Julian Date minus 2400000.5"}),
    ("mag", pa.float32(), {"unit": "mag", "description": "Calibrated ZTF AB magnitude"}),
    ("magerr", pa.float32(), {"unit": "mag", "description": "One-sigma uncertainty on mag"}),
    ("clrcoeff", pa.float32(), {"description": "Photometric color correction coefficient"}),
    ("catflags", pa.int32(), {"description": "ZTF per-epoch quality bitmask"}),
)
CURVE_FIELDS = [
    pa.field(name, pa.list_(pa.field("element", dtype)), metadata=metadata)
    for name, dtype, metadata in EPOCH_FIELDS
]
SCHEMA = pa.schema([
    pa.field("objectid", pa.int64()),
    pa.field("filterid", pa.int8()),
    pa.field("fieldid", pa.int16()),
    pa.field("rcid", pa.int8()),
    pa.field("ra", pa.float64(), metadata={"unit": "deg"}),
    pa.field("dec", pa.float64(), metadata={"unit": "deg"}),
    pa.field("n_epochs_raw", pa.int64(), metadata={"description": "Published ZTF epoch count"}),
    pa.field("n_epochs", pa.int64(), metadata={"description": "Epoch count after the selected quality cut"}),
    pa.field("lightcurve", pa.struct(CURVE_FIELDS)),
])


def prepare_batch(batch, quality, min_points):
    """Filter aligned epoch lists together and keep the original curve identifiers."""
    curves = batch["lightcurve"]
    lists = [curves.field(field.name) for field in CURVE_FIELDS]
    if curves.null_count or any(values.null_count for values in lists):
        raise ValueError("ZTF curves must have present epoch lists")
    offsets = lists[0].offsets.to_numpy().astype(np.int64)
    counts = np.diff(offsets)
    if any(not np.array_equal(np.diff(values.offsets.to_numpy()), counts) for values in lists[1:]):
        raise ValueError("Epoch lists have different lengths")

    if quality != "all":
        time, mag, error, _, flags = [values.flatten() for values in lists]
        tested_flags = flags if quality == "clean" else pc.bit_wise_and(flags, 1 << 15)
        valid = pc.equal(tested_flags, 0)
        for condition in (pc.is_finite(time), pc.is_finite(mag), pc.is_finite(error), pc.greater(error, 0)):
            valid = pc.and_kleene(valid, condition)
        valid = pc.fill_null(valid, False)
        kept_offsets = np.empty(len(valid) + 1, dtype=np.int32)
        kept_offsets[0] = 0
        np.cumsum(valid.to_numpy(zero_copy_only=False), dtype=np.int32, out=kept_offsets[1:])
        new_offsets = kept_offsets[offsets - offsets[0]]
        counts = np.diff(new_offsets)
        new_offsets = pa.array(new_offsets)
        lists = [pa.ListArray.from_arrays(new_offsets, pc.filter(values.flatten(), valid)) for values in lists]

    lightcurve = pa.StructArray.from_arrays(
        [values.cast(field.type) for values, field in zip(lists, CURVE_FIELDS, strict=True)],
        fields=CURVE_FIELDS,
    )
    scalars = [batch[name].cast(field.type) for name, field in zip(INPUT_COLUMNS[:-1], list(SCHEMA)[:-2], strict=True)]
    result = pa.RecordBatch.from_arrays([*scalars, pa.array(counts, type=pa.int64()), lightcurve], schema=SCHEMA)
    return result.filter(pa.array(counts >= min_points)) if min_points else result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fingerprint(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def list_primary(raw, limit):
    from hats import read_hats
    from hats.io import pixel_catalog_file

    primary = read_hats(raw, single_catalog=False, read_moc=False).main_catalog
    files = []
    for pixel in sorted(primary.get_healpix_pixels()):
        tile = Path(pixel_catalog_file(primary.catalog_base_dir, pixel, npix_suffix=primary.catalog_info.npix_suffix))
        files_in_tile = sorted(tile.glob("*.parquet")) if tile.is_dir() else [tile]
        if not files_in_tile or any(not path.is_file() for path in files_in_tile):
            raise FileNotFoundError(f"Missing primary Parquet data at {tile}")
        files.extend(files_in_tile)
        if limit and len(files) >= limit:
            return files[:limit], None
    if not files:
        raise ValueError(f"No main catalog partitions in {raw}")
    return files, primary.catalog_info.total_rows


def make_plan(args):
    raw = args.root.resolve() / "raw"
    if (raw.parent / "download-complete.txt").read_text(encoding="utf-8").strip() != SOURCE:
        raise ValueError(f"Downloaded collection at {raw} is not marked complete for {SOURCE}")
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    settings = {
        "version": PLAN_VERSION, "source": SOURCE, "raw": str(raw), "quality": args.quality,
        "min_points": args.min_points, "limit": args.limit, "shards": args.shards,
    }
    path = run / "plan.json"
    with FileLock(run / "plan.lock", timeout=0):
        if path.exists():
            if read_json(path)["settings"] != settings:
                raise ValueError(f"Existing plan uses different settings. Choose another --run: {run}")
            print(f"Reusing {path}", flush=True)
            return
        files, total_rows = list_primary(raw, args.limit)
        entries = [{"path": file.relative_to(raw).as_posix(), "stat": fingerprint(file)} for file in files]
        # Round-robin across size order to spread large files across Slurm tasks.
        entries.sort(key=lambda entry: (-entry["stat"][0], entry["path"]))
        write_json(path, {"settings": settings, "files": entries, "total_rows": total_rows})
    print(f"Planned {len(entries):,} Parquet files in {args.shards} tasks at {run}", flush=True)


def paths_for(run, index):
    return run / "prepared" / f"part-{index:06d}.parquet", run / "receipts" / f"part-{index:06d}.json"


def check_receipt(output, receipt):
    if receipt["output_rows"]:
        if fingerprint(output) != receipt["output_stat"]:
            raise ValueError(f"Prepared shard changed: {output}")
    elif output.exists():
        raise ValueError(f"Unexpected prepared shard for an empty selection: {output}")


def prepare_file(run, index, input_file, expected_stat, settings, batch_rows):
    output, receipt_path = paths_for(run, index)
    if fingerprint(input_file) != expected_stat:
        raise ValueError(f"Input changed since planning: {input_file}")
    if receipt_path.is_file():
        check_receipt(output, read_json(receipt_path))
        return

    temporary = output.with_suffix(".tmp")
    stats = {
        "input_rows": 0, "output_rows": 0, "input_epochs": 0, "output_epochs": 0,
        "input_epochs_reported": 0, "input_curves_with_count_mismatch": 0,
    }
    try:
        with pq.ParquetFile(input_file) as parquet, pq.ParquetWriter(temporary, SCHEMA, compression="zstd") as writer:
            for batch in parquet.iter_batches(columns=INPUT_COLUMNS, batch_size=batch_rows):
                result = prepare_batch(batch, settings["quality"], settings["min_points"])
                # The published nepochs is retained as provenance. The delivered lists drive the cut.
                reported = batch["nepochs"]
                observed = pc.list_value_length(batch["lightcurve"].field("hmjd"))
                mismatch = pc.fill_null(pc.not_equal(reported, observed), True)
                stats["input_rows"] += batch.num_rows
                stats["input_epochs"] += pc.sum(observed).as_py() or 0
                stats["input_epochs_reported"] += pc.sum(reported).as_py() or 0
                stats["input_curves_with_count_mismatch"] += pc.sum(mismatch).as_py() or 0
                stats["output_rows"] += result.num_rows
                if result.num_rows:
                    stats["output_epochs"] += pc.sum(result["n_epochs"]).as_py()
                    writer.write_batch(result)
            if stats["input_rows"] != parquet.metadata.num_rows:
                raise ValueError(f"Incomplete read of {input_file}")
        if fingerprint(input_file) != expected_stat:
            raise ValueError(f"Input changed during preparation: {input_file}")
        if stats["output_rows"]:
            temporary.replace(output)
            stats["output_stat"] = fingerprint(output)
        write_json(receipt_path, stats)
    except Exception as error:
        error.add_note(f"ZTF input {input_file} (plan file {index})")
        raise
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{input_file}: {stats['output_rows']:,}/{stats['input_rows']:,} curves, "
          f"{stats['input_curves_with_count_mismatch']:,} with an epoch count discrepancy", flush=True)


def prepare(args):
    run = args.run.resolve()
    plan = read_json(run / "plan.json")
    settings = plan["settings"]
    shards = settings["shards"]
    if not 0 <= args.shard < shards:
        raise ValueError(f"--shard must be between 0 and {shards - 1}")
    for folder in ("prepared", "receipts"):
        (run / folder).mkdir(exist_ok=True)
    with FileLock(run / f"prepare-{args.shard}.lock", timeout=0):
        for index in range(args.shard, len(plan["files"]), shards):
            entry = plan["files"][index]
            prepare_file(run, index, Path(settings["raw"]) / entry["path"], entry["stat"], settings, args.batch_rows)


def verify_lsdb(collection, prepared):
    import lsdb

    with pq.ParquetFile(prepared) as parquet:
        sample = next(parquet.iter_batches(batch_size=1, columns=["objectid", "ra", "dec", "n_epochs"]))
    objectid, ra, dec, n_epochs = (sample[name][0].as_py() for name in sample.schema.names)
    nearby = lsdb.open_catalog(
        collection, columns=["objectid", "lightcurve"], search_filter=lsdb.ConeSearch(ra, dec, 1),
    ).compute(progress_bar=False)
    lengths = nearby.loc[nearby["objectid"] == objectid, "lightcurve"].array.list_lengths.tolist()
    if lengths != [n_epochs]:
        raise ValueError(f"LSDB could not retrieve the expected ZTF curve for {objectid}: {lengths}")


def verify_primary(primary, totals, min_points):
    metadata = pq.read_metadata(primary / "dataset" / "_metadata")
    if metadata.num_rows != totals["output_rows"]:
        raise ValueError(f"HATS count differs from the receipts: {primary}")
    if min_points == 0:
        return

    columns = {metadata.schema.column(i).path: i for i in range(metadata.num_columns)}
    epochs = 0
    for i in range(metadata.num_row_groups):
        group = metadata.row_group(i)
        counts = group.column(columns["n_epochs"]).statistics
        if counts is None or counts.min is None or counts.min < min_points:
            raise ValueError(f"HATS row group {i} does not verify the {min_points}-point cut")
        # A nonempty epoch list contributes one Parquet value per epoch.
        epochs += group.column(columns["lightcurve.hmjd.list.element"]).num_values
    if epochs != totals["output_epochs"]:
        raise ValueError(f"HATS epoch count differs from the receipts: {epochs:,}")


def check_completed_collection(collection, report):
    report_path = collection / BUILD_REPORT
    if collection.is_symlink() or not (collection / "collection.properties").is_file() or not report_path.is_file():
        raise FileExistsError(f"A validated ZTF DR24 collection is required at {collection}")
    saved = read_json(report_path)
    saved.setdefault("input_epochs_reported", saved["input_epochs"])
    saved.setdefault("input_curves_with_count_mismatch", 0)
    if saved != report:
        raise ValueError(f"Existing catalog differs from the prepared data: {collection}")


def build(args):
    from mmu.hats_import import cleanup_hats_ingest_workspace, write_hats_from_parquet_dir

    run = args.run.resolve()
    plan_bytes = (run / "plan.json").read_bytes()
    plan = json.loads(plan_bytes)
    settings = plan["settings"]
    out = run / "hats"
    stage = out / CATALOG
    final = stage
    if args.publish_to is not None:
        if settings["limit"] is not None:
            raise ValueError("Publication requires the full ZTF DR24 input plan")
        destination = args.publish_to.resolve(strict=True)
        if not destination.is_dir() or run.stat().st_dev != destination.stat().st_dev:
            raise ValueError("The work directory and publication root must share a filesystem")
        final = destination / CATALOG

    with FileLock(run / "build.lock", timeout=0):
        expected = set()
        totals = Counter(input_epochs_reported=0, input_curves_with_count_mismatch=0)
        for index in range(len(plan["files"])):
            output, receipt_path = paths_for(run, index)
            receipt = read_json(receipt_path)
            check_receipt(output, receipt)
            if receipt["output_rows"]:
                expected.add(output)
            # Earlier receipts were only written when the published and delivered lengths agreed.
            receipt.setdefault("input_epochs_reported", receipt["input_epochs"])
            totals.update({key: value for key, value in receipt.items() if key != "output_stat"})
        if not expected or expected != set((run / "prepared").rglob("*.parquet")):
            raise ValueError("Prepared Parquet inventory is empty or differs from the receipts")
        if plan["total_rows"] is not None and totals["input_rows"] != plan["total_rows"]:
            raise ValueError(f"Read {totals['input_rows']:,} rows, expected {plan['total_rows']:,} from IRSA")

        report = {**totals, "settings": settings, "plan_sha256": hashlib.sha256(plan_bytes).hexdigest()}
        if final != stage and (final.exists() or final.is_symlink()):
            check_completed_collection(final, report)
            print(f"Already published: {final}", flush=True)
            return

        checkpoint = out / "_hats_ingest_scratch" / f"hats_import_{CATALOG}" / ".mmu_hats_owned.json"
        if (stage / BUILD_REPORT).is_file():
            check_completed_collection(stage, report)
        else:
            primary = write_hats_from_parquet_dir(
                run / "prepared", out, CATALOG, n_workers=args.workers, debug=args.debug,
                chunksize=8192, pixel_threshold=32_768, highest_healpix_order=10,
                compression_level=3, sparse_mapping=True, resume=checkpoint.is_file(), retain_checkpoints=True,
            )
            verify_primary(Path(primary), totals, settings["min_points"])
            verify_lsdb(stage, min(expected))
            write_json(stage / BUILD_REPORT, report)
        if checkpoint.is_file():
            cleanup_hats_ingest_workspace(out, CATALOG)
        if final != stage:
            with FileLock(final.parent / f".{CATALOG}.publish.lock", timeout=0):
                if final.exists() or final.is_symlink():
                    raise FileExistsError(final)
                stage.rename(final)
    print(f"{final}: {totals['output_rows']:,} curves and {totals['output_epochs']:,} epochs", flush=True)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="inventory the local IRSA mirror and choose a build selection")
    plan.add_argument("--root", type=Path, required=True)
    plan.add_argument("--run", type=Path, required=True)
    plan.add_argument("--shards", type=positive, default=1)
    plan.add_argument("--limit", type=positive, help="limit the number of primary Parquet files for a pilot")
    plan.add_argument("--min-points", type=int, default=0, help="minimum epoch count after quality filtering")
    plan.add_argument("--quality", choices=("all", "clean", "usable"), default="all")
    plan.set_defaults(handler=make_plan)

    stage = commands.add_parser("prepare", help="stream and stage the files for one task in the plan")
    stage.add_argument("--run", type=Path, required=True)
    stage.add_argument("--shard", type=int, default=0)
    stage.add_argument("--batch-rows", type=positive, default=8192)
    stage.set_defaults(handler=prepare)

    ingest = commands.add_parser("build", help="build and validate the HATS collection from prepared files")
    ingest.add_argument("--run", type=Path, required=True)
    ingest.add_argument("--workers", type=positive, default=8)
    ingest.add_argument("--debug", action="store_true", help="use one in-process worker")
    ingest.add_argument("--publish-to", type=Path, help="MMU collection root on the same filesystem")
    ingest.set_defaults(handler=build)

    args = parser.parse_args(argv)
    if args.command == "plan" and args.min_points < 0:
        parser.error("--min-points must be nonnegative")
    args.handler(args)


if __name__ == "__main__":
    main()
