"""Project Gaia DR4 epoch photometry into a source-level MMU HATS collection."""

import argparse
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from filelock import FileLock

from scripts.gaia_dr4 import esa
from scripts.gaia_dr4.build import (
    BATCH_ROWS,
    POSITION_COLUMNS,
    POSITION_SCHEMA,
    atomic_json,
    indexed,
    positions_for,
    positive,
    publish_shards,
    read_report,
    write_shards,
)

CATALOG = "MMU_Gaia_DR4_LightCurves"
PRODUCT = "epoch_photometry"
EPOCH_ROWS = 121_845_163_512
REGION_COUNT = 1788
# The densest order-10 pixel in the full DR4 epoch sample has 53,795 sources.
FULL_PIXEL_THRESHOLD = 65_536
HIGHEST_ORDER = 10
BANDS = ("g", "bp", "rp")
REPORT = "gaia-dr4-lightcurves-build.json"
TIME_METADATA = {"unit": "d", "time_scale": "TCB", "reference": "BJD - 2455197.5"}
EPOCH_FIELDS = [
    pa.field("transit_id", pa.int64()),
    *[
        field
        for band in BANDS
        for field in (
            pa.field(f"{band}_obs_time", pa.float64(), metadata=TIME_METADATA),
            pa.field(f"{band}_flux", pa.float32(), metadata={"unit": "electron/s"}),
            pa.field(f"{band}_flux_error", pa.float32(), metadata={"unit": "electron/s", "description": "Published epoch flux uncertainty"}),
        )
    ],
    *[pa.field(name, pa.int32()) for name in ("g_n_obs", "transit_acq_flags", "transit_proc_flags")],
]
EPOCH_SCHEMA = pa.schema([POSITION_SCHEMA.field("source_id"), *EPOCH_FIELDS])
CURVE_TYPE = pa.struct([
    pa.field(field.name, pa.list_(pa.field("element", field.type)), metadata=field.metadata)
    for field in EPOCH_FIELDS
])
SCHEMA = pa.schema([
    *POSITION_SCHEMA,
    *[pa.field(name, pa.int32(), nullable=False) for name in ("n_transits", "n_g", "n_bp", "n_rp")],
    pa.field("lightcurve", CURVE_TYPE, nullable=False),
])


def whole_source_batches(batches):
    """Keep the last source until all its rows have arrived from the sorted stream."""
    tail = None
    for batch in batches:
        if not batch.num_rows:
            continue
        table = pa.Table.from_batches([batch])
        if tail is not None:
            table = pa.concat_tables([tail, table])
        ids = table["source_id"].to_numpy()
        last_start = np.searchsorted(ids, ids[-1])
        if last_start:
            yield table.slice(0, last_start)
        tail = table.slice(last_start)
    if tail is not None:
        yield tail


def pack_sources(epochs, lookup):
    ids = epochs["source_id"].to_numpy()
    starts = np.concatenate(([0], np.flatnonzero(ids[1:] != ids[:-1]) + 1))
    offsets = np.append(starts, epochs.num_rows).astype(np.int32)
    source_ids = pa.array(ids[starts], type=pa.int64())
    ra, dec, located = positions_for(source_ids, lookup)

    values = {}
    for field in EPOCH_FIELDS:
        array = epochs[field.name].combine_chunks()
        if pa.types.is_floating(field.type):
            array = pc.if_else(pc.is_finite(array), array, None)
        values[field.name] = array
    points = []
    for band in BANDS:
        available = pc.and_(pc.is_valid(values[f"{band}_obs_time"]), pc.is_valid(values[f"{band}_flux"]))
        points.append(pa.array(np.add.reduceat(available.to_numpy(zero_copy_only=False), starts), type=pa.int32()))
    lists = [pa.ListArray.from_arrays(offsets, values[field.name], type=field.type) for field in CURVE_TYPE]
    curves = pa.StructArray.from_arrays(lists, fields=list(CURVE_TYPE))
    return pa.RecordBatch.from_arrays([
        source_ids, pa.array(ra, mask=~located), pa.array(dec, mask=~located),
        pa.array(np.diff(offsets)), *points, curves,
    ], schema=SCHEMA), located


def project_transits(path, batches):
    rows = 0
    with pq.ParquetWriter(path, EPOCH_SCHEMA, compression="zstd", compression_level=1) as writer:
        for batch in batches:
            if batch["transit_id"].null_count:
                raise ValueError("An epoch has no Gaia transit_id")
            writer.write_batch(pa.RecordBatch.from_arrays(
                [batch[name] for name in EPOCH_SCHEMA.names], schema=EPOCH_SCHEMA,
            ))
            rows += batch.num_rows
    return rows


def region_input(plan, region):
    return {"region": region, "manifests": plan["manifests"], "schema_version": plan["schema_version"]}


def prepare_region(run, region, inventory, plan, http, scratch, sort_memory):
    import duckdb

    def build(stage):
        transfer = esa.Transfer()
        with TemporaryDirectory(prefix=f"epochs-{region}-", dir=scratch or stage) as temporary:
            temp = Path(temporary)
            projection = temp / "epochs.parquet"
            batches = esa.remote_batches(http, PRODUCT, inventory[PRODUCT][region], EPOCH_SCHEMA.names, region, transfer)
            with closing(batches):
                seen = project_transits(projection, batches)
            print(f"Region {region}: downloaded {seen:,} projected transits", flush=True)
            positions = esa.remote_batches(http, "positions", inventory["positions"][region], POSITION_COLUMNS, region, transfer)
            with closing(positions):
                lookup, _ = esa.position_lookup(positions)

            counts = Counter(dict.fromkeys(("sources", "transits", "unlocated_sources", "unlocated_transits", *(f"n_{b}" for b in BANDS)), 0))
            with ExitStack() as cleanup:
                db = cleanup.enter_context(duckdb.connect(config={
                    "memory_limit": f"{sort_memory}GB", "temp_directory": str(temp / "sort"), "threads": "1",
                }))
                reader = db.execute(
                    "SELECT * FROM read_parquet(?) ORDER BY source_id, transit_id", [str(projection)]
                ).to_arrow_reader(BATCH_ROWS)
                cleanup.callback(reader.close)

                def located_sources():
                    unlocated_writer = None
                    for epochs in whole_source_batches(reader):
                        packed, located = pack_sources(epochs, lookup)
                        for band in BANDS:
                            counts[f"n_{band}"] += int(pc.sum(packed[f"n_{band}"]).as_py())
                        if not located.all():
                            missing = packed.filter(~located)
                            if unlocated_writer is None:
                                file = cleanup.enter_context(pa.OSFile(str(stage / "unlocated.arrow"), "wb"))
                                unlocated_writer = cleanup.enter_context(pa.ipc.new_file(file, SCHEMA))
                            unlocated_writer.write_batch(missing)
                            counts["unlocated_sources"] += missing.num_rows
                            counts["unlocated_transits"] += int(pc.sum(missing["n_transits"]).as_py())
                        main = packed.filter(located)
                        if main.num_rows:
                            counts["sources"] += main.num_rows
                            counts["transits"] += int(pc.sum(main["n_transits"]).as_py())
                            yield indexed(main, SCHEMA)

                write_shards(located_sources(), stage / "data", SCHEMA)
            if not seen or counts["transits"] + counts["unlocated_transits"] != seen:
                raise ValueError(f"Transit count changed while grouping region {region}")
        print(f"Region {region}: packed {seen:,} transits, {counts['sources']:,} HATS sources", flush=True)
        return {**counts, "input_transits": seen, "http_bytes": transfer.bytes, "http_requests": transfer.requests}

    return publish_shards(run / "prepared" / region, region_input(plan, region), build)


def prepare(args):
    run = args.root / args.mode
    run.mkdir(parents=True, exist_ok=True)
    with esa.http_pool(args.workers) as http:
        inventories, documents = esa.load_inventories(args.root, http, (PRODUCT, "positions"))
        ordered = sorted(inventories[PRODUCT], key=lambda r: (-sum(f.size for f in inventories[PRODUCT][r]), r))
        regions = [args.region or ordered[-1]] if args.mode == "pilot" else ordered
        if any(region not in inventories[PRODUCT] or region not in inventories["positions"] for region in regions):
            raise ValueError("An ESA region lacks epoch photometry or its position inventory")
        if args.mode == "full" and len(regions) != REGION_COUNT:
            raise ValueError(f"Expected {REGION_COUNT} ESA regions, found {len(regions)}")
        plan = {"mode": args.mode, "regions": regions, "manifests": documents, "schema_version": 1}
        plan_path = run / "esa-plan.json"
        with FileLock(run / "plan.lock", timeout=120):
            if not plan_path.exists():
                atomic_json(plan_path, plan)
            elif json.loads(plan_path.read_text(encoding="utf-8")) != plan:
                raise ValueError(f"ESA preparation plan has changed: {plan_path}")
        selected = regions[args.shard::args.shards]
        task = partial(
            prepare_region, run, inventory=inventories, plan=plan, http=http,
            scratch=args.scratch, sort_memory=args.sort_memory,
        )
        with ThreadPoolExecutor(args.workers) as pool:
            for _ in pool.map(task, selected):
                pass


def verify_collection(collection, report):
    import lsdb

    from mmu.gaia_lightcurves import iter_lightcurve_batches

    data = collection / collection.name / "dataset"
    meta = pq.read_metadata(data / "_metadata")
    transit = next(i for i in range(meta.num_columns) if meta.schema.column(i).path.startswith("lightcurve.transit_id."))
    rows = sum(meta.row_group(i).column(transit).num_values for i in range(meta.num_row_groups))
    if meta.num_rows != report["sources"] or rows != report["transits"]:
        raise ValueError(f"HATS count mismatch: {meta.num_rows:,} sources and {rows:,} transits")

    shard = next(data.rglob("*.parquet"))
    with closing(iter_lightcurve_batches(shard, batch_size=1)) as batches:
        sample = next(batches)
    sid, ra, dec = (sample.sources[name][0].as_py() for name in POSITION_COLUMNS)
    catalog = lsdb.open_catalog(
        collection, columns=[*POSITION_COLUMNS, "lightcurve"],
        search_filter=lsdb.ConeSearch(ra=ra, dec=dec, radius_arcsec=1),
    )
    nearby = catalog.compute()
    matched = nearby[nearby["source_id"] == sid]
    if len(matched) != 1:
        raise ValueError(f"LSDB failed to retrieve the light curve for {sid}")
    expected = pa.Table.from_batches([sample.curve(0)])
    observed = pa.Table.from_pandas(matched.iloc[0]["lightcurve"], schema=expected.schema, preserve_index=False)
    if not observed.equals(expected):
        raise ValueError(f"LSDB changed the transit values for {sid}")


def build_catalog(args):
    from mmu.hats_import import cleanup_hats_ingest_workspace, write_hats_from_parquet_dir

    run = args.root / args.mode
    source = run / "prepared"
    hats = run / "hats"
    pixel_threshold = FULL_PIXEL_THRESHOLD if args.mode == "full" else 32_768
    # Keep the original lock, but isolate both partial output and checkpoints
    # from the incompatible 32,768-row full build. Preserve the pilot path.
    output = hats / f"order{HIGHEST_ORDER}-rows{pixel_threshold}" if args.mode == "full" else hats
    name = CATALOG if args.mode == "full" else f"{CATALOG}_pilot"
    stage = output / name
    final = args.publish_to / name if args.publish_to else stage
    plan = json.loads((run / "esa-plan.json").read_text(encoding="utf-8"))
    if plan["mode"] != args.mode or set(plan["regions"]) != {p.name for p in source.iterdir()}:
        raise ValueError("Prepared region directories differ from the ESA plan")
    totals = Counter()
    for region in plan["regions"]:
        region_report = read_report(source / region)
        if region_report["input"] != region_input(plan, region):
            raise ValueError(f"Unexpected input receipt for region {region}")
        totals.update({k: v for k, v in region_report.items() if k != "input"})
    if args.mode == "full" and totals["input_transits"] != EPOCH_ROWS:
        raise ValueError(f"Expected {EPOCH_ROWS:,} transits, read {totals['input_transits']:,}")
    if totals["transits"] + totals["unlocated_transits"] != totals["input_transits"]:
        raise ValueError("The region receipts do not account for all ESA transits")

    output.mkdir(parents=True, exist_ok=True)
    if output.stat().st_dev != final.parent.stat().st_dev:
        raise ValueError("Staging and publication must share a filesystem")
    with FileLock(hats / "lightcurves-build.lock", timeout=0):
        if (final / REPORT).is_file():
            saved = json.loads((final / REPORT).read_text(encoding="utf-8"))
            if saved["esa_plan"] != plan or any(saved[key] != count for key, count in totals.items()):
                raise ValueError(f"Existing catalog differs from the prepared data: {final}")
            print(f"Already built: {final}", flush=True)
            return
        if final != stage and (final.exists() or final.is_symlink()):
            raise FileExistsError(final)
        if not (stage / REPORT).is_file():
            checkpoint = output / "_hats_ingest_scratch" / f"hats_import_{name}" / ".mmu_hats_owned.json"
            print(f"HATS order <= {HIGHEST_ORDER}, <= {pixel_threshold:,} sources/pixel, "
                  f"resume={checkpoint.is_file()}, staging={output}", flush=True)
            write_hats_from_parquet_dir(
                source, output, name, n_workers=args.workers, debug=args.debug,
                chunksize=8192, pixel_threshold=pixel_threshold, highest_healpix_order=HIGHEST_ORDER,
                compression_level=3, sparse_mapping=True, resume=checkpoint.is_file(), retain_checkpoints=True,
            )
            verify_collection(stage, totals)
            for region in plan["regions"]:
                missing = source / region / "unlocated.arrow"
                if missing.is_file():
                    auxiliary = stage / "unlocated"
                    auxiliary.mkdir(exist_ok=True)
                    shutil.copyfile(missing, auxiliary / f"{region}.arrow")
            atomic_json(stage / REPORT, {
                **totals, "esa_plan": plan, "source": esa.CDN, "code_revision": args.code_revision,
                "pixel_threshold": pixel_threshold, "highest_healpix_order": HIGHEST_ORDER,
            })
            cleanup_hats_ingest_workspace(output, name)
        if final != stage:
            stage.rename(final)
        print(f"Built {totals['sources']:,} spatial light curves, {totals['transits']:,} transits in {final}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    prep.add_argument("--region", help="ESA region for the pilot, defaulting to the smallest")
    prep.add_argument("--shards", type=positive, default=1)
    prep.add_argument("--shard", type=int, default=os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    prep.add_argument("--sort-memory", type=positive, default=2, help="DuckDB memory target per worker in GB")
    prep.add_argument("--scratch", type=Path, help="Optional scratch directory for projected epochs and sort spill")
    ingest = stages.add_parser("build")
    ingest.add_argument("--publish-to", type=Path, help="MMU output root on the same filesystem")
    ingest.add_argument("--debug", action="store_true")
    ingest.add_argument("--code-revision")
    for stage in (prep, ingest):
        stage.add_argument("--mode", choices=("pilot", "full"), required=True)
        stage.add_argument("--workers", type=positive, default=1)
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        if not 0 <= args.shard < args.shards:
            parser.error("--shard must be between 0 and --shards minus one")
        if args.mode == "pilot" and args.shards != 1:
            parser.error("the pilot uses one shard")
        if args.mode == "full" and args.region:
            parser.error("--region applies to the pilot")
        prepare(args)
    else:
        build_catalog(args)


if __name__ == "__main__":
    main()
