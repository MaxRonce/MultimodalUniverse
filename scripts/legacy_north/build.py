"""Run the resumable Legacy North pipeline from raw FITS to a HATS collection."""

import argparse
import heapq
import json
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .archive import (
    RELEASE_BY_CODE,
    RELEASES,
    atomic_json,
    download_brick,
    load_json,
    parallel_download,
)
from .catalog import make_plan, prepare_sweep, seed, signature
from .extract import extract_prefixes, read_checkpoint, state_paths


def _assign(weights, index, count):
    """Spread heavy shards across the allocation while keeping each brick on one task."""
    bins = [(0, slot) for slot in range(count)]
    result = []
    for key, weight in sorted(weights.items(), key=lambda item: (-item[1], item[0])):
        used, slot = heapq.heappop(bins)
        if slot == index:
            result.append(key)
        heapq.heappush(bins, (used + weight, slot))
    return sorted(result)


def preflight(run, plan, order, threshold, workers):
    from hats.pixel_math import healpix_shim as hp

    identity = load_json(run / "extraction-config.json")
    if identity["plan"] != signature(plan):
        raise ValueError("The extraction checkpoints belong to a different plan")
    files = {}
    candidates = 0
    for prefix, entry in plan["prefixes"].items():
        for index, bricks in enumerate(entry["batches"]):
            count = sum(rows for _, rows in bricks)
            candidates += count
            output, marker = state_paths(run, prefix, index)
            state = read_checkpoint(output, marker, identity, count)
            if state["rows"]:
                files[output] = state["rows"]
    actual = set((run / "extraction").rglob("*.parquet"))
    if actual != set(files) or not files:
        raise ValueError(
            "Extraction Parquet inventory is empty or differs from the completed plan"
        )

    def occupancy(path):
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != files[path]:
            raise ValueError(f"Row count differs from checkpoint: {path}")
        table = parquet.read(columns=["ra", "dec"], use_threads=False)
        pixels = hp.radec2pix(order, table["ra"].to_numpy(), table["dec"].to_numpy())
        return np.unique(pixels, return_counts=True)

    counts = np.zeros(12 * 4**order, dtype=np.int64)
    for pixels, rows in parallel_download(files, occupancy, workers):
        counts[pixels] += rows
    total, highest = int(counts.sum()), int(counts.max())
    if total != sum(files.values()):
        raise ValueError("Preflight changed the extraction row count")
    report = {
        "candidates": candidates,
        "rows": total,
        "rejected_centroid": candidates - total,
        "parquet_files": len(files),
        "parquet_bytes": sum(path.stat().st_size for path in files),
        "highest_order": order,
        "max_pixel_rows": highest,
        "pixel_threshold": threshold,
    }
    if highest > threshold:
        raise ValueError(
            f"Order {order} has {highest:,} rows in one pixel, above {threshold:,}. "
            "Increase the highest order or budget memory for a larger partition."
        )
    return report, next(iter(files))


def verify_sample(collection, catalog_name, source, expected_rows):
    import hats
    import lsdb

    names = ["object_id", "ra", "dec", "image"]
    original = next(
        pq.ParquetFile(source).iter_batches(batch_size=1, columns=names)
    ).to_pylist()[0]
    primary = collection / catalog_name
    if hats.read_hats(primary).catalog_info.total_rows != expected_rows:
        raise ValueError("HATS catalog row count differs from the extraction")
    result = lsdb.open_catalog(
        collection,
        columns=names,
        search_filter=lsdb.ConeSearch(
            ra=original["ra"], dec=original["dec"], radius_arcsec=1
        ),
    ).compute()
    matched = result[result["object_id"] == original["object_id"]]
    if len(matched) != 1:
        raise ValueError("LSDB could not retrieve the expected North ID exactly once")
    image = matched.iloc[0]["image"]
    for key in ("flux", "ivar", "mask"):
        # Arrow-backed pandas may expose nested object arrays at each list level.
        values = np.stack([np.stack(list(plane)) for plane in image[key]])
        if not np.array_equal(values, original["image"][key]):
            raise ValueError(f"HATS changed the sampled {key} stamp")


def ingest(args, release, plan, report, sample):
    from mmu.hats_import import write_hats_from_parquet_dir

    kwargs = {
        "output_path": args.output_root,
        "catalog_name": release.catalog_name,
        "pixel_threshold": args.pixel_threshold,
        "lowest_healpix_order": args.lowest_order,
        "highest_healpix_order": args.highest_order,
        "chunksize": args.hats_batch,
        "compression": "zstd",
        "compression_level": args.compression,
        "n_workers": args.workers,
        "sparse_mapping": True,
        "ingest_scratch_parent": args.ingest_scratch,
        "resume": args.resume,
        "retain_checkpoints": True,
    }
    source = args.run / "extraction"
    if args.scheduler_file:
        from dask.distributed import Client

        with Client(scheduler_file=str(args.scheduler_file)) as client:
            client.wait_for_workers(args.workers, timeout="20m")
            primary = write_hats_from_parquet_dir(source, client=client, **kwargs)
    else:
        primary = write_hats_from_parquet_dir(source, debug=args.debug, **kwargs)
    collection = Path(primary).parent
    verify_sample(collection, release.catalog_name, sample, report["rows"])
    atomic_json(
        collection / "north-build.json",
        {
            **report,
            "release": release.name,
            "release_id": release.code,
            "archive": plan["archive"],
            "sweep_inventory_sha256": plan["inventory"],
            "plan_sha256": signature(plan),
            "pilot_max_bricks": plan["max_bricks"],
            "selection": "MMU South optical cuts adapted to North grz; extinction-corrected z < 21",
        },
    )
    print(f"Validated {report['rows']:,} North objects in {collection}", flush=True)


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", required=True, type=Path, help="shared raw download cache"
    )
    parser.add_argument(
        "--run", required=True, type=Path, help="persistent build directory"
    )
    phases = parser.add_subparsers(dest="phase", required=True)
    initial = phases.add_parser("seed", help="pin the published North sweep inventory")
    initial.add_argument("--release", choices=RELEASES, default="dr11")
    initial.add_argument(
        "--archive", help="mirror of the selected release's north directory"
    )
    initial.add_argument(
        "--sweep", action="append", help="exact sweep basename for a bounded pilot"
    )
    for phase in ("sweeps", "coadds", "extract"):
        stage = phases.add_parser(phase)
        stage.add_argument("--task", type=int, default=0)
        stage.add_argument("--tasks", type=_positive, default=1)
        stage.add_argument(
            "--workers",
            type=_positive,
            default={"sweeps": 4, "coadds": 24, "extract": 4}[phase],
        )
        if phase == "extract":
            stage.add_argument("--row-group", type=_positive, default=24)
            stage.add_argument("--compression", type=int, default=1)
    planning = phases.add_parser("plan")
    planning.add_argument("--batch-rows", type=_positive, default=2048)
    planning.add_argument(
        "--max-bricks", type=_positive, help="bound a pilot to the first N bricks"
    )
    for phase in ("preflight", "ingest"):
        stage = phases.add_parser(phase)
        stage.add_argument(
            "--highest-order", type=int, choices=range(3, 13), default=10
        )
        stage.add_argument("--pixel-threshold", type=_positive, default=1024)
        stage.add_argument("--verify-workers", type=_positive, default=8)
    processing = phases.choices["ingest"]
    processing.add_argument("--output-root", required=True, type=Path)
    processing.add_argument("--ingest-scratch", type=Path)
    processing.add_argument("--lowest-order", type=int, default=4)
    processing.add_argument("--hats-batch", type=_positive, default=16)
    processing.add_argument("--compression", type=int, default=3)
    processing.add_argument("--workers", type=_positive, default=4)
    processing.add_argument("--scheduler-file", type=Path)
    processing.add_argument("--resume", action="store_true")
    processing.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    args.raw, args.run = args.raw.resolve(), args.run.resolve()

    if args.phase == "seed":
        print(
            seed(args.run, args.raw, RELEASES[args.release], args.sweep, args.archive)
        )
        return
    if hasattr(args, "task") and not 0 <= args.task < args.tasks:
        parser.error("--task must be in [0, --tasks)")
    inventory = load_json(args.run / "inventory.json")
    release = RELEASE_BY_CODE[inventory["release"]]
    if args.phase == "sweeps":
        names = sorted(inventory["sweeps"])[args.task :: args.tasks]
        operation = partial(
            prepare_sweep, raw=args.raw, run=args.run, inventory=inventory
        )
        count = sum(parallel_download(names, operation, args.workers))
        print(
            f"Selected {count:,} North candidates from {len(names)} sweeps", flush=True
        )
        return
    if args.phase == "plan":
        plan = make_plan(args.run, args.batch_rows, args.max_bricks)
        groups = [
            batch for entry in plan["prefixes"].values() for batch in entry["batches"]
        ]
        print(
            f"Planned {sum(len(batch) for batch in groups):,} bricks in {len(groups):,} extraction shards "
            f"from {plan['selected_in_sweeps']:,} selected sweep rows",
            flush=True,
        )
        return

    plan = load_json(args.run / "plan.json")
    if plan["inventory"] != signature(inventory):
        raise ValueError("The plan belongs to a different sweep inventory")
    if args.phase == "coadds":
        bricks = sorted(
            brick
            for entry in plan["prefixes"].values()
            for batch in entry["batches"]
            for brick, _ in batch
        )[args.task :: args.tasks]
        operation = partial(
            download_brick, root=args.raw, release=release, archive=plan["archive"]
        )
        for done, _ in enumerate(parallel_download(bricks, operation, args.workers), 1):
            if done % 25 == 0:
                print(f"Verified {done:,}/{len(bricks):,} bricks", flush=True)
        print(f"Verified {len(bricks):,} North bricks", flush=True)
    elif args.phase == "extract":
        weights = {
            prefix: sum(rows + 256 for batch in entry["batches"] for _, rows in batch)
            for prefix, entry in plan["prefixes"].items()
        }
        prefixes = _assign(weights, args.task, args.tasks)
        if prefixes:
            extract_prefixes(
                args.run,
                args.raw,
                plan,
                prefixes,
                args.workers,
                args.row_group,
                args.compression,
            )
    else:
        if args.phase == "ingest" and not 0 <= args.lowest_order <= args.highest_order:
            parser.error("--lowest-order must be between zero and --highest-order")
        report, sample = preflight(
            args.run,
            plan,
            args.highest_order,
            args.pixel_threshold,
            args.verify_workers,
        )
        print(json.dumps(report, indent=2), flush=True)
        if args.phase == "ingest":
            ingest(args, release, plan, report, sample)


if __name__ == "__main__":
    main()
