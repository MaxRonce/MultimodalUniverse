"""Freeze the Rubin i<22 production inputs in bounded TAP batches on Rusty."""

import argparse
import json
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
from filelock import FileLock

from scripts.lsst_dp2 import offline_cutouts as offline
from scripts.lsst_dp2.common import (
    BANDS,
    SELECTION_COLUMNS,
    read_catalog,
    sha256_file,
    validate_catalog,
)
from scripts.lsst_dp2.query_catalog import (
    DEFAULT_TAP_URL,
    _authenticated_tap,
    discover_columns,
    select_columns,
    write_catalog,
)
from scripts.lsst_dp2.query_dense_patch_catalog import patch_predicate, run_async_query
from scripts.lsst_dp2.schema import OUTPUT_SCHEMA_VERSION, PHOTOMETRY_SUFFIXES

CUT = "i_cModelMag < 22 AND i_extendedness = 1 AND griz_model_extendedness >= 0.8"
EXPECTED = 43174091
INVENTORY = f"SELECT tract, patch, COUNT(*) AS n_objects FROM dp2.Object AS obj WHERE {CUT} GROUP BY tract, patch"


def inventory(raw, root, service):
    cached = root / "inventory.parquet"
    if not cached.exists():
        write_catalog(run_async_query(service, INVENTORY, 2000000, 6, 10), str(cached))
    tab = read_catalog(cached)
    names = {c.lower(): c for c in tab.colnames}
    counts = {
        (int(t), int(p)): int(n)
        for t, p, n in zip(
            *(tab[names[c]] for c in ("tract", "patch", "n_objects")), strict=True
        )
    }
    if (
        len(counts) != len(tab)
        or sum(counts.values()) != EXPECTED
        or min(counts.values()) <= 0
    ):
        raise ValueError(
            f"Unexpected TAP inventory: {len(counts)} patches, {sum(counts.values())} objects; check release"
        )
    mirrors = defaultdict(list)
    for i in range(7):
        db = (
            raw
            / ("lsst_dp2_raw" + (f"_ext{i:02}" if i else ""))
            / "download_manifest.sqlite"
        )
        print("Reading", db, flush=True)
        with closing(
            sqlite3.connect(db.resolve(strict=True).as_uri() + "?mode=ro", uri=True)
        ) as con:
            con.row_factory = sqlite3.Row
            for row in con.execute(
                "SELECT "
                + ",".join(offline.MANIFEST_COLUMNS)
                + " FROM coadds ORDER BY tract,patch,band"
            ):
                key = (row["tract"], row["patch"])
                if key not in counts:
                    continue
                if row["status"] == "complete" and (
                    not row["sha256"]
                    or not row["dataset_id"]
                    or not Path(row["output_path"]).is_absolute()
                ):
                    raise ValueError(f"Invalid FITS metadata: {key}")
                mirrors[key].append(dict(row))
    ready = {}
    excluded = []
    for key, n in sorted(counts.items()):
        rows = mirrors.get(key, [])
        if rows and (
            len(rows) != 6
            or {r["band"] for r in rows} != set(BANDS)
            or any(r["status"] not in ("complete", "unavailable") for r in rows)
        ):
            raise ValueError(f"Overlapping or unresolved manifest: {key}")
        if any(r["status"] == "complete" for r in rows):
            ready[key] = n
        else:
            excluded.append([*key, n, "all_unavailable" if rows else "not_mirrored"])
    summary = {
        "where": CUT,
        "source_objects": EXPECTED,
        "objects": sum(ready.values()),
        "patches": len(ready),
        "excluded_patches": len(excluded),
        "excluded_objects": EXPECTED - sum(ready.values()),
        "manifest_status_counts": dict(
            Counter(r["status"] for key in ready for r in mirrors[key])
        ),
    }
    print(json.dumps(summary, indent=2), flush=True)
    offline._write_json(root / "coverage.json", summary)
    offline._write_json(
        root / "excluded.json",
        {"columns": ["tract", "patch", "objects", "reason"], "rows": excluded},
    )
    if not ready:
        raise ValueError("No matching local data")
    return summary, ready, mirrors


def batches(ready):
    group = {}
    size = 0
    for key, n in sorted(ready.items()):
        if group and (len(group) >= 200 or size + n > 50000):
            yield group
            group = {}
            size = 0
        group[key] = n
        size += n
    if group:
        yield group


def validate_batch(tab, group, *, service=None, confirmed=()):
    columns = validate_catalog(tab)
    required = [columns[k] for k in ("object_id", "tract", "patch", "ra", "dec")]
    required += ["i_cModelMag", "i_extendedness", "griz_model_extendedness"]
    if any(
        np.ma.getmaskarray(tab[c]).any() or not np.isfinite(tab[c]).all()
        for c in required
    ):
        raise ValueError(
            "Null or nonfinite identifiers, coordinates or selection fields"
        )
    found = Counter(
        zip(
            map(int, tab[columns["tract"]]),
            map(int, tab[columns["patch"]]),
            strict=True,
        )
    )
    if found != group or len(np.unique(tab[columns["object_id"]])) != len(tab):
        raise ValueError("Patch counts or object IDs inconsistent with TAP inventory")

    # TAP may serialize a value just inside a cut as the boundary itself.
    # Only an independent server-side selection can authorize these IDs.
    mag, ext, griz = (np.asarray(tab[c], dtype=np.float64) for c in required[-3:])
    bad = np.flatnonzero((mag >= 22) | (ext != 1) | (griz < 0.8))
    ids = [int(tab[columns["object_id"]][i]) for i in bad]
    if not ids:
        if confirmed:
            raise ValueError("Boundary IDs changed after Parquet round trip")
        return []
    examples = [
        (obj, mag[i].item(), ext[i].item(), griz[i].item())
        for obj, i in zip(ids[:5], bad[:5], strict=True)
    ]
    detail = f"{len(ids)} mismatches (objectId, mag, ext, griz): {examples}"
    if np.any((mag[bad] > 22.00001) | (ext[bad] != 1) | (griz[bad] < 0.799999)):
        raise ValueError(f"TAP selection mismatch: {detail}")
    if service is None:
        if sorted(ids) != sorted(confirmed):
            raise ValueError(f"Unconfirmed TAP selection mismatch: {detail}")
        return ids
    print(f"Rechecking TAP boundary: {detail}", flush=True)
    for start in range(0, len(ids), 200):
        subset = ids[start : start + 200]
        query = (
            f"SELECT objectId FROM dp2.Object AS obj WHERE {patch_predicate(list(group))} "
            f"AND ({CUT}) AND objectId IN ({', '.join(map(str, subset))})"
        )
        result = run_async_query(service, query, len(subset) + 1, 6, 10)
        if sorted(map(int, result["objectId"])) != sorted(subset):
            raise ValueError(f"TAP did not confirm boundary IDs: {detail}")
    print(f"TAP confirmed {len(ids)} boundary IDs", flush=True)
    return ids


def freeze(root, service, summary, ready, mirrors):
    columns = select_columns(discover_columns(service))
    required = {f"{b}_{field}" for b in BANDS for field in PHOTOMETRY_SUFFIXES}
    if not required.issubset(columns):
        raise ValueError(f"Missing photometry: {required - set(columns)}")
    scalars = {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "tap_columns": columns,
        "missing_optional": sorted(set(SELECTION_COLUMNS) - set(columns)),
    }
    offline._write_json(root / "scalars.json", scalars)
    print("Scalar schema:", json.dumps(scalars), flush=True)
    groups = list(batches(ready))
    staging = root / "staging"
    staging.mkdir(exist_ok=True)
    plan = dict(
        summary,
        version=1,
        scalars=scalars,
        software=offline._software(),
        bands=list(BANDS),
        image_shape=[6, 160, 160],
        objects_per_file=128,
        requested_shards=len(groups),
        inventory_sha256=sha256_file(root / "inventory.parquet"),
        shards=[],
    )
    for idx, group in enumerate(groups):
        dest = staging / f"{idx:05d}"
        query = f"SELECT {', '.join(columns)} FROM dp2.Object AS obj WHERE {patch_predicate(list(group))} AND ({CUT})"
        rows = [r for key in group for r in mirrors[key]]
        if not dest.exists():
            print(
                f"TAP {idx + 1}/{len(groups)}: {sum(group.values()):,} objects",
                flush=True,
            )
            tab = run_async_query(service, query, sum(group.values()) + 1, 6, 10)
            if missing := set(columns) - set(tab.colnames):
                raise ValueError(
                    f"TAP response missing requested columns: {sorted(missing)}"
                )
            confirmed = validate_batch(tab, group, service=service)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                folder = Path(tmp) / "batch"
                folder.mkdir()
                write_catalog(tab, str(folder / "objects.parquet"))
                offline._write_manifest(folder / "manifest.sqlite", rows)
                (folder / "query.adql").write_text(query)
                validate_batch(
                    read_catalog(folder / "objects.parquet"), group, confirmed=confirmed
                )
                offline._write_json(
                    folder / "receipt.json",
                    {
                        "index": idx,
                        "tap_confirmed_boundary_ids": confirmed,
                        "objects": len(tab),
                        "patches": len(group),
                        "catalog_sha256": sha256_file(folder / "objects.parquet"),
                        "manifest_sha256": sha256_file(folder / "manifest.sqlite"),
                    },
                )
                folder.rename(dest)
        receipt = json.loads((dest / "receipt.json").read_text())
        if (
            (dest / "query.adql").read_text() != query
            or receipt["objects"] != sum(group.values())
            or receipt["index"] != idx
            or receipt["catalog_sha256"] != sha256_file(dest / "objects.parquet")
            or receipt["manifest_sha256"] != sha256_file(dest / "manifest.sqlite")
        ):
            raise ValueError(f"Stale snapshot: {dest}")
        with closing(
            sqlite3.connect((dest / "manifest.sqlite").as_uri() + "?mode=ro", uri=True)
        ) as con:
            frozen = con.execute(
                "SELECT * FROM coadds ORDER BY tract,patch,band"
            ).fetchall()
        if frozen != [tuple(r[c] for c in offline.MANIFEST_COLUMNS) for r in rows]:
            raise ValueError(f"Raw manifest changed: {dest}")
        plan["shards"].append(receipt)
    offline._write_json(staging / "plan.json", plan)
    staging.rename(root / "inputs")
    print(f"READY: {len(groups)} shards; {plan['objects']:,} objects", flush=True)


def shard_indices(n, task, size):
    if not 0 <= task < size:
        raise ValueError("Invalid production array index or size")
    return range(task, n, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["inventory", "prepare", "extract", "gather"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    raw = args.raw.resolve(strict=True)
    if root.parent != raw or not root.name.startswith("lsst_dp2_prod_i22_"):
        parser.error(
            "Use a dedicated lsst_dp2_prod_i22_* directory next to the raw lots"
        )
    root.mkdir(exist_ok=True)
    if args.stage in ("inventory", "prepare"):
        with FileLock(str(root / ".prepare.lock"), timeout=0):
            if (root / "inputs").exists():
                resume = offline.load_plan(root)
                if resume.get("where") != CUT or (
                    resume["excluded_objects"] and not args.allow_partial
                ):
                    raise ValueError("Check existing snapshot selection and coverage")
                print("Already prepared", resume["objects"])
                return
            service = _authenticated_tap(DEFAULT_TAP_URL, os.environ["RSP_TOKEN"])
            summary, ready, mirrors = inventory(raw, root, service)
            if args.stage == "inventory":
                return
            if summary["excluded_objects"] and not args.allow_partial:
                raise ValueError(
                    "Missing patches: inspect coverage.json and excluded.json before opting in"
                )
            freeze(root, service, summary, ready, mirrors)
    elif args.stage == "extract":
        n = len(offline.load_plan(root)["shards"])
        task = int(os.environ["SLURM_ARRAY_TASK_ID"])
        size = int(os.environ["DP2_ARRAY_SIZE"])
        if int(os.environ["SLURM_ARRAY_TASK_COUNT"]) != size:
            raise ValueError("Slurm array size mismatch; submit the complete array")
        for idx in shard_indices(n, task, size):
            offline.extract(root, idx, workers=8)
    else:
        offline.gather(root, workers=20, pixel_threshold=512)


if __name__ == "__main__":
    main()
