"""Select the North parent sample and distribute its bricks across workers."""

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits
from filelock import FileLock

from .archive import (
    BANDS,
    BRICK_RE,
    RELEASE_BY_CODE,
    atomic_json,
    download,
    fingerprint,
    load_json,
    sweep_inventory,
)

SIZE = 160
SELECTION_VERSION = 1
Z_FLUX_LIMIT = 10 ** ((22.5 - 21.0) / 2.5)
GALAXY_TYPES = ("REX", "EXP", "DEV", "SER")
CATALOG_VETO = sum(1 << bit for bit in (0, 1, 2, 3, 4, 5, 6, 7, 11))

PARENT_SCHEMA = pa.schema(
    [
        ("release", pa.int16()),
        ("brickid", pa.int32()),
        ("objid", pa.int32()),
        ("brickname", pa.string()),
        ("ra", pa.float64()),
        ("dec", pa.float64()),
        ("type", pa.string()),
        ("maskbits", pa.int32()),
        ("ebv", pa.float32()),
        ("mw_transmission_z", pa.float32()),
        ("shape_r", pa.float32()),
        ("shape_e1", pa.float32()),
        ("shape_e2", pa.float32()),
        *(
            (f"{quantity}_{band}", pa.float32())
            for quantity in ("flux", "fiberflux", "psfdepth", "psfsize")
            for band in BANDS
        ),
        *((f"nobs_{band}", pa.int16()) for band in BANDS),
    ]
)


def signature(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def seed(run, raw, release, selected_sweeps=None, archive=None):
    inventory = run / "inventory.json"
    archive = (archive or release.archive).rstrip("/")
    run.mkdir(parents=True, exist_ok=True)
    with FileLock(str(inventory) + ".lock"):
        existing = load_json(inventory) if inventory.exists() else None
        if existing and (
            existing["release"] != release.code or existing["archive"] != archive
        ):
            raise ValueError(
                f"Release or archive differs from {inventory}; use a fresh run directory"
            )
        sweeps = sweep_inventory(raw, release, archive)
        if selected_sweeps:
            absent = set(selected_sweeps) - set(sweeps)
            if absent:
                raise ValueError(f"Unknown North sweeps: {sorted(absent)}")
            sweeps = {name: sweeps[name] for name in sorted(set(selected_sweeps))}
        value = {
            "release": release.code,
            "selection_version": SELECTION_VERSION,
            "archive": archive,
            "sweeps": sweeps,
        }
        if existing is not None and existing != value:
            raise ValueError(
                f"Inventory differs from {inventory}; use a fresh run directory"
            )
        if existing is None:
            atomic_json(inventory, value)
    return inventory


def selection(data):
    flux = np.asarray(data["FLUX_Z"], dtype=np.float64)
    transmission = np.asarray(data["MW_TRANSMISSION_Z"], dtype=np.float64)
    selected = np.isfinite(flux) & np.isfinite(transmission) & (transmission > 0)
    selected &= flux > Z_FLUX_LIMIT * transmission
    selected &= np.isin(np.char.strip(data["TYPE"].astype("U")), GALAXY_TYPES)
    selected &= (data["MASKBITS"] & CATALOG_VETO) == 0
    for band in BANDS:
        selected &= data[f"NOBS_{band.upper()}"] > 0
    return np.flatnonzero(selected)


def _arrow(data, indices):
    arrays = []
    for field in PARENT_SCHEMA:
        values = data[field.name.upper()][indices]
        if pa.types.is_string(field.type):
            values = np.char.strip(values.astype("U"))
        else:
            values = np.asarray(values, dtype=field.type.to_pandas_dtype())
        arrays.append(pa.array(values, type=field.type))
    return pa.Table.from_arrays(arrays, schema=PARENT_SCHEMA)


def prepare_sweep(name, raw, run, inventory):
    release = RELEASE_BY_CODE[inventory["release"]]
    output = run / "parent" / Path(name).with_suffix(".parquet")
    marker = output.with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = {
        "sweep_sha256": inventory["sweeps"][name],
        "selection_version": SELECTION_VERSION,
    }
    with FileLock(str(output) + ".lock"):
        if marker.exists():
            state = load_json(marker)
            if state["input"] != expected or state["file"] != fingerprint(output):
                raise ValueError(f"Parent checkpoint differs from {output}")
            return state["selected"]
        path = download(
            raw,
            release.sweep_dir / name,
            inventory["sweeps"][name],
            archive=inventory["archive"],
        )
        with fits.open(path, memmap=True) as hdus:
            sources = hdus[1].data
            scanned = len(sources)
            indices = selection(sources)
            names = np.char.strip(sources["BRICKNAME"][indices].astype("U"))
            order = np.argsort(names, kind="stable")
            indices, names = indices[order], names[order]
            by_prefix = defaultdict(list)
            bricks, starts, counts = np.unique(
                names, return_index=True, return_counts=True
            )
            for brick, start, count in zip(
                bricks.tolist(), starts.tolist(), counts.tolist()
            ):
                if not BRICK_RE.fullmatch(brick):
                    raise ValueError(f"Bad BRICKNAME in {name}: {brick!r}")
                by_prefix[brick[:3]].append((brick, start, count))
            temporary = output.with_suffix(".parquet.part")
            groups = {}
            try:
                with pq.ParquetWriter(
                    temporary, PARENT_SCHEMA, compression="zstd", compression_level=1
                ) as writer:
                    for group, (prefix, items) in enumerate(by_prefix.items()):
                        start = items[0][1]
                        expected_rows = sum(count for _, _, count in items)
                        table = _arrow(sources, indices[start : start + expected_rows])
                        if np.any(table["release"].to_numpy() != release.code):
                            raise ValueError(
                                f"Unexpected source release in {name}; expected {release.code}"
                            )
                        writer.write_table(table, row_group_size=expected_rows)
                        groups[prefix] = {
                            "group": group,
                            "bricks": {brick: count for brick, _, count in items},
                        }
                os.replace(temporary, output)
                atomic_json(
                    marker,
                    {
                        "input": expected,
                        "file": fingerprint(output),
                        "scanned": scanned,
                        "selected": len(indices),
                        "groups": groups,
                    },
                )
            finally:
                temporary.unlink(missing_ok=True)
    return len(indices)


def make_plan(run, batch_rows, max_bricks=None):
    inventory = load_json(run / "inventory.json")
    plan_path = run / "plan.json"
    with FileLock(str(plan_path) + ".lock"):
        prefixes = {}
        scanned = selected = 0
        for sweep, digest in inventory["sweeps"].items():
            path = run / "parent" / Path(sweep).with_suffix(".parquet")
            marker = load_json(path.with_suffix(".json"))
            if marker["file"] != fingerprint(path) or marker["input"] != {
                "sweep_sha256": digest,
                "selection_version": SELECTION_VERSION,
            }:
                raise ValueError(f"Stale sweep checkpoint: {path}")
            scanned += marker["scanned"]
            selected += marker["selected"]
            for prefix, group in marker["groups"].items():
                entry = prefixes.setdefault(
                    prefix, {"inputs": [], "bricks": defaultdict(int)}
                )
                entry["inputs"].append([path.name, group["group"], marker["file"]])
                for brick, count in group["bricks"].items():
                    entry["bricks"][brick] += count
        if not prefixes:
            raise ValueError("The North selection retained no candidates")
        batches = {}
        remaining = max_bricks
        for prefix, entry in sorted(prefixes.items()):
            bricks = sorted(entry["bricks"])[:remaining]
            if remaining is not None:
                remaining -= len(bricks)
            groups, group, rows = [], [], 0
            for brick in bricks:
                count = entry["bricks"][brick]
                if group and rows + count > batch_rows:
                    groups.append(group)
                    group, rows = [], 0
                group.append([brick, count])
                rows += count
            if group:
                groups.append(group)
                batches[prefix] = {"inputs": entry["inputs"], "batches": groups}
        plan = {
            "inventory": signature(inventory),
            "archive": inventory["archive"],
            "scanned": scanned,
            "selected_in_sweeps": selected,
            "batch_rows": batch_rows,
            "max_bricks": max_bricks,
            "prefixes": batches,
        }
        if plan_path.exists() and load_json(plan_path) != plan:
            raise ValueError(
                f"Plan differs from {plan_path}; use a fresh run directory"
            )
        if not plan_path.exists():
            atomic_json(plan_path, plan)
    return plan
