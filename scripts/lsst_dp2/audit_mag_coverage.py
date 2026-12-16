"""Estimate magnitude-only DP2 coverage from TAP and read-only Rusty manifests."""

import argparse
import csv
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from scripts.lsst_dp2.common import BANDS
from scripts.lsst_dp2.query_dense_patch_catalog import (
    DEFAULT_TAP_URL,
    _authenticated_tap,
    run_async_query,
)


def local_inventory(base):
    local = {}
    files = size = 0
    for i in range(7):
        name = "lsst_dp2_raw" + (f"_ext{i:02}" if i else "")
        path = base / name / "download_manifest.sqlite"
        print("Reading", path, flush=True)
        with closing(
            sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)
        ) as db:
            for t, p, b, status, n in db.execute(
                "SELECT tract,patch,band,status,bytes FROM coadds"
            ):
                bands = local.setdefault((t, p), {})
                if (
                    b not in BANDS
                    or b in bands
                    or status not in ("complete", "unavailable")
                ):
                    raise ValueError(
                        f"Unexpected manifest row: {name} {t}/{p}/{b} {status}"
                    )
                bands[b] = status
                if status == "complete":
                    files += 1
                    size += n
    if len(local) != 167455 or any(len(b) != len(BANDS) for b in local.values()):
        raise ValueError(
            f"Expected 167455 patches with six decisions each, got {len(local)} patches"
        )
    print(
        f"Manifests: {files:,} FITS, {size / 1e12:.2f} TB across {len(local):,} patches",
        flush=True,
    )
    return local, size / files


def summarize(counts, local, mean_bytes):
    result = dict(
        sources=sum(counts.values()),
        patches=len(counts),
        covered_any=0,
        covered_i=0,
        covered_six=0,
        no_local_band_known=0,
        new_patches=0,
        sources_on_new_patches=0,
        known_unavailable_products=0,
    )
    for key, n in counts.items():
        if key not in local:
            result["new_patches"] += 1
            result["sources_on_new_patches"] += n
            continue
        bands = local[key]
        have = sum(v == "complete" for v in bands.values())
        result["known_unavailable_products"] += len(BANDS) - have
        result["covered_any" if have else "no_local_band_known"] += n
        if bands["i"] == "complete":
            result["covered_i"] += n
        if have == len(BANDS):
            result["covered_six"] += n
    tasks = result["new_patches"] * len(BANDS)
    result["new_band_queries"] = tasks
    result["estimated_GB_if_all_available"] = round(tasks * mean_bytes / 1e9, 2)
    result["covered_any_percent"] = round(
        100 * result["covered_any"] / result["sources"], 3
    )
    return result


def inventory(service, mag, out):
    query = (
        "SELECT tract, patch, COUNT(*) AS n_objects FROM dp2.Object AS obj "
        f"WHERE i_cModelMag < {mag} GROUP BY tract, patch"
    )
    print(query, flush=True)
    path = out / f"i{mag}_inventory.csv"
    if not path.exists():
        tab = run_async_query(
            service, query, maxrec=2000000, attempts=3, base_seconds=10
        )
        names = {c.lower(): c for c in tab.colnames}
        columns = ("tract", "patch", "n_objects")
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            for row in zip(*(tab[names[c]] for c in columns), strict=True):
                writer.writerow(tuple(map(int, row)))
        tmp.replace(path)
    counts = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = int(row["tract"]), int(row["patch"])
            n = int(row["n_objects"])
            if key in counts or n <= 0:
                raise ValueError(f"Invalid TAP counts at {key}")
            counts[key] = n
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mag", type=int, nargs="+", default=[23, 22, 21])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    local, mean = local_inventory(args.raw)
    service = _authenticated_tap(DEFAULT_TAP_URL, os.environ["RSP_TOKEN"])
    for mag in args.mag:
        counts = inventory(service, mag, args.out)
        if mag >= 21 and not local.keys() <= counts.keys():
            raise ValueError(
                "TAP inventory missing original patches; check release or truncation"
            )
        result = summarize(counts, local, mean)
        with (args.out / f"i{mag}_new_patches.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["tract", "patch", "n_objects"])
            for (t, p), n in sorted(counts.items(), key=lambda item: -item[1]):
                if (t, p) not in local:
                    writer.writerow([t, p, n])
        report = json.dumps(result, indent=2)
        (args.out / f"i{mag}_summary.json").write_text(report)
        print(f"i < {mag} (sources, not confirmed galaxies):", report, flush=True)


if __name__ == "__main__":
    main()
