"""Publish the December 2026 Rusty Roman build and optionally remove its staging files."""

import argparse
import json
import os
from pathlib import Path
import shutil
import uuid

from filelock import FileLock
import pyarrow.parquet as pq

from build_parent_sample_hats import inventory, source_coordinates, validate

BASE = Path("/mnt/ceph/users/polymathic")
RUN = BASE / "mronceray/roman"
DEST = BASE / "MultimodalUniverse_v1.6/MMU_Roman_WFI"
ARCHIVE = BASE / "external_data/astro/Roman_WFI/commissioning_2026"
N = 2_955_283
DIGEST = "7e3255ba55473fd604e315015dd03871da119a11488c5e1c452cdf974df53c3b"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def move(source, target):
    """Reserve an absent directory, then rename over our empty reservation on Linux."""
    require(source.is_dir() and not source.is_symlink(), f"Unexpected source: {source}")
    # Ceph clients may reject renameat2(RENAME_NOREPLACE) with EINVAL.
    # mkdir is exclusive, including for an existing empty destination.
    target.mkdir(mode=0o700, exist_ok=False)
    reserved = target.lstat()
    try:
        os.rename(source, target)
    except OSError:
        # Never recursively remove anything, even on a cross-device failure.
        try:
            if os.path.samestat(reserved, target.lstat()):
                target.rmdir()
        except OSError as cleanup:
            print(f"Check reservation {target}: {cleanup}", flush=True)
        raise
    print(f"Moved {source} -> {target}", flush=True)


def publish(clean):
    root = RUN / "quality"
    source = root / "hats/roman_wfi"
    raw = RUN / "inventory/raw"
    work = root / "hats-work"
    require(DEST.parent.is_dir() and ARCHIVE.parent.parent.is_dir(), "Check shared parent paths")
    require(root.resolve() == root and root.is_dir(), "Unexpected build directory")
    with FileLock(root / "mosaic.lock", timeout=0):
        report = json.loads((root / "hats-summary.json").read_text())
        require(
            report.get("validated") is True and report["collection"] == str(source),
            "Expected a validated Roman build",
        )
        require(
            report["candidates"] == N and report["source_sha256"] == DIGEST,
            "Unexpected run identity",
        )
        require(source.is_dir() and not os.path.lexists(DEST), "Check source and destination")
        require(not os.path.lexists(ARCHIVE), f"Archive exists: {ARCHIVE}")
        for directory in (root / "mmu", work / "parquet", source, raw):
            require(directory.resolve() == directory, f"Unexpected symlink: {directory}")
        print("Checking HDF5 inventory and Parquet metadata", flush=True)
        paths, info = inventory(root)
        require(info == {"candidates": N, "source_sha256": DIGEST}, "Changed HDF5 inputs")
        require(len(paths) == len(set(paths)) == 1050, "Unexpected input list")
        prepared = [work / "parquet" / f"{p.parent.name}-{p.stem}.parquet" for p in paths]
        for group, directory, pattern in [
            (paths, root / "mmu", "healpix=*/*.hdf5"),
            (prepared, work / "parquet", "*.parquet"),
        ]:
            require(set(group) == set(directory.glob(pattern)), "Unexpected staging files")
            require(all(p.resolve() == p and p.is_file() for p in group), "Unexpected staged path")
        require(sum(pq.read_metadata(p).num_rows for p in prepared) == N, "Invalid Parquet count")
        print(f"Checking IDs and coordinates for {N:,} candidates", flush=True)
        expected = source_coordinates(paths, N)
        cache = raw.is_dir() and next(raw.iterdir(), None) is not None
        print("Nonempty inventory/raw cache:", cache, flush=True)
        ARCHIVE.parent.mkdir(exist_ok=True)
        stage = ARCHIVE.with_name(f".{ARCHIVE.name}-{uuid.uuid4().hex}")
        stage.mkdir()
        for name in (
            "mosaics.json",
            "selection.json",
            "census.json",
            "summary.json",
            "hats-summary.json",
            "counts.csv",
            "tracking.txt",
            "parents.npy",
        ):
            if (root / name).is_file():
                shutil.copy2(root / name, stage / name)
        if (RUN / "inventory/mosaics.json").is_file():
            shutil.copy2(RUN / "inventory/mosaics.json", stage / "inventory-mosaics.json")
        move(source, DEST)
        try:
            print("Checking published HATS collection and LSDB read", flush=True)
            verified = validate(root, expected, info, collection=DEST)
            require(
                verified["validated"] is True and verified["candidates"] == N, "Validation failed"
            )
            verified["raw_cache_moved"] = cache
            (stage / "publication.json").write_text(json.dumps(verified, indent=2))
            if cache:
                move(raw, stage / "raw")
            move(stage, ARCHIVE)
        except BaseException:
            if (stage / "raw").is_dir():
                move(stage / "raw", raw)
            move(DEST, source)
            raise
        print("Published and validated", verified, flush=True)
        if clean:
            # Remove only the two enumerated input sets. Preserve all other files.
            for path in prepared + paths:
                path.unlink()
            print("Removed 1050 staged Parquet files and 1050 HDF5 files.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean", action="store_true", help="Delete staging files after validation"
    )
    publish(parser.parse_args().clean)
