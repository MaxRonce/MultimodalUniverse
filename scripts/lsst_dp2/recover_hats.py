"""Resume a verified DP2 snapshot with bounded hats-import 0.9.0 scheduling."""

import argparse
import json
import pickle
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
from distributed import as_completed
from filelock import FileLock
from hats_import import CollectionArguments
from hats_import.catalog.file_readers import ParquetPyarrowReader
from hats_import.pipeline import pipeline_with_client
from hats_import.pipeline_resume_plan import PipelineResumePlan

from mmu import hats_import as writer
from scripts.lsst_dp2 import offline_cutouts as offline
from scripts.lsst_dp2.common import sha256_file

HIGHEST_ORDER = 11


class _MappedAlignment:
    """Keep the importer's pickle interface but share read-only pages across workers."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return np.load, (self.path, "r")


def mapped_alignment(path):
    # Only use the private checkpoint produced by this run of hats-import.
    path = Path(path)
    array = path.with_suffix(".npy")
    pointer = path.with_suffix(".mmap.pickle")
    with path.open("rb") as stream:
        np.save(array, pickle.load(stream), allow_pickle=False)
    with pointer.open("wb") as stream:
        pickle.dump(_MappedAlignment(array), stream)
    return str(pointer)


class Window:
    """HATS tasks write to disk. Retain only the live futures until each stage barrier."""

    def __init__(self, client, limit, timeout):
        if limit < 1 or timeout <= 0:
            raise ValueError("Invalid in-flight limit or timeout")
        self.client = client
        self.limit = limit
        self.timeout = timeout
        self.pending = as_completed()
        self.sent = self.done = 0
        self.stage = None
        self.alignment = None

    def submit(self, func, **kwargs):
        if self.stage is None:
            self.stage = func.__name__
            self.last = self.logged = time.monotonic()
            print(f"[window] starting {self.stage}, limit={self.limit}", flush=True)
        if self.stage != func.__name__:
            raise RuntimeError("HATS changed stage before barrier")
        if self.sent - self.done >= self.limit:
            self.drain()
        if self.stage == "split_pixels":
            if self.alignment is None:
                self.alignment = mapped_alignment(kwargs["alignment_file"])
            kwargs["alignment_file"] = self.alignment
        self.pending.add(self.client.submit(func, **kwargs))
        self.sent += 1
        # The importer collects one token per input and passes them to finish.
        return self.sent

    def drain(self):
        while not (batch := self.pending.next_batch(block=False)):
            now = time.monotonic()
            if now - self.last >= self.timeout:
                raise TimeoutError(f"{self.stage}: no completion for {self.timeout}s")
            if now - self.logged >= 60:
                self.progress(now)
            time.sleep(0.05)
        for future in batch:
            try:
                future.result(timeout=120)
            finally:
                future.release()
            self.done += 1
        self.last = time.monotonic()
        if self.last - self.logged >= 60 or self.done == len(batch):
            self.progress(self.last)

    def progress(self, now):
        print(
            f"[window] {self.stage} completed={self.done} submitted={self.sent} "
            f"idle={int(now - self.last)}s",
            flush=True,
        )
        self.logged = now

    def finish(self, futures, stage_name, fail_fast=False):
        if len(futures) != self.sent or any(
            i != token for i, token in enumerate(futures, 1)
        ):
            raise RuntimeError("Unexpected HATS stage tokens")
        while self.done < self.sent:
            self.drain()
        print(f"[window] {stage_name} complete: {self.done}", flush=True)
        self.stage = None
        self.sent = self.done = 0


def ingest(
    parquet_dir,
    *,
    output_path,
    catalog_name,
    pixel_threshold,
    chunksize,
    n_workers,
    client,
    root,
    expected,
    limit,
    timeout,
):
    catalog = Path(output_path) / catalog_name / catalog_name
    ready = root / "ingested.json"
    if ready.exists():
        if (
            json.loads(ready.read_text()) != {"catalog": str(catalog), "rows": expected}
            or not (catalog / "hats.properties").is_file()
        ):
            raise ValueError("Inconsistent ingestion receipt")
        print("[recovery] completed ingestion; retrying readback", flush=True)
        return str(catalog)
    files = sorted(str(p) for p in Path(parquet_dir).glob("*.parquet"))
    if not files:
        raise ValueError("Empty input")
    print(
        f"[recovery] {len(files)} files, {expected} objects, {n_workers} workers",
        flush=True,
    )
    args = (
        CollectionArguments(
            output_artifact_name=catalog_name,
            output_path=output_path,
            tmp_dir=str(root / "checkpoints"),
            resume=True,
        )
        .catalog(
            input_file_list=files,
            file_reader=ParquetPyarrowReader(chunksize=chunksize),
            ra_column="ra",
            dec_column="dec",
            pixel_threshold=pixel_threshold,
            highest_healpix_order=HIGHEST_ORDER,
            lowest_healpix_order=4,
            expected_total_rows=expected,
        )
        .add_margin(margin_threshold=10.0, is_default=True)
    )
    window = Window(client, limit, timeout)
    # 0.9.0 builds eager lists and only uses them in this barrier. Keep the
    # native marker checks, histogram, alignment, reduction and margin code.
    with patch.object(PipelineResumePlan, "wait_for_futures", window.finish):
        pipeline_with_client(args, window)
    if window.sent:
        raise RuntimeError("Unfinished HATS stage")
    offline._write_json(ready, {"catalog": str(catalog), "rows": expected})
    return str(catalog)


def recover(source, workers=32, limit=128, timeout=1800):
    if version("hats-import") != "0.9.0":
        raise RuntimeError("This adapter requires hats-import 0.9.0")
    source = source.resolve(strict=True)
    root = source / "recovery_v1"
    if root.is_symlink():
        raise ValueError("Refusing symlinked recovery directory")
    with FileLock(str(source / ".gather.lock"), timeout=0):
        plan = offline.load_plan(source)
        signature = {
            "plan": sha256_file(source / "inputs/plan.json"),
            "order": HIGHEST_ORDER,
            "threshold": 512,
            "source": str(source),
        }
        marker = root / "snapshot.json"
        if not root.exists():
            root.mkdir()
            offline._write_json(marker, signature)
        if json.loads(marker.read_text()) != signature:
            raise ValueError("Recovery snapshot mismatch")
        for name in ("inputs", "shards"):
            path = root / name
            target = (source / name).resolve(strict=True)
            if not path.is_symlink():
                path.symlink_to(target, target_is_directory=True)
            if path.resolve(strict=True) != target:
                raise ValueError(f"Wrong snapshot link: {path}")
        for name in ("hats", "checkpoints", "ingest_input"):
            if (root / name).is_symlink():
                raise ValueError(f"Unsafe recovery path: {name}")
        # Keep the frozen extraction code and its full checksum/readback checks.
        bounded = partial(
            ingest, root=root, expected=plan["objects"], limit=limit, timeout=timeout
        )
        with patch.object(writer, "write_hats_from_parquet_dir", bounded):
            return offline.gather(root, workers=workers, pixel_threshold=512)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    recover(args.source, args.workers, args.limit, args.timeout)
