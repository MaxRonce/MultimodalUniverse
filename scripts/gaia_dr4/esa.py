"""Prepare Gaia DR4 XP, positions and optional AION scalars from ESA VOParquet."""

import argparse
import hashlib
import io
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import urllib3
from filelock import FileLock

from scripts.gaia_dr4.build import (
    AION_QUALITY_FIELDS,
    AION_SCALAR_SCHEMA,
    BATCH_ROWS,
    INDEX_SHIFT,
    POSITION_COLUMNS,
    XP_INPUT_COLUMNS,
    atomic_json,
    esa_region_input,
    positive,
    prepare_xp_batches,
    publish_shards,
    read_report,
)

CDN = "https://cdn.gea.esac.esa.int/Gaia/gdr4/"
PRODUCTS = {
    "positions": "All-source/AllSourceAstrometry",
    "xp": "Spectroscopy/XpContinuousMeanSpectrum",
    "photometry": "All-source/AllSourcePhotometry",
    "xp_summary": "Spectroscopy/XpSummary",
    "epoch_photometry": "Photometry/EpochPhotometry",
}
AION_FIELDS = {"positions": [AION_SCALAR_SCHEMA[0]], "photometry": list(AION_SCALAR_SCHEMA)[1:]}
PARQUET_PATH = re.compile(
    r"data/region=([0-9AB][0-3]{2,6})/sector_[0-9]+/[A-Za-z0-9_]+\.parquet"
)


class ParquetObject(NamedTuple):
    path: str
    size: int


@dataclass
class Transfer:
    bytes: int = 0
    requests: int = 0
    files: int = 0


class RangeFile(io.RawIOBase):
    def __init__(self, http, url, size, transfer):
        self.http = http
        self.url = url
        self.size = size
        self.transfer = transfer
        self.position = 0
        self.etag = None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        position = start[whence] + offset
        if position < 0:
            raise ValueError(f"Negative seek in {self.url}")
        self.position = position
        return position

    def read(self, length=-1):
        remaining = max(0, self.size - self.position)
        length = remaining if length < 0 else min(length, remaining)
        if length == 0:
            return b""
        end = self.position + length - 1
        headers = {
            "Range": f"bytes={self.position}-{end}",
            "Accept-Encoding": "identity",
        }
        expected = f"bytes {self.position}-{end}/{self.size}"
        # urllib3 retries connection and status failures. Retry a broken body
        # separately because exact headers must be checked before reading it.
        for attempt in range(3):
            response = self.http.request(
                "GET", self.url, headers=headers, preload_content=False, redirect=False
            )
            try:
                etag = response.headers.get("ETag")
                content_range = response.headers.get("Content-Range")
                if response.status != 206 or content_range != expected:
                    raise ValueError(
                        f"Invalid HTTP range for {self.url}: {response.status}, {content_range}"
                    )
                if self.etag is not None and etag != self.etag:
                    raise ValueError(f"Source changed while reading {self.url}")
                self.etag = etag
                data = response.read(length)
                if len(data) != length:
                    raise urllib3.exceptions.ProtocolError(f"Short HTTP range for {self.url}")
                self.position += length
                self.transfer.bytes += length
                self.transfer.requests += 1
                return data
            except urllib3.exceptions.HTTPError:
                if attempt == 2:
                    raise
            finally:
                response.close()
                response.release_conn()
            time.sleep(2**attempt)


def inventory(sizes, checksums):
    groups = defaultdict(list)
    paths = set()
    md5 = {}
    for line in checksums.decode("ascii").splitlines():
        digest, raw_path = line.split()
        path = raw_path.removeprefix("./")
        if path in md5 or not re.fullmatch(r"[a-fA-F0-9]{32}", digest):
            raise ValueError(f"Invalid checksum entry: {line}")
        md5[path] = digest
    for line in sizes.decode("ascii").splitlines():
        raw_path, size = line.split()
        path = raw_path.removeprefix("./")
        match = PARQUET_PATH.fullmatch(path)
        if match is None or path not in md5 or path in paths or int(size) < 1:
            raise ValueError(f"Invalid size entry: {line}")
        paths.add(path)
        groups[match[1]].append(ParquetObject(path, int(size)))
    if not groups or paths != md5.keys():
        raise ValueError("ESA size and checksum inventories list different Parquet files")
    return {region: sorted(objects) for region, objects in groups.items()}


def load_inventories(root, http, labels=("positions", "xp")):
    directory = root / "manifests" / "esa"
    directory.mkdir(parents=True, exist_ok=True)
    inventories = {}
    documents = {}
    with FileLock(directory / "download.lock", timeout=900):
        for label in labels:
            product = PRODUCTS[label]
            contents = []
            for name in ("_data_file_sizes.txt", "_MD5SUM.txt"):
                relative = f"{product}/{name}"
                target = directory / relative
                if not target.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    url = CDN + relative
                    print(f"Fetching inventory {url}", flush=True)
                    response = http.request("GET", url, redirect=False)
                    if response.status != 200:
                        raise ValueError(
                            f"Cannot read ESA inventory {url}: HTTP {response.status}"
                        )
                    temporary = target.with_suffix(".part")
                    temporary.write_bytes(response.data)
                    temporary.replace(target)
                data = target.read_bytes()
                contents.append(data)
                documents[relative] = hashlib.sha256(data).hexdigest()
            inventories[label] = inventory(*contents)
    return inventories, documents


def remote_batches(http, product, objects, columns, region, transfer):
    pixel = int(region[0], 16) * 4 ** (len(region) - 1) + int(region[1:], 4)
    shift = 59 - 2 * (len(region) - 1)
    for obj in objects:
        transfer.files += 1
        url = f"{CDN}{PRODUCTS[product]}/{obj.path}"
        with RangeFile(http, url, obj.size, transfer) as stream:
            parquet = pq.ParquetFile(stream, pre_buffer=False)
            for batch in parquet.iter_batches(
                columns=columns, batch_size=BATCH_ROWS, use_threads=False
            ):
                ids = batch["source_id"]
                if ids.null_count or np.any(ids.to_numpy() >> shift != pixel):
                    raise ValueError(f"Unexpected source_id outside ESA region {region}: {url}")
                yield batch


def position_lookup(batches):
    table = pa.Table.from_batches(batches)
    ids, ra, dec = [table[column].to_numpy() for column in POSITION_COLUMNS]
    order = np.argsort(ids)
    ids, ra, dec = ids[order], ra[order], dec[order]
    if not len(ids) or np.any(ids[1:] == ids[:-1]):
        raise ValueError("ESA region has empty or duplicate astrometric source IDs")

    def lookup(pixel):
        start, end = np.searchsorted(ids, [pixel << INDEX_SHIFT, (pixel + 1) << INDEX_SHIFT])
        return ids[start:end], ra[start:end], dec[start:end]

    return lookup, len(ids)


def scalar_lookup(batches, fields):
    table = pa.Table.from_batches(batches)
    ids = table["source_id"].to_numpy()
    order = np.argsort(ids)
    ids = ids[order]
    if not len(ids) or np.any(ids[1:] == ids[:-1]):
        raise ValueError("ESA scalar region has empty or duplicate source IDs")
    values = [pc.cast(table[field.name], field.type, safe=True).combine_chunks().take(order) for field in fields]

    def lookup(source_ids):
        offsets = np.searchsorted(ids, source_ids).clip(max=len(ids) - 1)
        missing = ids[offsets] != source_ids
        indices = pa.array(offsets, mask=missing)
        return [array.take(indices) for array in values], int(missing.sum())

    return lookup


def enrich_region(source, run, region, inventories, upstream_plan, plan, http, fields_by_product):
    original = source / "prepared" / region
    previous = read_report(original)
    if previous["input"] != esa_region_input(upstream_plan, region):
        raise ValueError(f"XP region has different inputs: {original}")
    if previous["rows"] != previous["xp_rows"]:
        raise ValueError(f"XP region has positional exclusions: {original}")

    def build(stage):
        started = time.perf_counter()
        transfer = Transfer()
        lookups = {}
        for label, fields in fields_by_product.items():
            columns = ["source_id", *(field.name for field in fields)]
            batches = remote_batches(
                http, label, inventories[label][region], columns, region, transfer
            )
            with closing(batches):
                lookups[label] = scalar_lookup(batches, fields)

        rows = 0
        additional = [field for fields in fields_by_product.values() for field in fields]
        nulls = dict.fromkeys([field.name for field in additional], 0)
        unmatched = dict.fromkeys(fields_by_product, 0)
        for path in sorted(original.glob("data/*/*.parquet")):
            target = stage / path.relative_to(original)
            target.parent.mkdir(parents=True, exist_ok=True)
            with pq.ParquetFile(path) as parquet:
                original_schema = parquet.schema_arrow
                schema = pa.schema([*original_schema, *additional], original_schema.metadata)
                with pq.ParquetWriter(
                    target, schema, compression="zstd", compression_level=3
                ) as writer:
                    for batch in parquet.iter_batches(batch_size=BATCH_ROWS, use_threads=False):
                        ids = batch["source_id"].to_numpy()
                        scalars = []
                        for label, lookup in lookups.items():
                            values, missing = lookup(ids)
                            unmatched[label] += missing
                            scalars.extend(values)
                        for array, field in zip(scalars, additional, strict=True):
                            nulls[field.name] += array.null_count
                        extended = pa.RecordBatch.from_arrays([*batch.columns, *scalars], schema=schema)
                        writer.write_batch(extended)
                        rows += batch.num_rows
        if rows != previous["rows"]:
            raise ValueError(f"Region {region}: enriched {rows:,} rows, expected {previous['rows']:,}")
        for label, count in previous.get("scalar_unmatched_ids", {}).items():
            if label in unmatched and unmatched[label] != count:
                raise ValueError(f"Region {region}: source coverage changed in {PRODUCTS[label]}")
        elapsed = time.perf_counter() - started
        print(f"Region {region}: joined {rows:,} XP rows in {elapsed:.1f} s", flush=True)
        return {
            "rows": rows,
            "xp_rows": previous["xp_rows"],
            "lengths": previous["lengths"],
            "scalar_nulls": {**previous.get("scalar_nulls", {}), **nulls},
            "scalar_unmatched_ids": unmatched,
            "http_bytes": transfer.bytes,
            "http_ranges": transfer.requests,
            "source_files_read": transfer.files,
        }

    return publish_shards(run / "prepared" / region, esa_region_input(plan, region), build)


def prepare_region(run, region, inventories, plan, http):
    started = time.perf_counter()

    def build(stage):
        transfer = Transfer()
        batches = remote_batches(
            http, "positions", inventories["positions"][region], POSITION_COLUMNS, region, transfer
        )
        lookup, position_rows = position_lookup(batches)
        batches = remote_batches(
            http, "xp", inventories["xp"][region], XP_INPUT_COLUMNS, region, transfer
        )
        with closing(batches):
            report = prepare_xp_batches(stage, batches, lookup, plan["max_rows"])
        elapsed = time.perf_counter() - started
        print(
            f"Region {region}: {report['rows']:,}/{report['xp_rows']:,} XP rows, "
            f"{transfer.bytes:,} bytes in {elapsed:.1f} s "
            f"({transfer.bytes / (1024**2 * elapsed):.1f} MiB/s)",
            flush=True,
        )
        return {
            **report,
            "position_rows": position_rows,
            "http_bytes": transfer.bytes,
            "http_ranges": transfer.requests,
            "source_files_read": transfer.files,
        }

    return publish_shards(run / "prepared" / region, esa_region_input(plan, region), build)


def http_pool(workers):
    retries = urllib3.Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
    )
    return urllib3.PoolManager(
        maxsize=workers,
        block=True,
        retries=retries,
        timeout=urllib3.Timeout(connect=10, read=90),
        headers={"User-Agent": "MultimodalUniverse-Gaia-DR4/1.0"},
    )


def prepare(root, mode, workers, shards, shard, max_rows, *, aion_scalars=False, aion_quality=False):
    with http_pool(workers) as http:
        labels = ["positions", "xp"]
        if aion_scalars or aion_quality:
            labels.append("photometry")
        if aion_quality:
            labels.append("xp_summary")
        inventories, documents = load_inventories(root, http, labels)
        regions = sorted(inventories["xp"]) if mode == "full" else ["000"]
        if set(regions) - inventories["positions"].keys():
            raise ValueError("ESA astrometry inventory is missing an XP region")
        plan = {
            "source": CDN,
            "mode": mode,
            "manifests": documents,
            "regions": regions,
            "max_rows": max_rows,
        }
        run = root / "work" / "esa" / mode
        if aion_scalars or aion_quality:
            if aion_quality:
                source = run.with_name(f"{mode}-aion")
                run = run.with_name(f"{mode}-aion-quality")
                products = AION_QUALITY_FIELDS
                new_product = "xp_summary"
                parent_columns = AION_SCALAR_SCHEMA.names
                parent_digest_key = "aion_plan_sha256"
            else:
                source = run
                run = run.with_name(f"{mode}-aion")
                products = AION_FIELDS
                new_product = "photometry"
                parent_columns = []
                parent_digest_key = "xp_plan_sha256"
            plan_bytes = (source / "esa-plan.json").read_bytes()
            upstream_plan = json.loads(plan_bytes)
            prefix = PRODUCTS[new_product] + "/"
            inherited = {
                path: digest for path, digest in documents.items() if not path.startswith(prefix)
            }
            expected = {**plan, "manifests": inherited}
            if (any(upstream_plan.get(key) != value for key, value in expected.items())
                    or upstream_plan.get("aion_scalar_columns", []) != parent_columns):
                raise ValueError(f"Existing ESA preparation has different inputs: {source}")
            for label in products:
                if set(regions) - inventories[label].keys():
                    raise ValueError(f"ESA inventory {PRODUCTS[label]} is missing an XP region")
            plan[parent_digest_key] = hashlib.sha256(plan_bytes).hexdigest()
            plan["aion_scalar_columns"] = [
                *parent_columns, *(field.name for fields in products.values() for field in fields)
            ]
            if aion_quality:
                plan["projected_columns"] = {
                    PRODUCTS[label]: ["source_id", *(field.name for field in fields)]
                    for label, fields in products.items()
                }

            def prepare_one(region):
                return enrich_region(source, run, region, inventories, upstream_plan, plan, http, products)

        else:

            def prepare_one(region):
                return prepare_region(run, region, inventories, plan, http)

        run.mkdir(parents=True, exist_ok=True)
        plan_path = run / "esa-plan.json"
        with FileLock(run / "plan.lock", timeout=120):
            if not plan_path.exists():
                atomic_json(plan_path, plan)
            elif json.loads(plan_path.read_text(encoding="utf-8")) != plan:
                raise ValueError(f"ESA plan has different inputs: {plan_path}")
        ordered = sorted(
            regions, key=lambda region: -sum(obj.size for obj in inventories["xp"][region])
        )
        assigned = ordered[shard::shards]
        print(
            f"Preparing {len(assigned):,} of {len(regions):,} ESA regions "
            f"(shard {shard + 1}/{shards}, {workers} workers)",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(prepare_one, assigned):
                pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("pilot", "full"))
    parser.add_argument("--workers", type=positive)
    parser.add_argument("--shards", type=positive, default=1)
    parser.add_argument(
        "--shard", type=int, default=os.environ.get("SLURM_ARRAY_TASK_ID", "0")
    )
    parser.add_argument("--max-rows", type=positive)
    enrichment = parser.add_mutually_exclusive_group()
    enrichment.add_argument("--aion-scalars", action="store_true", help="Enrich existing XP shards")
    enrichment.add_argument("--aion-quality", action="store_true", help="Enrich existing AION shards")
    args = parser.parse_args(argv)
    if not 0 <= args.shard < args.shards:
        parser.error("--shard must be between 0 and --shards minus one")
    workers = args.workers or (1 if args.mode == "pilot" else 4)
    if args.mode == "pilot" and (args.shards != 1 or workers != 1):
        parser.error("the pilot uses one shard and one worker")
    if args.mode == "full" and args.max_rows is not None:
        parser.error("--max-rows is only available in pilot mode")
    limit = (args.max_rows or 50_000) if args.mode == "pilot" else None
    prepare(
        args.root, args.mode, workers, args.shards, args.shard, limit,
        aion_scalars=args.aion_scalars, aion_quality=args.aion_quality,
    )


if __name__ == "__main__":
    main()
