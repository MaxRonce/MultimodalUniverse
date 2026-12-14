"""Sparse row counts and bounded file-task submission for hats-import 0.9."""

import os
import tempfile
from collections import Counter
from pathlib import Path
from queue import SimpleQueue
from time import monotonic

import numpy as np
from hats.pixel_math.sparse_histogram import SparseHistogram
from hats_import.catalog import map_reduce
from hats_import.catalog.resume_plan import ResumePlan
from hats_import.margin_cache import margin_cache_map_reduce as margin


_STAGES = {
    map_reduce.map_to_pixels: "Catalog mapping",
    map_reduce.split_pixels: "Catalog splitting",
    map_reduce.reduce_pixel_shards: "Catalog reducing",
    margin.map_pixel_shards: "Margin mapping",
    margin.reduce_margin_shards: "Margin reducing",
}


def _map_sparse(
    input_file,
    pickled_reader_file,
    resume_path,
    mapping_key,
    highest_order,
    ra_column,
    dec_column,
    use_healpix_29=False,
    threshold_mode="row_count",
):
    """Write the native checkpoint using storage proportional to occupied pixels."""
    if threshold_mode != "row_count" or use_healpix_29:
        raise ValueError(
            "Sparse mapping requires row-count thresholds and RA/Dec inputs."
        )

    counts = Counter()
    rows = 0
    for _, data, pixels in map_reduce._iterate_input_file(
        input_file,
        pickled_reader_file,
        highest_order,
        ra_column,
        dec_column,
        read_columns=[ra_column, dec_column],
    ):
        indexes, frequencies = np.unique(pixels, return_counts=True)
        counts.update(dict(zip(indexes, frequencies)))
        rows += len(data)

    indexes = np.array(sorted(counts), dtype=np.int64)
    frequencies = np.array([counts[index] for index in indexes], dtype=np.int64)
    if int(frequencies.sum()) != rows:
        raise ValueError(f"Sparse mapper changed the row count for {input_file}.")

    target = Path(str(ResumePlan.partial_histogram_file(resume_path, mapping_key)))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, suffix=".npz.part", delete=False
        ) as out:
            temporary = Path(out.name)
            np.savez(out, indexes=indexes, counts=frequencies, order=highest_order)
        saved = SparseHistogram.from_file(str(temporary))
        if (
            int(saved.order) != highest_order
            or not np.array_equal(saved.indexes, indexes)
            or not np.array_equal(saved.counts, frequencies)
        ):
            raise RuntimeError(f"Invalid mapping checkpoint for {input_file}: {target}")
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return str(target), highest_order, rows


class SparseMappingClient:
    """Bound outstanding work while returning real futures to the HATS runner.

    The runner submits an entire stage before it starts waiting. Drain in
    completion order so a dense pixel cannot hold up the other workers.
    """

    def __init__(self, client, max_in_flight=16):
        self.client = client
        if max_in_flight < 1:
            raise ValueError("max_in_flight must be positive")
        self.pending = set()
        self.ready = SimpleQueue()
        self.stage = None
        self.max_in_flight = max_in_flight
        self.verified_storage = False

    def __getattr__(self, name):
        return getattr(self.client, name)

    def submit(self, func, *args, **kwargs):
        stage = _STAGES.get(func)
        if stage != self.stage:
            self.finish()
            self.stage = stage
            self.completed = 0
            self.started = self.last_log = monotonic()
        if stage is None:
            return self.client.submit(func, *args, **kwargs)

        if len(self.pending) >= self.max_in_flight:
            self._consume()
        task = _map_sparse if func is map_reduce.map_to_pixels else func
        kwargs["pure"] = False
        future = self.client.submit(task, *args, **kwargs)
        if task is _map_sparse and not self.verified_storage:
            path, order, rows = future.result()
            saved = SparseHistogram.from_file(path)
            if int(saved.order) != order or int(saved.counts.sum()) != rows:
                raise RuntimeError(
                    f"Mapping checkpoint differs between worker and client: {path}"
                )
            self.verified_storage = True
            self.completed += 1
        else:
            self.pending.add(future)
            future.add_done_callback(self.ready.put)
        return future

    def _consume(self):
        future = self.ready.get()
        self.pending.remove(future)
        # Native hats-import checks only 'error', so propagate cancellations too.
        if future.status != "finished":
            future.result()
        self.completed += 1
        now = monotonic()
        if self.completed == 1 or now - self.last_log >= 30:
            rate = self.completed / max(now - self.started, 0.001)
            print(f"{self.stage}: {self.completed:,} completed this run ({rate:.2f}/s)", flush=True)
            self.last_log = now

    def finish(self):
        while self.pending:
            self._consume()

    def cancel_pending(self):
        if self.pending:
            self.client.cancel(list(self.pending))
            self.pending.clear()
