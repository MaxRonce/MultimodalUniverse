"""Read Gaia photometric transits as packed Arrow batches."""

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass(frozen=True)
class LightCurveBatch:
    """The transits for source i occupy offsets[i]:offsets[i+1]."""

    sources: pa.RecordBatch
    offsets: np.ndarray
    transits: pa.RecordBatch

    def curve(self, index):
        """Return the Arrow transit records for one source."""
        if not 0 <= index < self.sources.num_rows:
            raise IndexError(index)
        start, end = self.offsets[index:index + 2]
        return self.transits.slice(int(start), int(end - start))


def pack_lightcurve_batch(batch):
    """Expose the aligned lists as flat Arrow columns and source offsets."""
    curves = batch["lightcurve"]
    if curves.null_count:
        raise ValueError("A source row must contain a lightcurve")
    counts = batch["n_transits"]
    if counts.null_count or np.any(counts.to_numpy() <= 0):
        raise ValueError("A source row must have a positive transit count")
    offsets = np.concatenate(([0], np.cumsum(counts.to_numpy(), dtype=np.int64)))
    columns = []
    fields = []
    for field in curves.type:
        series = curves.field(field.name)
        boundaries = series.offsets.to_numpy()
        start = int(boundaries[0])
        if series.null_count or not np.array_equal(boundaries - start, offsets):
            raise ValueError(f"Transit offsets differ for {field.name}")
        columns.append(series.values.slice(start, int(offsets[-1])))
        fields.append(pa.field(field.name, field.type.value_type, metadata=field.metadata))
    sources = batch.select([name for name in batch.schema.names if name != "lightcurve"])
    return LightCurveBatch(sources, offsets, pa.RecordBatch.from_arrays(columns, schema=pa.schema(fields)))


def iter_lightcurve_batches(parquet_path, *, batch_size=4096):
    """Stream one primary HATS partition as packed, variable-length curves."""
    with pq.ParquetFile(parquet_path) as parquet:
        for batch in parquet.iter_batches(batch_size=batch_size):
            yield pack_lightcurve_batch(batch)
