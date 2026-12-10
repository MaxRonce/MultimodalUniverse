import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ztf_dr24.build import INPUT_COLUMNS, SCHEMA, fingerprint, paths_for, prepare_batch, prepare_file


def input_batch(curves):
    arrays = [
        [100 + i for i in range(len(curves))],
        [1] * len(curves),
        [321] * len(curves),
        [0] * len(curves),
        [10.0] * len(curves),
        [20.0] * len(curves),
        [len(curve["hmjd"]) for curve in curves],
        curves,
    ]
    types = [pa.int64(), pa.int8(), pa.int16(), pa.int8(), pa.float32(), pa.float32(), pa.int64(),
             SCHEMA.field("lightcurve").type]
    return pa.RecordBatch.from_arrays(
        [pa.array(data, type=dtype) for data, dtype in zip(arrays, types, strict=True)], names=INPUT_COLUMNS,
    )


def curve(n):
    return {
        "hmjd": list(range(60000, 60000 + n)), "mag": [19.25] * n, "magerr": [0.125] * n,
        "clrcoeff": [0.03125] * n, "catflags": [0] * n,
    }


def test_quality_filter_keeps_epoch_fields_aligned_for_sliced_input():
    affected = curve(7)
    affected["catflags"] = [0, 1, 32769, 0, 0, None, 0]
    affected["mag"][3] = None
    affected["magerr"][4] = -1
    affected["clrcoeff"] = list(range(7))
    sliced = input_batch([curve(2), affected, curve(1)]).slice(1, 1)

    raw = prepare_batch(sliced, "all", 0)
    assert raw["lightcurve"].equals(sliced["lightcurve"])
    assert raw["n_epochs"].to_pylist() == [7]
    for mode, keep in [("clean", [0, 6]), ("usable", [0, 1, 6])]:
        filtered = prepare_batch(sliced, mode, 0)
        assert filtered["objectid"].to_pylist() == [101]
        assert filtered["n_epochs_raw"].to_pylist() == [7]
        assert filtered["n_epochs"].to_pylist() == [len(keep)]
        assert filtered["lightcurve"].to_pylist() == [
            {name: [values[i] for i in keep] for name, values in affected.items()}
        ]


def test_threshold_applies_after_quality_filter():
    long = curve(31)
    short = curve(30)
    long["catflags"][3] = 1
    short["mag"][0] = float("inf")
    result = prepare_batch(input_batch([long, short]), "clean", 30)
    assert result["objectid"].to_pylist() == [100]
    assert result["n_epochs"].to_pylist() == [30]


def test_shards_are_resumable_and_empty_results_are_recorded(tmp_path):
    for folder in ("prepared", "receipts"):
        (tmp_path / folder).mkdir()
    source = tmp_path / "input.parquet"
    pq.write_table(pa.Table.from_batches([input_batch([curve(30), curve(28)])]), source)
    identity = fingerprint(source)

    for i, cut in enumerate((30, 31)):
        settings = {"quality": "clean", "min_points": cut}
        prepare_file(tmp_path, i, source, identity, settings, batch_rows=1)
        output, receipt = paths_for(tmp_path, i)
        assert output.exists() == (cut == 30)
        before = fingerprint(receipt)
        prepare_file(tmp_path, i, source, identity, settings, batch_rows=1)
        assert fingerprint(receipt) == before

    output, _ = paths_for(tmp_path, 0)
    output.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Prepared shard changed"):
        prepare_file(tmp_path, 0, source, identity, {"quality": "clean", "min_points": 30}, batch_rows=1)
