from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ztf_dr24 import build as ztf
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


def test_cut_uses_delivered_epochs_when_published_counts_disagree(tmp_path):
    for folder in ("prepared", "receipts"):
        (tmp_path / folder).mkdir()
    batch = input_batch([curve(30), curve(29)])
    i = batch.schema.get_field_index("nepochs")
    batch = batch.set_column(i, batch.schema.field(i), pa.array([29, 32], type=pa.int64()))
    source = tmp_path / "input.parquet"
    pq.write_table(pa.Table.from_batches([batch]), source)

    prepare_file(tmp_path, 0, source, fingerprint(source), {"quality": "clean", "min_points": 30}, batch_rows=1)
    output, receipt = paths_for(tmp_path, 0)
    kept = pq.read_table(output)
    assert kept["objectid"].to_pylist() == [100]
    assert kept["n_epochs_raw"].to_pylist() == [29]
    assert kept["n_epochs"].to_pylist() == [30]
    stats = ztf.read_json(receipt)
    assert stats["input_epochs"] == 59
    assert stats["input_epochs_reported"] == 61
    assert stats["input_curves_with_count_mismatch"] == 2


def write_primary_metadata(primary, table):
    dataset = primary / "dataset"
    dataset.mkdir(parents=True)
    footers = []
    pq.write_table(table, dataset / "part.parquet", row_group_size=1, metadata_collector=footers)
    pq.write_metadata(table.schema, dataset / "_metadata", metadata_collector=footers)


def test_validate_primary_checks_point_cut_and_epoch_count(tmp_path):
    data = prepare_batch(input_batch([curve(30), curve(31)]), "clean", 30)
    write_primary_metadata(tmp_path, pa.Table.from_batches([data]))
    totals = {"output_rows": 2, "output_epochs": 61}
    ztf.verify_primary(tmp_path, totals, 30)
    with pytest.raises(ValueError, match="verify the 31-point cut"):
        ztf.verify_primary(tmp_path, totals, 31)
    with pytest.raises(ValueError, match="epoch count differs"):
        ztf.verify_primary(tmp_path, {**totals, "output_epochs": 62}, 30)


def test_full_build_publishes_only_after_validation(tmp_path, monkeypatch):
    writer = pytest.importorskip("mmu.hats_import")
    run = tmp_path / "run"
    for folder in ("prepared", "receipts"):
        (run / folder).mkdir(parents=True)
    destination = tmp_path / "mmu"
    destination.mkdir()
    collection = destination / ztf.CATALOG

    source = tmp_path / "input.parquet"
    pq.write_table(pa.Table.from_batches([input_batch([curve(31), curve(28)])]), source)
    settings = {"quality": "clean", "min_points": 30, "limit": None}
    ztf.write_json(run / "plan.json", {"settings": settings, "files": [{}], "total_rows": 2})
    prepare_file(run, 0, source, fingerprint(source), settings, batch_rows=1)
    prepared, receipt = paths_for(run, 0)
    legacy = ztf.read_json(receipt)
    del legacy["input_epochs_reported"], legacy["input_curves_with_count_mismatch"]
    ztf.write_json(receipt, legacy)
    args = SimpleNamespace(run=run, publish_to=destination, workers=1, debug=True)

    def fake_ingest(shards, output, name, **kwargs):
        stage = output / name
        primary = stage / name
        checkpoint = output / "_hats_ingest_scratch" / f"hats_import_{name}" / ".mmu_hats_owned.json"
        resumes.append(kwargs["resume"])
        if not kwargs["resume"]:
            write_primary_metadata(primary, pq.read_table(prepared))
            (stage / "collection.properties").write_text("collection", encoding="utf-8")
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
        return str(primary)

    resumes = []
    monkeypatch.setattr(writer, "write_hats_from_parquet_dir", fake_ingest)
    monkeypatch.setattr(writer, "cleanup_hats_ingest_workspace", lambda *args: None)

    def fail_validation(*args):
        raise ValueError("simulated LSDB failure")

    monkeypatch.setattr(ztf, "verify_lsdb", fail_validation)
    with pytest.raises(ValueError, match="simulated LSDB failure"):
        ztf.build(args)
    assert not collection.exists()

    monkeypatch.setattr(ztf, "verify_lsdb", lambda *args: None)
    # The native writer resumes from its retained workspace and reuses the staged Parquet.
    ztf.build(args)
    report_path = collection / ztf.BUILD_REPORT
    report = ztf.read_json(report_path)
    assert report["output_rows"] == 1
    assert report["input_epochs_reported"] == report["input_epochs"]
    assert report["input_curves_with_count_mismatch"] == 0
    assert not (run / "hats" / ztf.CATALOG).exists()
    del report["input_epochs_reported"], report["input_curves_with_count_mismatch"]
    ztf.write_json(report_path, report)
    ztf.build(args)
    assert resumes == [False, True]
