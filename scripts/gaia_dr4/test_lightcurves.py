import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mmu.gaia_lightcurves import pack_lightcurve_batch
from scripts.gaia_dr4 import lightcurves as lc
from scripts.gaia_dr4.lightcurves import EPOCH_SCHEMA, pack_sources, project_transits, whole_source_batches


def epochs():
    values = {
        "source_id": [1, 1, 1, 2, 3],
        "transit_id": [101, 102, 103, 104, 105],
        "g_obs_time": [1750.0, 1750.01, 1851.4, 2012.0, 2022.0],
        "g_flux": [5.0, -0.5, 6.0, 10.0, 8.0],
        "bp_obs_time": [1750.02, None, 1851.42, 2012.02, None],
        "bp_flux": [2.0, float("nan"), 4.0, 4.0, None],
    }
    return pa.Table.from_pydict({name: values.get(name, [None] * 5) for name in EPOCH_SCHEMA.names}, schema=EPOCH_SCHEMA)


def test_variable_lengths_and_missing_bands_survive_arrow_batch_boundaries():
    table = epochs()
    grouped = list(whole_source_batches(table.to_batches(max_chunksize=1)))
    assert [group["source_id"].to_pylist() for group in grouped] == [[1, 1, 1], [2], [3]]

    def positions(_pixel):
        return np.array([1, 2]), np.array([45.0, 46.0]), np.array([1.0, 2.0])

    sources, located = pack_sources(table, positions)
    batch = pack_lightcurve_batch(sources)
    assert located.tolist() == [True, True, False]
    assert batch.offsets.tolist() == [0, 3, 4, 5]
    assert batch.sources["n_bp"].to_pylist() == [2, 1, 0]
    assert batch.sources["ra"].to_pylist() == [45.0, 46.0, None]
    assert batch.curve(0)["g_obs_time"].to_pylist() == [1750.0, 1750.01, 1851.4]
    assert batch.curve(0)["g_flux"].to_pylist() == [5.0, -0.5, 6.0]
    assert batch.curve(0)["bp_flux"].to_pylist() == [2.0, None, 4.0]
    sliced = pack_lightcurve_batch(sources.slice(1, 1))
    assert sliced.offsets.tolist() == [0, 1]
    assert sliced.transits["transit_id"].to_pylist() == [104]


def test_projection_selects_by_name_when_column_order_differs(tmp_path):
    path = tmp_path / "projection.parquet"
    table = epochs()
    rows = project_transits(path, table.select(EPOCH_SCHEMA.names[::-1]).to_batches())
    output = pq.read_table(path)
    assert rows == 5
    assert output.schema.equals(EPOCH_SCHEMA, check_metadata=True)
    assert output["g_obs_time"].equals(table["g_obs_time"])


def test_full_build_accepts_dense_pixel_and_isolates_old_checkpoints(tmp_path, monkeypatch):
    from hats.pixel_math.partition_stats import generate_alignment
    from mmu import hats_import

    run = tmp_path / "full"
    region = run / "prepared" / "000"
    region.mkdir(parents=True)
    plan = {"mode": "full", "regions": ["000"], "manifests": {}, "schema_version": 1}
    (run / "esa-plan.json").write_text(json.dumps(plan))
    receipt = {
        "input": lc.region_input(plan, "000"), "input_transits": lc.EPOCH_ROWS,
        "transits": lc.EPOCH_ROWS, "unlocated_transits": 0,
    }
    (region / "provenance.json").write_text(json.dumps(receipt))
    marker = f"_hats_ingest_scratch/hats_import_{lc.CATALOG}/.mmu_hats_owned.json"
    old = run / "hats" / marker
    old.parent.mkdir(parents=True)
    old.write_text("legacy")
    attempts = []

    def ingest(source, output, name, **options):
        assert source == run / "prepared"
        assert output != run / "hats"
        assert options["highest_healpix_order"] == 10
        # A small histogram exercises the same per-pixel limit as order 10.
        counts = np.zeros(48, dtype=np.int64)
        counts[0] = 53_795
        alignment = generate_alignment(counts, highest_order=1, threshold=options["pixel_threshold"])
        assert alignment[0][2] == counts[0]
        attempts.append(options["resume"])
        checkpoint = output / marker
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.touch()
        raise InterruptedError("stop after mapping")

    monkeypatch.setattr(hats_import, "write_hats_from_parquet_dir", ingest)
    for _ in range(2):
        with pytest.raises(InterruptedError, match="stop after mapping"):
            lc.main(["--root", str(tmp_path), "build", "--mode", "full", "--publish-to", str(tmp_path)])
    assert attempts == [False, True]
    assert old.read_text() == "legacy"
