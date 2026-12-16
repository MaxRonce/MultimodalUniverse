import pytest
from astropy.table import Table

from scripts.lsst_dp2 import offline_cutouts as offline
from scripts.lsst_dp2 import rusty_production as prod


def catalog():
    return Table(
        {
            "objectId": [1, 2],
            "coord_ra": [1.0, 2.0],
            "coord_dec": [0.0, 0.0],
            "tract": [1, 1],
            "patch": [3, 3],
            "i_cModelMag": [21.0, 21.9],
            "i_extendedness": [1, 1],
            "griz_model_extendedness": [0.8, 1.0],
            "sersic_reff_major": [0.2, 0.3],
        }
    )


def test_cuts_and_counts():
    t = catalog()
    prod.validate_batch(t, {(1, 3): 2})
    with pytest.raises(ValueError):
        prod.validate_batch(t, {(1, 4): 2})
    for key, value in [
        ("objectId", 2),
        ("i_cModelMag", 22.0),
        ("i_extendedness", 0),
        ("griz_model_extendedness", 0.79),
    ]:
        t = catalog()
        t[key][0] = value
        with pytest.raises(ValueError):
            prod.validate_batch(t, {(1, 3): 2})


def test_boundary_requires_exact_tap_recheck(monkeypatch):
    t = catalog()
    t["i_cModelMag"][0] = 22.0
    t["griz_model_extendedness"][1] = 0.79999995
    group = {(1, 3): 2}

    def query(service, sql, *args):
        assert prod.CUT in sql and "objectId IN (1, 2)" in sql
        return Table({"objectId": [2, 1]})

    monkeypatch.setattr(prod, "run_async_query", query)
    ids = prod.validate_batch(t, group, service=object())
    assert ids == [1, 2]
    prod.validate_batch(t, group, confirmed=ids)
    with pytest.raises(ValueError, match="Unconfirmed"):
        prod.validate_batch(t, group, confirmed=[1])
    monkeypatch.setattr(prod, "run_async_query", lambda *a: Table({"objectId": [1]}))
    with pytest.raises(ValueError, match="did not confirm"):
        prod.validate_batch(t, group, service=object())
    t["i_cModelMag"][0] = 22.1
    with pytest.raises(ValueError, match="selection mismatch"):
        prod.validate_batch(t, group, service=object())


def test_freeze(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    root = tmp_path / "prod"
    root.mkdir()
    for i in range(7):
        db = (
            raw
            / ("lsst_dp2_raw" + (f"_ext{i:02}" if i else ""))
            / "download_manifest.sqlite"
        )
        db.parent.mkdir(parents=True)
        rows = [
            {
                "tract": 1,
                "patch": 3,
                "band": b,
                "output_path": "/local/file",
                "sha256": "abc",
                "dataset_id": "id",
                "s_resolution": None,
                "mask_planes": "SAT,NO_DATA",
                "status": "complete" if b == "i" else "unavailable",
            }
            for b in prod.BANDS
        ]
        offline._write_manifest(db, rows if i == 0 else [])
    monkeypatch.setattr(prod, "EXPECTED", 3)
    inv = Table({"tract": [1, 2], "patch": [3, 4], "n_objects": [2, 1]})
    sample = catalog()
    sample["ebv"] = [0.02, 0.1]
    for b in prod.BANDS:
        for f in prod.PHOTOMETRY_SUFFIXES:
            sample[f"{b}_{f}"] = [1.0, 2.0]
    monkeypatch.setattr(
        prod,
        "run_async_query",
        lambda s, q, *a: inv if q == prod.INVENTORY else sample,
    )
    monkeypatch.setattr(
        prod,
        "discover_columns",
        lambda s: set(sample.colnames),
    )
    summary, ready, mirrors = prod.inventory(raw, root, None)
    assert summary["excluded_objects"] == 1
    assert summary["objects"] == 2
    prod.freeze(root, None, summary, ready, mirrors)
    plan = offline.load_plan(root)
    assert plan["objects"] == 2
    assert "ebv" in plan["scalars"]["tap_columns"]
    assert "sersic_theta" in plan["scalars"]["missing_optional"]
    assert len(prod.SELECTION_COLUMNS) == len(set(prod.SELECTION_COLUMNS))
    offline._shard_inputs(root, plan["shards"][0])


def test_batching():
    ready = {(1, i): 1000 for i in range(201)}
    groups = list(prod.batches(ready))
    assert [len(g) for g in groups] == [50, 50, 50, 50, 1]
    assert {k: v for group in groups for k, v in group.items()} == ready


@pytest.mark.parametrize("size", [1, 16, 32, 64, 512])
def test_shards_assigned_exactly_once(size):
    for n in (3, 512, 1031):
        assigned = [
            i for task in range(size) for i in prod.shard_indices(n, task, size)
        ]
        assert sorted(assigned) == list(range(n))
    with pytest.raises(ValueError):
        prod.shard_indices(10, size, size)
