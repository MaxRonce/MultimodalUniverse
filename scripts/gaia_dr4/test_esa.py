import hashlib
import io
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.gaia_dr4 import build, esa
from scripts.gaia_dr4.test_build import xp


def test_esa_regions_resume_and_feed_the_hats_audit(tmp_path, monkeypatch):
    objects = {}
    seen = []
    second_pixel = 1 << (59 - 2 * 2)
    position_tables = [
        pa.table({
            "source_id": [2, 1], "ra": [40.0, 20.0], "dec": [0.0, 1.0], "parallax": [-0.5, None]
        }),
        pa.table({"source_id": [second_pixel], "ra": [60.0], "dec": [2.0], "parallax": [1.5]}),
    ]
    photometry_tables = [
        pa.table({
            "source_id": [3, 2],
            "phot_g_mean_flux": [5.0, 4.0],
            "phot_bp_mean_flux": [6.0, None],
            "phot_rp_mean_flux": [7.0, 8.0],
        }),
        pa.table({
            "source_id": [second_pixel],
            "phot_g_mean_flux": [9.0],
            "phot_bp_mean_flux": [10.0],
            "phot_rp_mean_flux": [11.0],
        }),
    ]
    for product, tables in (
        ("positions", position_tables),
        ("xp", [xp([1, 2]), xp([second_pixel])]),
        ("photometry", photometry_tables),
        ("xp_summary", [pa.table({"source_id": [2]}), pa.table({"source_id": [second_pixel]})]),
    ):
        base = f"{esa.CDN}{esa.PRODUCTS[product]}/"
        sizes, checksums = [], []
        for region, table in zip(("000", "001"), tables, strict=True):
            name = f"data/region={region}/sector_001/chunk.parquet"
            for field in build.AION_QUALITY_FIELDS.get(product, []):
                # The ESA Parquet physical schema uses int32 for the small integers.
                if pa.types.is_integer(field.type):
                    values = pa.array([4] * table.num_rows, type=pa.int32())
                else:
                    values = pa.array([0.125] * table.num_rows, type=field.type)
                table = table.append_column(field.name, values)
            stream = io.BytesIO()
            pq.write_table(table, stream)
            data = stream.getvalue()
            objects[base + name] = data
            sizes.append(f"./{name}\t{len(data)}\n")
            checksums.append(f"{hashlib.md5(data, usedforsecurity=False).hexdigest()}  ./{name}\n")
        objects[base + "_data_file_sizes.txt"] = "".join(sizes).encode()
        objects[base + "_MD5SUM.txt"] = "".join(checksums).encode()

    def request(self, method, url, headers=None, **options):
        blob = objects[url]
        seen.append(url)
        if headers is None:
            return SimpleNamespace(status=200, data=blob)
        first, last = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        data = io.BytesIO(blob[first : last + 1])
        return SimpleNamespace(
            status=206,
            headers={"Content-Range": f"bytes {first}-{last}/{len(blob)}"},
            read=data.read,
            close=data.close,
            release_conn=lambda: None,
        )

    monkeypatch.setattr(esa.urllib3.PoolManager, "request", request)
    esa.prepare(tmp_path, "full", 1, 2, 0, None)
    run = tmp_path / "work/esa/full"
    with pytest.raises(ValueError, match="Missing:"):
        build.audit(run, "full", False, 3, 4, 100)
    esa.prepare(tmp_path, "full", 1, 2, 1, None)
    requests = len(seen)
    esa.prepare(tmp_path, "full", 1, 1, 0, None)
    assert len(seen) == requests
    result = build.audit(run, "full", False, 3, 4, 100)
    assert result["rows"] == 3
    assert result["esa_plan"]["source"] == esa.CDN
    source = next((run / "prepared/000/data/0").glob("*.parquet"))
    row = pq.ParquetFile(source).read().to_pylist()[0]
    assert (row["source_id"], row["ra"], row["dec"]) == (1, 20.0, 1.0)
    assert row["bp_coefficients"] == xp([1])["bp_coefficients"].to_pylist()[0]

    esa.prepare(tmp_path, "full", 1, 1, 0, None, aion_scalars=True)
    assert all(esa.PRODUCTS["xp"] not in url for url in seen[requests:])
    requests = len(seen)
    esa.prepare(tmp_path, "full", 1, 1, 0, None, aion_scalars=True)
    assert len(seen) == requests

    enriched = run.with_name("full-aion")
    result = build.audit(enriched, "full", False, 3, 4, 100)
    assert result["rows"] == 3
    assert result["missing_positions"] == 0
    assert result["scalar_unmatched_ids"] == {"positions": 0, "photometry": 1}
    assert result["scalar_nulls"] == dict(zip(build.AION_SCALAR_SCHEMA.names, (1, 1, 2, 1)))
    for path in (run / "prepared").rglob("*.parquet"):
        original = pq.ParquetFile(path).read()
        updated = pq.ParquetFile(enriched / path.relative_to(run)).read()
        assert original.equals(updated.select(original.column_names), check_metadata=True)
    joined = pq.ParquetFile(enriched / source.relative_to(run)).read().to_pylist()
    assert joined[0]["phot_g_mean_flux"] is None
    assert joined[1]["parallax"] == -0.5
    assert joined[1]["phot_g_mean_flux"] == 4.0
    assert joined[1]["phot_rp_mean_flux"] == 8.0

    requests = len(seen)
    esa.prepare(tmp_path, "full", 1, 1, 0, None, aion_quality=True)
    assert all(esa.PRODUCTS["xp"] not in url for url in seen[requests:])
    assert any(esa.PRODUCTS["xp_summary"] in url for url in seen[requests:])
    quality = run.with_name("full-aion-quality")
    flags = build.audit(quality, "full", False, 3, 4, 100)
    assert flags["scalar_unmatched_ids"] == {"positions": 0, "photometry": 1, "xp_summary": 1}
    for column, nulls in result["scalar_nulls"].items():
        assert flags["scalar_nulls"][column] == nulls
    assert flags["scalar_nulls"]["bp_n_measurements"] == 1
    assert flags["scalar_nulls"]["phot_g_mean_flux_error"] == 1

    for path in (enriched / "prepared").rglob("*.parquet"):
        original = pq.ParquetFile(path).read()
        updated = pq.ParquetFile(quality / path.relative_to(enriched)).read()
        assert original.equals(updated.select(original.column_names), check_metadata=True)
        assert updated.schema.field("quality_flag").type == pa.uint8()
        assert updated.schema.field("bp_n_measurements").type == pa.int16()
    requests = len(seen)
    esa.prepare(tmp_path, "full", 1, 1, 0, None, aion_quality=True)
    assert len(seen) == requests
