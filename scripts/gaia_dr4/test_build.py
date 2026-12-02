import hashlib
import io
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.gaia_dr4 import build


def archive(root, name, table):
    raw = root / "raw" / "dza"
    raw.mkdir(parents=True, exist_ok=True)
    manifests = root / "manifests"
    manifests.mkdir(exist_ok=True)
    stream = io.BytesIO()
    pq.write_table(table, stream)
    member = tarfile.TarInfo("data/region=000/sector_001/chunk.parquet")
    member.size = stream.tell()
    stream.seek(0)
    path = raw / name
    with tarfile.open(path, "w") as bundle:
        bundle.addfile(member, stream)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    (manifests / f"{name}.sha256").write_text(f"{checksum}  raw/dza/{name}\n")


def xp(ids):
    return pa.table(
        {
            "source_id": ids,
            "bp_basis_function_id": pa.array([1] * len(ids), type=pa.int32()),
            "rp_basis_function_id": pa.array([2] * len(ids), type=pa.int32()),
            "bp_coefficients": [[float(i) for i in range(51)]] * len(ids),
            "rp_coefficients": [[float(i) for i in range(55)]] * len(ids),
        }
    )


def test_native_coefficients_survive_a_resumable_pilot(tmp_path):
    far = (3 << build.INDEX_SHIFT) + 2
    archive(
        tmp_path,
        build.ASTROMETRY,
        pa.table(
            {
                "source_id": [far, 1],
                "ra": [45.0, 20.0],
                "dec": [10.0, 0.0],
            }
        ),
    )
    archive(tmp_path, build.XP_FILES["pilot"], xp([1, far, 2]))
    run = tmp_path / "work"
    assert build.coordinates(tmp_path)["position_rows"] == 2
    report = build.prepare(tmp_path, run, "pilot", None)
    assert build.prepare(tmp_path, run, "pilot", None) == report
    assert report["lengths"] == {"bp": {"51": 2}, "rp": {"55": 2}}
    assert (run / "prepared/pilot/missing_positions.txt").read_text().strip() == "2"
    with pytest.raises(ValueError, match="1 XP sources"):
        build.audit(run, "pilot", False, 3, 4, 100)
    assert build.audit(run, "pilot", True, 3, 4, 100)["rows"] == 2
    first = (
        pq.ParquetFile(next((run / "prepared/pilot/data/0").glob("*.parquet")))
        .read()
        .to_pylist()[0]
    )
    assert first["bp_coefficients"] == xp([1])["bp_coefficients"].to_pylist()[0]
    build.main(
        [
            "--root",
            str(tmp_path),
            "build",
            "--mode",
            "pilot",
            "--run",
            str(run),
            "--output",
            str(tmp_path / "hats"),
            "--debug",
            "--allow-missing-positions",
            "--highest-order",
            "4",
        ]
    )
    assert (tmp_path / "hats/gaia_dr4_xp_pilot/gaia-dr4-xp-build.json").is_file()


def test_audit_rejects_duplicate_xp_ids(tmp_path):
    archive(
        tmp_path,
        build.ASTROMETRY,
        pa.table({"source_id": [1], "ra": [20.0], "dec": [0.0]}),
    )
    archive(tmp_path, build.XP_FILES["pilot"], xp([1, 1]))
    build.coordinates(tmp_path)
    build.prepare(tmp_path, tmp_path / "work", "pilot", None)
    with pytest.raises(ValueError, match="Duplicate XP source_id"):
        build.audit(tmp_path / "work", "pilot", False, 2, 4, 100)
