import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pyvo.dal.adhoc import DatalinkResults

from scripts.lsst_dp2 import download_coadds as dl


def task(tract=11, patch=2, band="i", output="unused"):
    return dl.Task(tract, patch, band, 0.0, 0.0, str(output), 0)


def row(tract=11, patch=2, band="i", host="data.lsst.cloud"):
    return {
        "lsst_tract": tract,
        "lsst_patch": patch,
        "lsst_band": band,
        "obs_publisher_did": "ivo://org.rubinobs/coadd",
        "access_url": f"https://{host}/api/datalink/links?ID=example",
        "s_resolution": 0.8,
    }


class Result(list):
    status = ("OK", "")

    def to_table(self):
        return self


def test_tap_batched_exact_matches_and_safe_fallbacks():
    service = Mock(baseurl=dl.DEFAULT_TAP_URL)
    service.run_async.side_effect = [
        Result([row(), row(patch=3), row(patch=3), row(patch=4, host="other.test"),
                row(patch=99)]),
        Result([row(tract=12)]),
    ]
    tasks = [task(patch=p) for p in (2, 3, 4, 5)] + [task(tract=12)]
    products = dl.tap_products(tasks, service, tracts_per_query=1)
    assert set(products) == {(11, 2, "i"), (12, 2, "i")}
    calls = service.run_async.call_args_list
    assert "(lsst_tract = 11 AND lsst_patch IN (2,3,4,5))" in calls[0].args[0]
    assert "(lsst_tract = 12 AND lsst_patch IN (2))" in calls[1].args[0]
    assert calls[0].kwargs["maxrec"] == dl.TAP_MAX_RECORDS


def test_tap_aborts_instead_of_using_truncated_results():
    service = Mock(baseurl=dl.DEFAULT_TAP_URL)
    result = Result([row()])
    result.status = ("OVERFLOW", "")
    service.run_async.return_value = result
    with pytest.raises(RuntimeError, match="incomplete"):
        dl.tap_products([task()], service, tracts_per_query=1)


@pytest.mark.parametrize("use_tap", [False, True])
def test_download_uses_same_fits_path_with_or_without_sia(tmp_path, monkeypatch, use_tap):
    sia = Mock()
    sia.search.return_value.to_table.return_value = [row()]
    response = Mock(raw=io.BytesIO(b"test FITS"))
    session = Mock()
    session.get.return_value.__enter__ = Mock(return_value=response)
    session.get.return_value.__exit__ = Mock(return_value=None)
    monkeypatch.setattr(dl, "_clients", lambda *_: (sia, session))
    monkeypatch.setattr(dl, "validate_maskedimage", lambda _: ["BAD"])
    get_datalink = Mock(return_value=[{"semantics": "#this", "access_url": "https://fits.test/"}])
    monkeypatch.setattr(DatalinkResults, "from_result_url", get_datalink)
    limiter = Mock()
    output = tmp_path / "coadd.fits"
    product = dl._product(row()) if use_tap else None
    result = dl.download_one(task(output=output), "token", dl.DEFAULT_SIA_URL, limiter, product)
    assert output.read_bytes() == b"test FITS"
    assert not output.with_suffix(".fits.part").exists()
    assert sia.search.call_count == (0 if use_tap else 1)
    assert limiter.wait.call_count == (2 if use_tap else 3)
    get_datalink.assert_called_once_with(row()["access_url"], session=session)
    assert result["discovery"] == ("tap" if use_tap else "sia")
    assert result["mask_planes"] == "BAD"


def test_pending_work_does_not_include_completed_or_unavailable(tmp_path):
    output = tmp_path / "complete.fits"
    output.write_bytes(b"existing")
    with dl.connect_manifest(str(tmp_path / "manifest.sqlite")) as con:
        con.executemany(
            """INSERT INTO coadds
            (tract, patch, band, status, ra, dec, output_path, bytes, mask_planes, updated_at)
            VALUES (11, 2, ?, ?, 0, 0, ?, ?, 'BAD', ?)""",
            [
                ("i", "complete", str(output), 8, dl.utcnow()),
                ("g", "unavailable", str(tmp_path / "g.fits"), None, dl.utcnow()),
                ("r", "failed", str(tmp_path / "r.fits"), None, dl.utcnow()),
            ],
        )
        tasks = dl.pending_tasks(con, max_attempts=20)
        assert [t.key for t in tasks] == [(11, 2, "r")]
        assert Path(output).read_bytes() == b"existing"
        assert dl.status_counts(con) == {"complete": 1, "failed": 1, "unavailable": 1}
