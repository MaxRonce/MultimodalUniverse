"""Exercise the survey-specific contracts with FITS read through an HTTP archive."""

import hashlib
import threading
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pyarrow.parquet as pq
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from .archive import SWEEP_DIR, SWEEP_SUMS, brick_products, fingerprint, load_json
from .build import CATALOG, main
from .catalog import PARENT_SCHEMA, RELEASE, Z_FLUX_LIMIT, selection
from .extract import NJY_PER_NANOMAGGY

BRICK = "0450p000"
SWEEP = "sweep-045m005-050p000.fits"


class RangeHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        byte_range = self.headers.get("Range")
        if not byte_range:
            return super().do_GET()
        path = self.translate_path(self.path)
        start = int(byte_range.removeprefix("bytes=").removesuffix("-"))
        self.server.ranges.append(start)
        with open(path, "rb") as source:
            size = source.seek(0, 2)
            source.seek(start)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
            self.send_header("Content-Length", str(size - start))
            self.end_headers()
            self.copyfile(source, self.wfile)


@contextmanager
def serve(root):
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(RangeHandler, directory=root)
    ) as server:
        server.ranges = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", server.ranges
        finally:
            server.shutdown()
            thread.join()


def _sums(manifest, files):
    manifest.write_text(
        "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{path.name}\n"
            for path in files
        ),
        encoding="ascii",
    )


def fixture_archive(root):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [93, 93]
    wcs.wcs.cdelt = [-0.262 / 3600, 0.262 / 3600]
    wcs.wcs.crval = [45.0, 0.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    ra, dec = wcs.all_pix2world([94.75, 2, 20, 92], [94.75, 5.75, 20, 90], 0)
    columns = {}
    for field in PARENT_SCHEMA:
        dtype = field.type.to_pandas_dtype()
        columns[field.name.upper()] = np.ones(4, dtype=dtype)
    columns.update(
        RELEASE=np.full(4, RELEASE, dtype=np.int16),
        BRICKNAME=[BRICK] * 4,
        OBJID=[1, 2, 3, 4],
        TYPE=["SER", "REX", "EXP", "PSF"],
        RA=ra,
        DEC=dec,
        MASKBITS=np.zeros(4, dtype=np.int32),
        FLUX_Z=[6.0] * 4,
    )
    (root / SWEEP_DIR).mkdir(parents=True)
    sweep = root / SWEEP_DIR / SWEEP
    Table(columns).write(sweep)
    _sums(root / SWEEP_SUMS, [sweep])
    paths = brick_products(BRICK)
    for product, relative in paths.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if product == "maskbits":
            data = np.zeros((184, 184), dtype=np.int32)
            data[100, 100] = 1 << 3  # Saturated in r only.
        elif product.startswith("invvar"):
            data = np.full((184, 184), 4, dtype=np.float32)
            data[20, 20] = 0  # Reject source 3 at its center.
        else:
            data = np.full((184, 184), 2, dtype=np.float32)
        fits.HDUList(
            [fits.PrimaryHDU(), fits.CompImageHDU(data=data, header=wcs.to_header())]
        ).writeto(path)
    files = [root / path for path in paths.values()]
    _sums(
        files[0].parent / f"legacysurvey_dr11_north_coadd_045_{BRICK}.sha256sum", files
    )
    return sweep


def test_only_the_south_compatible_north_cut():
    columns = {
        "FLUX_Z": np.array([4.1, 4.1, 4.1, 4.1, 3.0, Z_FLUX_LIMIT, np.inf, 4.1]),
        "MW_TRANSMISSION_Z": np.array([1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 0.0]),
        "TYPE": np.array(["REX", "EXP", "DEV", "PSF", "SER", "SER", "SER", "SER"]),
        "MASKBITS": np.array([0, 1 << 14, 1 << 11, 0, 0, 0, 0, 0]),
        "NOBS_G": np.ones(8),
        "NOBS_R": np.ones(8),
        "NOBS_Z": np.ones(8),
    }
    assert selection(columns).tolist() == [0, 1, 4]
    columns["NOBS_R"][0] = 0
    assert selection(columns).tolist() == [1, 4]


def test_fits_download_resume_extract_and_hats(tmp_path):
    upstream = fixture_archive(tmp_path / "upstream")
    raw, run, output = (tmp_path / name for name in ("raw", "run", "hats"))
    cli = ["--raw", str(raw), "--run", str(run)]
    partial_path = raw / SWEEP_DIR / (SWEEP + ".part")
    partial_path.parent.mkdir(parents=True)
    partial_path.write_bytes(upstream.read_bytes()[:4096])
    with serve(upstream.parents[2]) as (archive, ranges):
        main(cli + ["seed", "--archive", archive])
        main(cli + ["sweeps", "--workers", "2"])
        assert 4096 in ranges
        main(cli + ["plan"])
        main(cli + ["coadds", "--workers", "2"])
    main(cli + ["extract", "--workers", "2", "--row-group", "1"])
    shard = next((run / "extraction").rglob("*.parquet"))
    before = fingerprint(shard)
    main(cli + ["extract", "--workers", "2", "--row-group", "1"])
    assert fingerprint(shard) == before
    with pytest.raises(ValueError, match="options changed"):
        main(cli + ["extract", "--workers", "2", "--row-group", "2"])
    table = pq.ParquetFile(shard).read()
    assert table["objid"].to_pylist() == [1, 2]
    images = table["image"].to_pylist()
    first = np.array(images[0]["mask"])
    assert first.shape == (3, 160, 160)
    assert first[:, 85, 85].tolist() == [True, False, True]
    assert images[0]["flux"][0][80][80] == pytest.approx(2 * NJY_PER_NANOMAGGY)
    assert images[0]["ivar"][0][80][80] == pytest.approx(4 / NJY_PER_NANOMAGGY**2)
    assert images[0]["ivar"][1][85][85] == 0
    assert not np.array(images[1]["mask"])[:, :74].any()
    args = cli + [
        "ingest",
        "--output-root",
        str(output),
        "--debug",
        "--workers",
        "1",
        "--highest-order",
        "6",
        "--pixel-threshold",
        "8",
    ]
    main(args)
    report = load_json(output / CATALOG / "north-build.json")
    assert report["rows"] == 2
    assert report["candidates"] == 3
    assert report["rejected_centroid"] == 1
