"""Cache GALAH DR4 allspec and the public single-fit observed spectra."""

import argparse
import sqlite3
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import urllib3
from astropy.io import fits

SOURCE = "https://cloud.datacentral.org.au/teamdata/GALAH/public/GALAH_DR4"
CATALOG = "galah_dr4_allspec_240705.fits"
CATALOG_BYTES = 872_821_440
CATALOG_ROWS = 1_085_520
DEFAULT_WORKERS = 16
RECEIPT_BATCH = 128


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def observations(catalog, ids, limit):
    with fits.open(catalog, memmap=True) as hdus:
        source = hdus[1].data["sobject_id"]
        if len(source) != CATALOG_ROWS:
            raise ValueError(
                f"{catalog}: expected {CATALOG_ROWS:,} rows, found {len(source):,}"
            )
        if ids:
            requested = set(ids)
            selected = source[np.isin(source, list(requested))]
            if missing := requested.difference(selected):
                raise ValueError(f"Unknown sobject_id values: {sorted(missing)}")
        else:
            selected = source[:limit]
        if len(np.unique(selected)) != len(selected):
            raise ValueError("Duplicate sobject_id in the requested selection")
        return selected.astype(np.int64)


def spectrum_path(root, observation):
    identifier = str(observation)
    night = root / "spectra" / identifier[:6]
    filename = f"{identifier}_single_fit_spectrum.fits"
    path = night / identifier[6:10] / filename
    legacy = night / filename
    if not path.is_file() and legacy.is_file():
        return legacy
    return path


@contextmanager
def stream_response(http, url):
    response = http.request("GET", url, preload_content=False, pool_timeout=90)
    try:
        yield response
    finally:
        # A non-200 or malformed response may leave unread bytes and occupy a pool slot.
        response.close()
        response.release_conn()


def download_fits(http, url, target, *, expected_bytes=None):
    if target.is_file() and (
        expected_bytes is None or target.stat().st_size == expected_bytes
    ):
        return True

    with stream_response(http, url) as response:
        if response.status == 404:
            return False
        if response.status != 200:
            raise OSError(f"{url}: HTTP {response.status}")
        size = expected_bytes or int(response.headers.get("Content-Length", 0))
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=target.parent, suffix=".part", delete=False
        ) as temporary:
            partial = Path(temporary.name)
            try:
                first = response.read(2880)
                if len(first) != 2880 or not first.startswith(b"SIMPLE  ="):
                    raise ValueError(f"{url}: missing FITS header")
                temporary.write(first)
                for block in response.stream(1024 * 1024):
                    temporary.write(block)
                written = temporary.tell()
                if written % 2880 or (size and written != size):
                    raise OSError(
                        f"{url}: incomplete FITS ({written} bytes, expected {size or 'FITS blocks'})"
                    )
                temporary.close()
                partial.replace(target)
            finally:
                temporary.close()
                partial.unlink(missing_ok=True)
    return True


def receipt_db(root):
    db = sqlite3.connect(root / "single-fit-download.sqlite")
    db.execute(
        "CREATE TABLE IF NOT EXISTS spectra ("
        "sobject_id INTEGER PRIMARY KEY, available INTEGER NOT NULL CHECK (available IN (0, 1)))"
    )
    return db


def fetch_pending(pool, fetch, pending, workers):
    running = {pool.submit(fetch, obs) for obs in islice(pending, workers)}
    while running:
        done, running = wait(running, return_when=FIRST_COMPLETED)
        for task in done:
            yield task.result()
        running.update(pool.submit(fetch, obs) for obs in islice(pending, len(done)))


def download(root, *, ids, limit, workers):
    root.mkdir(parents=True, exist_ok=True)
    http = urllib3.PoolManager(
        maxsize=workers,
        block=True,
        timeout=urllib3.Timeout(connect=20, read=90),
        retries=urllib3.Retry(
            total=4,
            backoff_factor=1,
            status_forcelist=(429, 500, 502, 503, 504),
            respect_retry_after_header=True,
        ),
    )
    catalog = root / CATALOG
    if not download_fits(
        http, f"{SOURCE}/catalogs/{CATALOG}", catalog, expected_bytes=CATALOG_BYTES
    ):
        raise FileNotFoundError(f"Official catalog unavailable: {CATALOG}")
    selected = observations(catalog, ids, limit)

    def fetch(observation):
        path = spectrum_path(root, observation)
        night = str(observation)[:6]
        url = f"{SOURCE}/analysis_products_single/{night}/{observation}/{path.name}"
        return observation, int(download_fits(http, url, path))

    with (
        closing(receipt_db(root)) as db,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        receipts = dict(db.execute("SELECT sobject_id, available FROM spectra"))
        pending = (
            int(obs)
            for obs in selected
            if obs not in receipts
            or (receipts[obs] and not spectrum_path(root, obs).is_file())
        )
        print(
            f"Checking {len(selected):,} observations with {workers} download workers",
            flush=True,
        )
        start = last_report = monotonic()
        finished = 0
        try:
            for obs, available in fetch_pending(pool, fetch, pending, workers):
                db.execute(
                    "INSERT OR REPLACE INTO spectra VALUES (?, ?)", (obs, available)
                )
                receipts[obs] = available
                finished += 1
                if finished % RECEIPT_BATCH == 0:
                    db.commit()
                now = monotonic()
                if now - last_report >= 10:
                    print(
                        f"Processed {finished:,} pending observations "
                        f"({finished / (now - start):.1f} per second)",
                        flush=True,
                    )
                    last_report = now
        finally:
            db.commit()
        if finished:
            print(
                f"Processed {finished:,} pending observations "
                f"({finished / (monotonic() - start):.1f} per second)",
                flush=True,
            )
    available = sum(receipts[obs] for obs in selected)
    print(
        f"{available:,} spectra cached, {len(selected) - available:,} products returned HTTP 404",
        flush=True,
    )


def selection_arguments(parser):
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--limit", type=positive, help="first N rows of allspec for a pilot"
    )
    selection.add_argument(
        "--ids", nargs="+", type=positive, help="explicit GALAH observation IDs"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=positive, default=DEFAULT_WORKERS)
    selection_arguments(parser)
    args = parser.parse_args()
    download(args.root, ids=args.ids, limit=args.limit, workers=args.workers)


if __name__ == "__main__":
    main()
