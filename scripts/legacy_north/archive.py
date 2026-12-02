"""Concurrent, resumable downloads from the versioned Legacy Surveys archive."""

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import requests
from filelock import FileLock

ARCHIVE = "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey"
BRICK_RE = re.compile(r"[0-9]{4}[pm][0-9]{3}\Z")
SWEEP_RE = re.compile(r"sweep-[0-9]{3}[pm][0-9]{3}-[0-9]{3}[pm][0-9]{3}\.fits\Z")
BANDS = ("g", "r", "z")
BLOCK_SIZE = 4 * 1024**2
_SESSIONS = threading.local()


@dataclass(frozen=True)
class NorthRelease:
    name: str
    code: int
    sweep_version: str

    @property
    def archive(self):
        return f"{ARCHIVE}/{self.name}/north"

    @property
    def sweep_dir(self):
        return Path("sweep") / self.sweep_version

    @property
    def sweep_manifest(self):
        return (
            self.sweep_dir
            / f"legacysurvey_{self.name}_north_sweep_{self.sweep_version}.sha256sum"
        )

    @property
    def catalog_name(self):
        return f"legacysurvey_{self.name}_north"


RELEASES = {
    "dr9": NorthRelease("dr9", 9011, "9.0"),
    "dr11": NorthRelease("dr11", 11011, "11.0"),
}
RELEASE_BY_CODE = {release.code: release for release in RELEASES.values()}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".part", delete=False
    ) as out:
        temporary = Path(out.name)
        try:
            json.dump(value, out, sort_keys=True, separators=(",", ":"))
            out.write("\n")
            out.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def fingerprint(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def checksums(path):
    """Use upstream SHA256 entries, tolerating their relative directory prefix."""
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+[ *]?(.+)", line.strip())
        if not match:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            raise ValueError(f"Invalid checksum entry in {path}: {line!r}")
        digest, filename = match.groups()
        name = Path(filename).name
        if result.setdefault(name, digest.lower()) != digest.lower():
            raise ValueError(f"Conflicting checksums in {path} for {name}")
    if not result:
        raise ValueError(f"Empty checksum manifest: {path}")
    return result


def _session():
    if not hasattr(_SESSIONS, "http"):
        _SESSIONS.http = requests.Session()
        _SESSIONS.http.headers.update(
            {"Accept-Encoding": "identity", "User-Agent": "MMU-Legacy-North/1.0"}
        )
    return _SESSIONS.http


def _hash_prefix(path, digest):
    with path.open("rb") as source:
        while block := source.read(BLOCK_SIZE):
            digest.update(block)


def _transfer(url, partial, expected):
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset and expected else {}
    with _session().get(
        url, headers=headers, stream=True, timeout=(15, 120)
    ) as response:
        if response.status_code == 416 and headers:
            match = re.fullmatch(
                r"bytes \*/(\d+)", response.headers.get("Content-Range", "")
            )
            if match and int(match[1]) == offset:
                return
            partial.unlink(missing_ok=True)
            raise OSError(f"Remote size changed for {url}; retrying from byte zero")
        response.raise_for_status()
        size = response.headers.get("Content-Length")
        total = int(size) if size is not None else None
        digest = hashlib.sha256()
        mode = "wb"
        if response.status_code == 206:
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if (
                not headers
                or not match
                or int(match[1]) != offset
                or int(match[2]) + 1 != int(match[3])
            ):
                raise OSError(f"Unexpected HTTP byte range for {url}")
            total = int(match[3])
            _hash_prefix(partial, digest)
            mode = "ab"
        elif response.status_code != 200:
            raise OSError(f"Unexpected HTTP status {response.status_code} for {url}")
        with partial.open(mode) as target:
            for block in response.iter_content(chunk_size=BLOCK_SIZE):
                target.write(block)
                if expected:
                    digest.update(block)
        if total is not None and partial.stat().st_size != total:
            raise OSError(f"Incomplete transfer for {url}")
        return digest.hexdigest() if expected else None


def download(root, relative, expected=None, *, archive):
    """Verify once, then use a stat-backed receipt on the shared raw cache."""
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = path.with_name(path.name + ".verified.json")
    partial = path.with_name(path.name + ".part")
    url = archive.rstrip("/") + "/" + quote(relative.as_posix(), safe="/.")
    with FileLock(str(path) + ".lock"):
        if path.exists():
            state = {"sha256": expected, "file": fingerprint(path)}
            if receipt.exists() and load_json(receipt) == state:
                return path
            if not expected:
                parse = checksums(path)
                if parse:
                    atomic_json(receipt, state)
                    return path
            digest = hashlib.sha256()
            _hash_prefix(path, digest)
            if digest.hexdigest() != expected:
                raise ValueError(
                    f"Cached file failed SHA256 verification: {path}. "
                    "Inspect the existing file before retrying."
                )
            atomic_json(receipt, state)
            return path
        for attempt in range(5):
            try:
                actual = _transfer(url, partial, expected)
                if expected and actual is None:
                    digest = hashlib.sha256()
                    _hash_prefix(partial, digest)
                    actual = digest.hexdigest()
                if expected and actual != expected:
                    partial.unlink(missing_ok=True)
                    raise OSError(f"SHA256 mismatch for {url}")
                if not expected:
                    checksums(partial)
                os.replace(partial, path)
                atomic_json(receipt, {"sha256": expected, "file": fingerprint(path)})
                return path
            except (OSError, requests.RequestException) as exc:
                if (
                    isinstance(exc, requests.HTTPError)
                    and exc.response.status_code in (403, 404)
                ) or attempt == 4:
                    raise
                time.sleep(2**attempt)


def sweep_inventory(root, release, archive):
    entries = checksums(download(root, release.sweep_manifest, archive=archive))
    sweeps = {
        name: digest
        for name, digest in sorted(entries.items())
        if SWEEP_RE.fullmatch(name)
    }
    if not sweeps:
        raise ValueError("North sweep manifest contains no main FITS sweeps")
    return sweeps


def brick_products(brick):
    if not BRICK_RE.fullmatch(brick):
        raise ValueError(f"Invalid brick name: {brick!r}")
    base = Path("coadd") / brick[:3] / brick
    products = [f"{kind}-{band}" for kind in ("image", "invvar") for band in BANDS]
    products.append("maskbits")
    return {
        product: base / f"legacysurvey-{brick}-{product}.fits.fz"
        for product in products
    }


def download_brick(brick, root, release, archive):
    products = brick_products(brick)
    base = next(iter(products.values())).parent
    manifest = (
        base / f"legacysurvey_{release.name}_north_coadd_{brick[:3]}_{brick}.sha256sum"
    )
    sums = checksums(download(root, manifest, archive=archive))
    missing = [path.name for path in products.values() if path.name not in sums]
    if missing:
        raise ValueError(
            f"Required North products missing for {brick}: {', '.join(missing)}"
        )
    for path in products.values():
        download(root, path, sums[path.name], archive=archive)
    return brick


def parallel_download(jobs, operation, workers):
    """Keep enough live connections to fill the link without queuing the survey."""
    jobs = iter(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        for job in jobs:
            pending.add(pool.submit(operation, job))
            if len(pending) >= 2 * workers:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    yield future.result()
        for future in pending:
            yield future.result()
