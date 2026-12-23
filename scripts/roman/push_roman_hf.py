"""Publish the validated Rusty HATS release. Run via submit_hf.sh."""
import csv
import hashlib
import inspect
import json
import os
import time
import threading
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, CommitOperationAdd, get_token

# The launcher uses runpy from the release directory on Rusty.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from update_roman_release import RIGHTS, enhance, MARGIN_FILES, portable_margin

BASE = Path("/mnt/ceph/users/polymathic")
ROOT = BASE / "MultimodalUniverse_v1.6/MMU_Roman_WFI"
META = BASE / "external_data/astro/Roman_WFI/commissioning_2026"
GALLERY = BASE / "mronceray/roman/quality/gallery_exports/7752301"
WORK = Path(os.environ["ROMAN_HF_WORK"])
REPO = "MaxRonce/MMU_Roman_WFI"
URL = "https://huggingface.co/datasets/" + REPO
ARGS = dict(repo_id=REPO, repo_type="dataset")
BANDS = "f062 f087 f106 f129 f146 f158 f184 f213".split()
N = 2955283
PREFIX = "hats/"
PATTERN = "roman_wfi/dataset/Norder=*/Dir=*/Npix=*.parquet"
state = {"stage": "starting", "job": os.environ.get("SLURM_JOB_ID")}
stop = threading.Event()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True))
    tmp.replace(path)


def heartbeat():
    while True:
        snapshot = dict(state, updated=time.strftime("%F %T"))
        save(WORK / "status.json", snapshot)
        print(snapshot, flush=True)
        if stop.wait(60):
            return


def inventory():
    report = json.loads((META / "publication.json").read_text())
    require(report["validated"] and report["candidates"] == N and
            Path(report["collection"]) == ROOT, "Wrong release")
    inventory = json.loads((META / "mosaics.json").read_text())
    config = inventory["config"]
    mapping = WORK / "products.csv"
    with mapping.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["detection_file", "band", "coadd", "catalog"])
        for i, row in enumerate(inventory["rows"]):
            writer.writerow([i, row["band"], Path(row["name"]).name,
                             Path((row["catalog"] or {}).get("name", "")).name])
    files = {"products.csv": mapping}
    for p in sorted(ROOT.rglob("*")):
        require(not p.is_symlink(), f"Unexpected link {p}")
        if p.is_dir():
            continue
        rel = p.relative_to(ROOT)
        if any(s.startswith(".") for s in rel.parts):
            continue
        require(p.is_file() and (p.suffix.lower() in {
            ".parquet", ".csv", ".fits", ".properties", ".json", ".yaml", ".yml"
        } or p.name in {"properties", "collection.properties", "_metadata",
                        "_common_metadata", "_SUCCESS", "hats.properties"}),
                f"Inspect unexpected file before publishing: {rel}")
        key = PREFIX + rel.as_posix()
        if key in MARGIN_FILES:
            # Stage portable copies, preserving the original Rusty collection.
            staged = WORK / ("public-" + p.name)
            content = portable_margin(p.read_bytes())
            if not staged.exists() or staged.read_bytes() != content:
                staged.write_bytes(content)
            p = staged
        files[key] = p
    parts = sorted(ROOT.glob(PATTERN))
    require(len(parts) == 1832, f"Found {len(parts)} primary partitions")
    for label in ["03-05", "05-10", "10-20", "20-30", "30-50", "50-100", "100+"]:
        p = GALLERY / f"overview_{label}.png"
        if p.is_file() and not p.is_symlink():
            files["gallery/" + p.name] = p
    return files, parts, config


def statistics(parts):
    counts = np.zeros(8, dtype=np.int64)
    hist = Counter()
    sn = np.zeros(8, dtype=np.int64)
    depths = []
    cols = ["n_filters", "band_present"] + [k+b for k in ("snr_", "depth_5sigma_ab_") for b in BANDS]
    for i, p in enumerate(parts, 1):
        state.update(stage="coverage", partition=f"{i}/{len(parts)}")
        t = pq.ParquetFile(p).read(columns=cols)
        mask = np.array(t["band_present"].to_pylist(), dtype=bool)
        n = t["n_filters"].to_numpy()
        require(mask.shape == (len(n), 8) and np.all(mask.sum(1) == n) and np.all(n > 0),
                f"Inconsistent coverage {p}")
        counts += mask.sum(0)
        hist.update(n.tolist())
        sn += ((np.column_stack([t["snr_"+b].to_numpy() for b in BANDS]) >= 10) & mask).sum(0)
        depths.append(np.where(mask, np.column_stack(
            [t["depth_5sigma_ab_"+b].to_numpy() for b in BANDS]), np.nan))
    require(sum(hist.values()) == N, "Wrong primary row count")
    median = np.nanmedian(np.concatenate(depths), axis=0)
    return counts, hist, sn, median


def card(files, config, stats):
    counts, hist, sn, median = stats
    rows = []
    for b, c, s, d in zip(BANDS, counts, sn, median):
        val = f"{d:.2f}" if np.isfinite(d) else "—"
        rows.append(f"| {b.upper()} | {c:,} | {c/N:.1%} | {s:,} | {val} |")
    table = "\n".join(rows)
    plots = [k for k in files if k.startswith("gallery/")]
    hero = next((p for p in plots if "30-50" in p), next(iter(plots), None))
    preview = ""
    if hero:
        links = " · ".join(f"[{Path(p).stem[9:]}]({URL}/resolve/main/{p})" for p in plots)
        preview = f"""![Roman WFI cutouts by filter]({URL}/resolve/main/{hero})

**Explore by aperture S/N**  {links}

Each row shows one source across the eight filters. Panels use independent asinh stretches.
A dash marks missing coverage. The apparent half-light radius is measured within 1″ without PSF correction.
"""
    size = sum(p.stat().st_size for k, p in files.items() if k.startswith(PREFIX))
    coverage = " | ".join(f"{hist[i]:,}" for i in range(1, 9))
    return f"""---
license: cc0-1.0
pretty_name: Roman WFI · Multimodal Universe v1.6
size_categories:
- 1M<n<10M
tags:
- astronomy
- astrophysics
- multimodal-universe
- roman
- hats
- parquet
viewer: false
---

# Roman WFI · Multimodal Universe

**{N:,} extended-source candidates**  ·  **5 fields**  ·  **8 filters**  ·  **{size/1e12:.3f} TB** including HATS margins

Explore NASA Nancy Grace Roman Space Telescope commissioning images at the positions of
extended sources. Each row pairs aligned **160 × 160** cutouts with inverse variance,
validity masks and local aperture photometry. Use them for multiband representation
learning, cross-matching and studies of missing coverage.

> **Commissioning release, December 2026.** Focus, calibration and depth vary across visits.
> Stellar contaminants, artifacts and blends remain possible. Compact galaxies can be missed.
> This sample has no completeness correction or confirmed galaxy labels.

{preview}
## Coverage and depth

Only the 1,832 primary sky partitions enter these counts. A candidate may appear in several filters.
Depth is the median of available local 5σ aperture limits in AB magnitudes.

| Filter | Covered | Fraction | Aperture S/N ≥ 10 | Median depth |
|:--|--:|--:|--:|--:|
{table}

**Number of candidates by available filters**

| 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|--:|--:|--:|--:|--:|--:|--:|--:|
| {coverage} |

## Read a cutout without downloading the collection

Install `huggingface_hub`, `pyarrow`, `numpy` and `matplotlib`. This example downloads one
primary partition. The first call may transfer several GB.

```python
from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import numpy as np

repo = "{REPO}"
part = next(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
            if f.startswith("hats/roman_wfi/dataset/Norder=") and f.endswith(".parquet"))
path = hf_hub_download(repo, part, repo_type="dataset")
batch = next(pq.ParquetFile(path).iter_batches(batch_size=1,
             columns=["object_id", "band_present", "image"]))
row = batch.to_pylist()[0]
im = row["image"]
j = int(np.flatnonzero(row["band_present"])[0])
x = np.asarray(im["flux"][j])
ok = np.asarray(im["mask"][j]) & (np.asarray(im["ivar"][j]) > 0)
lo, hi = np.percentile(x[ok], [2, 99.8])
plt.imshow(np.where(ok, x, np.nan), origin="lower", cmap="gray", vmin=lo, vmax=hi)
plt.title(str(row["object_id"]) + " · " + im["band"][j])
plt.show()
```

For a local snapshot, open the collection with
`lsdb.open_catalog("hats", columns=["object_id", "ra", "dec", "n_filters"])`.
The margin catalog repeats boundary sources for spatial joins. Read only
`hats/roman_wfi/dataset/` for a flat scan. Avoid random row splits when nearby
cutouts overlap. Hold out entire sky regions for spatial generalization.

## Selection and processing

1. We used Roman WFI Level 4 catalogs and calibrated Level 3 visit coadds from
   Abell 3128 (01061), Fornax A (01060), COSMOS (01049), NGC 1433 (01089)
   and PFAC deep (01084). The last two selections start on 16 and 6 November 2026, respectively.
2. We kept extended detections with `image_flags == 0` and finite Kron S/N,
   matching within 0.15″ of a fixed anchor. The best qualifying single-visit
   **Kron S/N must reach {config["snr"]}**. The build cap was {config["max_objects"]:,} candidates, ranked by S/N.
3. We sampled available bands in the anchor skycell onto a north-up ICRS TAN grid
   at 0.055″ per pixel (8.8″ across), combining visits by inverse variance.
   At least one band must have valid central coverage. Adjacent skycells do not fill edges.

## Data dictionary

| Column | Interpretation |
|:--|:--|
| `object_id`, `ra`, `dec` | Release identifier and ICRS coordinates in degrees |
| `image.band` | Filter labels in the order shown above, lowercase |
| `image.flux` | 8 × 160 × 160, nJy per pixel, retaining the coadd background |
| `image.ivar` | Diagonal inverse variance in nJy⁻². Resampling covariance is omitted |
| `image.mask` | **True = valid**. Missing planes have zero flux, zero weight and false masks |
| `image.scale`, `image.psf_fwhm` | Arcsec per pixel and nullable PSF width. PSF widths unavailable in this release |
| `image_zeropoint` | 31.4 AB for background-subtracted summed flux in nJy |
| `band_present`, `n_filters`, `n_visits` | Coverage flags, covered band count and per-band visit counts |
| `detection_band`, `detection_file`, `detection_row` | Anchor band and zero-based indices into [products.csv](./products.csv) and the L4 catalog |
| `n_extended`, `image_flags` | Extended detection count and anchor quality flags |
| `aperture_flux_*`, `snr_*`, `depth_5sigma_ab_*` | Per-filter nJy, dimensionless S/N and AB limit |
| `sky_sigma_njy`, `n_sky_apertures` | Local aperture scatter and number of usable sky apertures |

Aperture measurements use a 0.4″ radius and a median sky annulus from 2.4″ to 2.8″.
The 5σ depth is `31.4 − 2.5 log10(5 × sky_sigma_njy)`. The S/N also includes
excess central variance. Missing measurements are null. These diagnostics have
no PSF aperture correction. A source may fall below the selection S/N in every
aperture because the selection uses catalog Kron fluxes.

## Provenance and credit

This independent MMU release uses observations from NASA's Nancy Grace Roman Space
Telescope obtained from the Mikulski Archive for Space Telescopes at STScI.
Please credit the programs above and cite [The Multimodal Universe](https://arxiv.org/abs/2412.02527).

[Roman at MAST](https://archive.stsci.edu/missions-and-data/roman) ·
[Data use](https://archive.stsci.edu/publishing/data-use) ·
[Mission acknowledgements](https://archive.stsci.edu/publishing/mission-acknowledgements) ·
[Build code](https://github.com/MaxRonce/MultimodalUniverse/tree/feat/roman-wfi-cutouts/scripts/roman) ·
[SHA-256 manifest](./SHA256SUMS)
"""


def fingerprint(path):
    s = path.stat()
    return [s.st_size, s.st_mtime_ns, s.st_ino]


def matches(remote, path, digest):
    size = path.stat().st_size
    if remote.size != size:
        return False
    if remote.lfs:
        return remote.lfs["sha256"] == digest if isinstance(remote.lfs, dict) else remote.lfs.sha256 == digest
    if size > 100_000_000:
        return False
    return remote.blob_id == hashlib.sha1(
        f"blob {size}\0".encode() + path.read_bytes()).hexdigest()


def prepare_hub(api, head, items, files, readme, done):
    """Commit tracking rules first so preupload uses them on the next request."""
    from huggingface_hub import hf_hub_download

    def remote_bytes(name):
        if name not in items:
            return b""
        return Path(hf_hub_download(**ARGS, filename=name, revision=head,
                                    endpoint="https://huggingface.co",
                                    token=api.token)).read_bytes()

    rules = remote_bytes(".gitattributes")
    patterns = ("*.fits", "_metadata", "_common_metadata",
                "gallery/*.png")
    lines = [f"{p} filter=lfs diff=lfs merge=lfs -text".encode() for p in patterns]
    missing = [line for line in lines if line not in rules.splitlines()]
    if missing:
        state.update(stage="configuring binary storage")
        if rules and not rules.endswith(b"\n"):
            rules += b"\n"
        rules += b"\n".join(missing) + b"\n"
        op = CommitOperationAdd(path_in_repo=".gitattributes", path_or_fileobj=rules)
        head = api.create_commit(**ARGS, revision="main", parent_commit=head,
            operations=[op], commit_message="Track Roman FITS, Parquet metadata and gallery via Xet").oid
        print("Committed binary tracking rules", head, flush=True)

    # Keep a partial release identifiable even if a later data batch fails.
    current = remote_bytes("README.md")
    if len(current.strip()) <= 32 or b"<!-- roman-upload-in-progress -->" in current:
        draft = readme.read_text(encoding="utf-8").replace(
            "# Roman WFI · Multimodal Universe\n",
            "# Roman WFI · Multimodal Universe\n\n"
            "<!-- roman-upload-in-progress -->\n"
            "> **Partial upload.** Statistics describe the full source catalog. "
            "Some sky partitions and HATS margins are still missing on the Hub. "
            "Wait for the verified release before performing population analyses.\n",
            1).replace(f"[SHA-256 manifest]({URL}/blob/main/SHA256SUMS)", "Checksums pending").replace(
                f"[Reuse notice]({URL}/blob/main/LICENSE)", "").encode()
        ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(p))
               for k, p in files.items() if k.startswith("gallery/") and k not in done]
        if current != draft:
            ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=draft))
        if ops:
            state.update(stage="publishing preliminary card")
            head = api.create_commit(**ARGS, revision="main", parent_commit=head,
                operations=ops, commit_message="Document partial Roman upload with full-sample statistics").oid
            print("Preliminary card published", head, flush=True)
    return head


def priority(key):
    if key.endswith(".fits"):
        return 0
    if key.endswith(("/_metadata", "/_common_metadata")):
        return 1
    if key.startswith("hats/roman_wfi/"):
        return 2
    return 3


def publish(files, readme):
    token = get_token()
    require(token, "Log in with hf auth login first")
    api = HfApi(endpoint="https://huggingface.co", token=token)
    if "write" in inspect.signature(api.auth_check).parameters:
        api.auth_check(**ARGS, write=True)
    else:
        api.auth_check(**ARGS)
    cache = WORK / "hashes.json"
    hashes = json.loads(cache.read_text()) if cache.exists() else {}
    sig = {k: fingerprint(p) for k, p in files.items()}
    total = sum(v[0] for v in sig.values())
    start = time.monotonic()
    sent = 0

    def tree():
        head = api.repo_info(**ARGS, revision="main").sha
        items = {f.path: f for f in api.list_repo_tree(**ARGS, recursive=True, revision=head)
                 if hasattr(f, "blob_id")}
        extra = [k for k in items if k.startswith(PREFIX) and k not in files]
        require(not extra, f"Unexpected remote HATS files: {extra[:3]}")
        return head, items

    def progress(done, phase):
        verified = sum(sig[k][0] for k in done)
        speed = sent / max(time.monotonic() - start, 1)
        state.update(stage=phase, verified=len(done), files=len(files),
                     GB=round(verified/1e9, 2), total_GB=round(total/1e9, 2),
                     pct=round(100*verified/total, 3), MB_s=round(speed/1e6, 2),
                     eta_h=round((total-verified)/speed/3600, 2) if speed else None)
        print(state, flush=True)

    def verify(items):
        done = set()
        for k, p in files.items():
            f = items.get(k)
            if f is None:
                continue
            if hashes.get(k, [None])[0] != sig[k]:
                state.update(stage="checking remote", current=k)
                with p.open("rb") as stream:
                    hashes[k] = [sig[k], hashlib.file_digest(stream, "sha256").hexdigest()]
                if len(done) % 25 == 0:
                    save(cache, hashes)
            require(matches(f, p, hashes[k][1]), f"Conflict at {k}. No overwrite.")
            done.add(k)
        save(cache, hashes)
        return done

    state.update(stage="listing Hub")
    head, items = tree()
    done = verify(items)
    if len(done) < len(files):
        new_head = prepare_hub(api, head, items, files, readme, done)
        if new_head != head:
            head, items = tree()
            require(head == new_head, "Hub changed concurrently. Restart to recheck.")
            done = verify(items)
        files = dict(sorted(files.items(), key=lambda pair: priority(pair[0])))
    progress(done, "resume")
    failures = 0
    while len(done) < len(files):
        ops = []
        size = 0
        for k, p in files.items():
            if k in done:
                continue
            if ops and priority(k) != priority(ops[0].path_in_repo):
                break
            state.update(stage="hashing", current=k)
            require(fingerprint(p) == sig[k], f"Source changed {k}")
            op = CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(p))
            hashes[k] = [sig[k], op.upload_info.sha256.hex()]
            ops.append(op)
            size += sig[k][0]
            if size >= 40_000_000_000 or len(ops) >= 80:
                break
        save(cache, hashes)
        keys = [op.path_in_repo for op in ops]
        state.update(stage="uploading", current=f"{len(keys)} files, {size/1e9:.2f} GB")
        print(state, flush=True)
        try:
            commit = api.create_commit(**ARGS, revision="main", parent_commit=head,
                operations=ops, num_threads=4,
                commit_message=f"Roman WFI transfer · {len(done)+len(keys)}/{len(files)} files")
            head = commit.oid
            state.update(stage="verifying batch")
            got = {f.path: f for f in api.get_paths_info(**ARGS, paths=keys, revision=head)}
            for k in keys:
                require(fingerprint(files[k]) == sig[k] and
                        matches(got[k], files[k], hashes[k][1]), f"Verification failed {k}")
            sent += size
            done.update(keys)
            failures = 0
            progress(done, "verified batch")
        except Exception as exc:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            if failures >= 4 or isinstance(exc, RuntimeError) or code in (400,401,402,403,404,409,412,413):
                raise
            failures += 1
            state.update(stage=f"retry {failures} after {type(exc).__name__}")
            print(state, flush=True)
            time.sleep(30 * 2**(failures-1))
            head, items = tree()
            done = verify(items)
            progress(done, "resuming")

    state.update(stage="full remote audit")
    head, items = tree()
    require(verify(items) == set(files), "Incomplete remote collection")
    require(all(fingerprint(p) == sig[k] for k, p in files.items()), "Changed local collection")
    manifest = WORK / "SHA256SUMS"
    manifest.write_text("".join(f"{hashes[k][1]}  {k}\n" for k in sorted(files)))
    notice = WORK / "LICENSE"
    notice.write_text(RIGHTS, encoding="utf-8")
    if "LICENSE" in items:
        require(matches(items["LICENSE"], notice, hashlib.sha256(notice.read_bytes()).hexdigest()),
                "Existing LICENSE differs. Review before publishing.")
    docs = {"README.md": readme, "SHA256SUMS": manifest, "LICENSE": notice}
    operations = []
    for k, p in docs.items():
        if k not in items or not matches(items[k], p, hashlib.sha256(p.read_bytes()).hexdigest()):
            operations.append(CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(p)))
    if operations:
        head = api.create_commit(**ARGS, parent_commit=head, revision="main",
            commit_message="Publish verified Roman WFI commissioning sample and gallery",
            operations=operations).oid
    remote = {f.path: f for f in api.get_paths_info(**ARGS, paths=list(docs), revision=head)}
    for k, p in docs.items():
        require(matches(remote[k], p, hashlib.sha256(p.read_bytes()).hexdigest()), k)
    state.update(stage="COMPLETE", revision=head, url=URL)
    save(WORK / "published.json", state)


def main():
    worker = threading.Thread(target=heartbeat, daemon=True)
    worker.start()
    try:
        state.update(stage="inventory")
        files, parts, config = inventory()
        stats = statistics(parts)
        readme = WORK / "README.md"
        readme.write_text(enhance(card(files, config, stats)), encoding="utf-8")
        state.update(total_GB=round(sum(p.stat().st_size for p in files.values())/1e9, 2))
        if os.environ.get("ROMAN_HF_PREVIEW") == "1":
            state.update(stage="PREVIEW ONLY", card=str(readme))
        else:
            publish(files, readme)
    except BaseException as e:
        state.update(stage="FAILED", error=type(e).__name__)
        raise
    finally:
        stop.set()
        worker.join()
        save(WORK / "status.json", state)
        print(state, flush=True)


if __name__ == "__main__":
    main()
