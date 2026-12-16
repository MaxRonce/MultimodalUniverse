"""Sample Rubin coadds and MMU HATS without writing to either dataset."""

import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np
import pyarrow.parquet as pq
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS

from scripts.lsst_dp2.common import BANDS, coadd_path, mask_plane_mapping
from scripts.lsst_dp2.coadd import MASK_PLANE_ALIASES


def plane(mapping, name):
    return next(
        (mapping[n] for n in MASK_PLANE_ALIASES.get(name, (name,)) if n in mapping),
        None,
    )


def sky(f, w, good):
    y, x = np.indices(f.shape)
    outer = good & (np.hypot(y - 79.5, x - 79.5) > 60)
    if outer.sum() < 1000:
        return None
    z = (f - np.median(f[outer])) * np.sqrt(w)
    v = z[outer]
    sigma = 1.482602 * np.median(np.abs(v - np.median(v)))
    if sigma <= 0:
        return None
    # Restrict extreme pairs for correlation only, not for the MAD.
    ok = outer & (np.abs(z - np.median(v)) < 5 * sigma)
    pair = ok[:, 1:] & ok[:, :-1]
    rho = (
        np.corrcoef(z[:, 1:][pair], z[:, :-1][pair])[0, 1]
        if pair.sum() > 100
        else np.nan
    )
    return int(outer.sum()), sigma, rho


def original(path, row):
    # Reconstruct each plane independently of make_stamp, including edge padding.
    with fits.open(path, memmap=True) as hdus:
        sci = next(h for h in hdus if h.name in ("IMAGE", "SCI", "SCIENCE"))
        var = next(h for h in hdus if h.name in ("VARIANCE", "VAR"))
        mask = hdus["MASK"]
        units = (sci.header.get("BUNIT"), var.header.get("BUNIT"))
        if units != ("nJy", "nJy2"):
            raise ValueError(f"Check FITS units {units}: {path}")
        mapping = mask_plane_mapping(hdus[0].header, sci.header, mask.header)
        pos = SkyCoord(row["ra"], row["dec"], unit="deg")

        def crop(hdu, fill):
            return Cutout2D(
                hdu.data,
                pos,
                (160, 160),
                wcs=WCS(sci.header),
                mode="partial",
                fill_value=fill,
                copy=True,
            ).data

        f = crop(sci, np.nan).astype(float)
        v = crop(var, np.nan).astype(float)
        bits = crop(mask, 0).astype(np.int32)
    bad = sum(
        1 << index
        for key in ("BAD", "SAT", "NO_DATA", "SUSPECT", "UNMASKEDNAN")
        if (index := plane(mapping, key)) is not None
    )
    valid = np.isfinite(f) & np.isfinite(v) & (v > 0) & ((bits & bad) == 0)
    return (f, v, bits, valid), mapping


def verify(raw, f, w, bits, mask):
    flux, var, flags, valid = raw
    for name, match in [
        ("mask_bits", np.array_equal(bits, flags)),
        ("mask", np.array_equal(mask, valid)),
        ("flux", np.allclose(f[valid], flux[valid], rtol=2e-6, atol=0)),
        ("ivar", np.allclose(w[valid] * var[valid], 1, rtol=2e-6, atol=0)),
        ("invalid weights", np.all(w[~valid] == 0)),
    ]:
        if not match:
            raise ValueError(f"FITS/HATS mismatch: {name}")


def audit(args):
    files = sorted((args.hats / "dataset").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(args.hats / "dataset")
    roots = [
        args.raw / ("lsst_dp2_raw" + (f"_ext{i:02}" if i else "")) for i in range(7)
    ]
    rng = random.Random(42)
    samples = {}
    checks = dict.fromkeys(BANDS, 0)
    map_errors = 0
    verified_pixels = 0
    max_error = 0.0
    with args.out.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "object_id",
                "band",
                "mask",
                "pixels",
                "sigma_mad",
                "rho_x",
                "fits_sigma_mad",
            ]
        )
        for k, path in enumerate(rng.sample(files, min(args.samples, len(files)))):
            with pq.ParquetFile(path) as pf:
                batch = next(
                    pf.iter_batches(
                        batch_size=1,
                        columns=["object_id", "tract", "patch", "ra", "dec", "image"],
                    )
                )
                row = batch.to_pylist()[0]
            im = row["image"]
            if tuple(im["band"]) != tuple(BANDS):
                raise ValueError(f"Unexpected band order: {path}")
            for j, band in enumerate(im["band"]):
                f, w, mask, bits = (
                    np.asarray(im[name][j], dtype=dtype)
                    for name, dtype in zip(
                        ("flux", "ivar", "mask", "mask_bits"), (float, float, bool, int)
                    )
                )
                if (
                    any(a.shape != (160, 160) for a in (f, w, mask, bits))
                    or not np.isfinite(w).all()
                    or not np.isfinite(f).all()
                    or not np.array_equal(mask, w > 0)
                    or (w < 0).any()
                ):
                    raise ValueError(
                        (row["object_id"], band, "invalid flux, mask or ivar")
                    )
                if not im["band_present"][j]:
                    if mask.any() or f.any() or bits.any():
                        raise ValueError(
                            (row["object_id"], band, "nonempty missing band")
                        )
                    continue
                mapping = json.loads(im["mask_plane_map"][j])
                raw = None
                if k < args.fits:
                    paths = [
                        coadd_path(root / "coadds", row["tract"], row["patch"], band)
                        for root in roots
                    ]
                    source = next((p for p in paths if p.is_file()), None)
                    if not source:
                        raise FileNotFoundError(paths)
                    raw, fits_mapping = original(source, row)
                    if mask.any():
                        product = w[mask] * raw[1][mask]
                        if not np.allclose(product, 1, rtol=2e-6, atol=0):
                            raise ValueError(
                                f"ivar * FITS variance mismatch: {source}, "
                                f"range={product.min()}..{product.max()}"
                            )
                        verified_pixels += product.size
                        max_error = max(max_error, float(np.max(np.abs(product - 1))))
                    if mapping != fits_mapping or any(
                        plane(fits_mapping, key) is None for key in ("SAT", "NO_DATA")
                    ):
                        map_errors += 1
                        if map_errors <= 3:
                            print(
                                f"Mask metadata mismatch: {source} FITS={fits_mapping} "
                                f"HATS={mapping}",
                                flush=True,
                            )
                        mapping = fits_mapping
                    try:
                        verify(raw, f, w, bits, mask)
                    except ValueError as exc:
                        print(
                            f"Checked ivar on {verified_pixels:,} stored valid pixels; "
                            f"max abs(ivar * variance - 1)={max_error:.3g}",
                            flush=True,
                        )
                        raise ValueError((row["object_id"], source, str(exc))) from exc
                    checks[band] += int(mask.any())
                reject = sum(
                    1 << index
                    for name in ("DETECTED", "DETECTED_NEGATIVE", "INTRP", "CR", "EDGE")
                    if (index := plane(mapping, name)) is not None
                )
                for label, good in [
                    ("valid", mask),
                    ("sky", mask & ((bits & reject) == 0)),
                ]:
                    result = sky(f, w, good)
                    if result:
                        ref = None
                        if raw is not None:
                            weights = np.divide(
                                1.0, raw[1], out=np.zeros_like(w), where=raw[3]
                            )
                            ref = sky(np.where(raw[3], raw[0], 0.0), weights, good)[1]
                        writer.writerow([row["object_id"], band, label, *result, ref])
                        samples.setdefault((band, label), []).append(result[1:])
            if (k + 1) % 10 == 0:
                print(f"{k + 1} partitions sampled", flush=True)
                stream.flush()
    print("FITS comparisons with valid pixels:", checks)
    print(
        f"Checked ivar on {verified_pixels:,} stored valid pixels; "
        f"max abs(ivar * variance - 1)={max_error:.3g}"
    )
    print("Mask metadata mismatches:", map_errors)
    for key, values in sorted(samples.items()):
        s, rho = np.asarray(values).T
        print(
            *key,
            "n=",
            len(s),
            "sigma p10/50/90=",
            np.round(np.percentile(s, [10, 50, 90]), 3),
            "rho_x=",
            round(np.nanmedian(rho), 3),
        )
    if map_errors:
        raise SystemExit("FAIL: check FITS and HATS mask metadata above")
    if not all(checks.values()) or any((b, "sky") not in samples for b in BANDS):
        raise SystemExit("Incomplete band coverage; increase --samples or --fits")
    print("PASS: sampled FITS to HATS conversion only; noise calibration not certified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--fits", type=int, default=20)
    parser.add_argument(
        "--raw", type=Path, required=True, help="Parent of lsst_dp2_raw and ext01..06"
    )
    parser.add_argument("--hats", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.fits <= args.samples:
        parser.error("Require 1 <= fits <= samples")
    audit(args)
