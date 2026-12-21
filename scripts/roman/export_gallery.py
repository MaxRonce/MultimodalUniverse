"""Export a stratified visual QA sample from the primary Roman HATS catalog, read-only."""

import argparse
import csv
import html
import random
import re
import shutil
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

BASE = Path("/mnt/ceph/users/polymathic")
ROOTS = [
    BASE / "MultimodalUniverse_v1.6/MMU_Roman_WFI",
    BASE / "mronceray/roman/quality/hats/roman_wfi",
]
BANDS = "f062 f087 f106 f129 f146 f158 f184 f213".split()
EDGES = [3, 5, 10, 20, 30, 50, 100, np.inf]
LABELS = ["03-05", "05-10", "10-20", "20-30", "30-50", "50-100", "100+"]
Y, X = np.indices((160, 160))
R = np.hypot(X - 79.5, Y - 79.5) * 0.055
SKY = (R >= 2.4) & (R <= 2.8)
APER = R <= 1
SHELL = (R[APER] * 20).astype(int).clip(0, 19)
FONT = Path(matplotlib.get_data_path()) / "fonts/ttf"


def partitions(roots):
    for root in roots * 2:
        primary = root / "roman_wfi/dataset"
        if primary.is_dir():
            paths = [p.relative_to(root) for p in primary.glob("Norder=*/Dir=*/Npix=*.parquet")]
            if primary.is_dir() and paths:
                return sorted(paths)
    raise FileNotFoundError("Cannot locate primary Roman HATS partitions")


def open_part(roots, path):
    # The publisher can atomically rename the collection while this job runs.
    for root in roots * 2:
        try:
            return (root / path).open("rb")
        except FileNotFoundError:
            continue
    raise FileNotFoundError(path)


def radius(flux, valid):
    if not valid[APER].all() or valid[SKY].sum() < SKY.sum() / 2:
        return None
    bg = np.median(flux[SKY & valid])
    curve = np.cumsum(np.bincount(SHELL, weights=flux[APER].astype(float) - bg, minlength=20))
    if not np.isfinite(curve).all() or curve[-1] <= 0:
        return None
    half = curve[-1] / 2
    i = int(np.flatnonzero(curve >= half)[0])
    prev = curve[i - 1] if i else 0
    return float((i + (half - prev) / (curve[i] - prev)) * 0.05)


def cube(image, key, i):
    values = image.field(key)[i].values
    a = values.flatten().flatten().to_numpy(zero_copy_only=False)
    return a.reshape(len(BANDS), 160, 160)


def sample(roots, tmp, ref, target, rng):
    files = partitions(roots)
    rng.shuffle(files)
    groups = [[] for _ in LABELS]
    seen = set()
    cols = [
        "object_id",
        "ra",
        "dec",
        "image",
        "band_present",
        "image_zeropoint",
        "aperture_flux_" + ref,
    ] + ["snr_" + b for b in BANDS]
    j = BANDS.index(ref)
    for k, path in enumerate(files, 1):
        with open_part(roots, path) as stream:
            pf = pq.ParquetFile(stream)
            order = list(range(pf.num_row_groups))
            rng.shuffle(order)
            # Bound how much one spatial partition contributes. No all-sky image scan.
            read = 0
            for batch in pf.iter_batches(
                batch_size=16, row_groups=order, columns=cols, use_threads=False
            ):
                image = batch.column("image")
                for i in rng.sample(range(len(batch)), len(batch)):

                    def val(key):
                        return batch.column(key)[i].as_py()

                    sn = val("snr_" + ref)
                    flux = val("aperture_flux_" + ref)
                    if (
                        sn is None
                        or flux is None
                        or not np.isfinite([sn, flux]).all()
                        or sn < 3
                        or flux <= 0
                    ):
                        continue
                    g = int(np.searchsorted(EDGES, sn, side="right") - 1)
                    ident = val("object_id")
                    if len(groups[g]) >= target or ident in seen:
                        continue
                    bands = [b.lower() for b in image.field("band")[i].as_py()]
                    if bands != BANDS:
                        raise ValueError(f"Unexpected bands {bands}")
                    present = np.array(val("band_present"), dtype=bool)
                    scales = np.array(image.field("scale")[i].as_py(), dtype=float)
                    if not present[j] or not np.isclose(scales[j], 0.055):
                        continue
                    data = cube(image, "flux", i)
                    mask = cube(image, "mask", i)
                    ivar = cube(image, "ivar", i)
                    if not np.array_equal(mask, ivar > 0):
                        raise ValueError("Invalid HATS mask convention")
                    r = radius(data[j], mask[j])
                    if r is None:
                        continue
                    seen.add(ident)
                    snrs = np.array([val("snr_" + b) for b in BANDS], dtype=float)
                    mag = 31.4 - 2.5 * np.log10(flux)
                    tag = f"obj_{len(seen):05d}"
                    np.savez(
                        tmp / (tag + ".npz"),
                        flux=data,
                        ivar=ivar,
                        valid=mask,
                        band=BANDS,
                        band_present=present,
                        scale_arcsec=scales,
                        zeropoint_ab=val("image_zeropoint"),
                        snr=snrs,
                        object_id=ident,
                        ra=val("ra"),
                        dec=val("dec"),
                    )
                    groups[g].append(
                        dict(
                            file=tag,
                            object_id=ident,
                            ra=val("ra"),
                            dec=val("dec"),
                            reference=ref,
                            snr_bin=LABELS[g],
                            snr=sn,
                            mag_ab=mag,
                            r50_arcsec=r,
                            bands=" ".join(b for b, p in zip(BANDS, present) if p),
                            **{f"snr_{b}": v for b, v in zip(BANDS, snrs)},
                        )
                    )
                read += len(batch)
                if read >= 16 or all(len(a) >= target for a in groups):
                    break
        if k == 1 or k % 10 == 0:
            print(
                f"Partitions sampled {k}/{len(files)} | candidates per S/N bin {[len(a) for a in groups]}",
                flush=True,
            )
        if all(len(a) >= target for a in groups):
            break
    return groups


def thumbnail(a, valid):
    good = valid & np.isfinite(a)
    bg = a[good & SKY] if (good & SKY).sum() > 30 else a[good]
    if not len(bg):
        return Image.new("RGB", (160, 160), "#172132")
    med = np.median(bg)
    sigma = max(float(1.4826 * np.median(np.abs(bg - med))), 1e-10)
    z = np.arcsinh((a.astype(float) - med) / (2 * sigma))
    high = max(2.5, np.percentile(z[good & (R <= 1.5)], 99.7) if (good & (R <= 1.5)).any() else 0)
    gray = np.clip((z + 0.65) / (high + 0.65) * 255, 0, 255)
    rgb = np.repeat(np.where(good, gray, 0).astype("uint8")[:, :, None], 3, axis=2)
    rgb[~good] = [23, 33, 50]
    return Image.fromarray(rgb[::-1])


def sheet(rows, out, title, filename, ref):
    im = Image.new("RGB", (1584, 150 + 188 * len(rows)), "#09111d")
    draw = ImageDraw.Draw(im)

    def label(x, y, t, size=15, color="#e7edf7", bold=False):
        font = ImageFont.truetype(
            str(FONT / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size
        )
        draw.text((x, y), t, font=font, fill=color)

    label(22, 12, "ROMAN  /  WFI      " + title, 24, bold=True)
    label(
        22,
        51,
        f'{ref.upper()}   |   S/N and AB mag within 0.4"   |   apparent R50 within 1"   |   8.8" field   |   independent asinh stretches   |   dash = no coverage',
        15,
        "#a3b8cd",
    )
    for j, b in enumerate(BANDS):
        label(237 + 168 * j, 86, b.upper(), 16, "#61e4cf" if b == ref else "#e7edf7", True)
    for i, row in enumerate(rows):
        y = 120 + 188 * i
        label(18, y + 12, row["object_id"], 14, bold=True)
        label(18, y + 48, f"S/N   {row['snr']:.1f}", 18, "#61e4cf", True)
        label(18, y + 81, f"AB     {row['mag_ab']:.2f}", 16)
        label(18, y + 110, f'R50   {row["r50_arcsec"]:.2f}"', 16)
        label(18, y + 142, f"{row['mag_group']} / {row['size_group']}", 13, "#a3b8cd")
        with np.load(out / (row["file"] + ".npz")) as f:
            data, mask = f["flux"], f["valid"]
            for j, p in enumerate(f["band_present"]):
                x = 226 + j * 168
                if p:
                    im.paste(thumbnail(data[j], mask[j]), (x, y))
                    sn = f["snr"][j]
                    label(
                        x + 5,
                        y + 161,
                        f"S/N {sn:.1f}" if np.isfinite(sn) else "S/N n/a",
                        13,
                        "#a3b8cd",
                    )
                else:
                    draw.rectangle((x, y, x + 159, y + 159), fill="#111c29")
                    label(x + 72, y + 65, "—", 18, "#708297")
    im.save(out / filename)


def export(groups, tmp, out, ref, n, rng):
    selected = []
    page = [
        '<meta charset="utf-8"><title>Roman WFI</title><style>body{background:#09111d;color:#eef;font:16px sans-serif;max-width:1584px;margin:auto;padding:20px}a{color:#61e4cf}img{width:100%}summary{cursor:pointer;padding:12px}</style>',
        f'<h1>Roman WFI · {ref.upper()}</h1><p>Visual sample from shuffled sky partitions. Magnitude thirds within each S/N bin, size thirds within each magnitude group. R50 is a first half-flux crossing within 1 arcsec, without PSF correction or deblending. Noise, neighbours and masking can bias it. Each panel has its own contrast.</p><a href="selection.csv">Selection CSV</a>',
    ]
    for label, rows in zip(LABELS, groups):
        if len(rows) < 9 * n:
            raise RuntimeError(f"S/N {label}: only {len(rows)} usable candidates; need {9 * n}")
        page.append(f"<h2>S/N {label}</h2>")
        bins = []
        for m, mg in zip(
            ("bright", "middle", "faint"),
            np.array_split(sorted(rows, key=lambda a: a["mag_ab"]), 3),
        ):
            for s, sg in zip(
                ("small", "medium", "large"),
                np.array_split(sorted(mg, key=lambda a: a["r50_arcsec"]), 3),
            ):
                subset = rng.sample(list(sg), n)
                for row in subset:
                    row.update(mag_group=m, size_group=s)
                    name = row["file"] + ".npz"
                    shutil.move(str(tmp / name), str(out / name))
                selected.extend(subset)
                bins.append(subset)
                filename = f"snr_{label}_{m}_{s}.png"
                title = f"S/N {label}   /   {m}   /   {s}"
                sheet(subset, out, title, filename, ref)
                links = " &nbsp; ".join(
                    f'<a href="{r["file"]}.npz">{html.escape(r["object_id"])}</a>' for r in subset
                )
                page.append(
                    f'<details><summary>{title}</summary><img loading="lazy" src="{filename}">{links}</details>'
                )
        preview = [b[0] for b in bins] + [bins[4][1]]
        filename = f"overview_{label}.png"
        sheet(preview, out, f"S/N {label}   /   overview", filename, ref)
        page.append(f'<img loading="lazy" src="{filename}">')
        print("Rendered S/N", label, flush=True)
    with (out / "selection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=selected[0].keys())
        writer.writeheader()
        writer.writerows(selected)
    (out / "index.html").write_text("\n".join(page), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ref", choices=BANDS, default="f158")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--collection", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        tmp = Path(temp)
        groups = sample([args.collection] if args.collection else ROOTS, tmp, args.ref, 135, rng)
        print("Rendering", list(map(len, groups)), flush=True)
        export(groups, tmp, args.out, args.ref, 10, rng)
    import zipfile

    with zipfile.ZipFile(args.out / "gallery.zip", "x") as z:
        page = (args.out / "index.html").read_text(encoding="utf-8")
        z.writestr("index.html", re.sub(r'<a href="[^"]+\.npz">([^<]+)</a>', r"\1", page))
        for path in sorted(args.out.glob("*.png")) + [args.out / "selection.csv"]:
            z.write(path, path.name)
    print("Done", args.out, flush=True)
