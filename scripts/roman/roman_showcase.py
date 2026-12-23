#!/usr/bin/env python3
"""Rusty: python roman_showcase.py --root DATA_ROOT --roman ROMAN_CATALOG [--limit 24]
Requires numpy scipy pyarrow matplotlib. Read-only inputs. Use a compute node.
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

BANDS = "062 087 106 129 146 158 184 213".split()
RAD = np.pi / 648000
NAMES = ["Euclid Q1", "JWST COSMOS-Web", "HST ACS", "HST WFC3"]
COLORS = ["#f1bc73", "#79d5cc", "#a4bcff", "#eb9fc0", "#dab9ff"]


def xyz(ra, dec):
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    return np.column_stack((np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)))


def files(root):
    paths = sorted((root / "dataset").rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No primary partitions in {root}/dataset")
    return paths


def columns(p, roman=False):
    pf = pq.ParquetFile(p)
    raw = pf.schema_arrow.names
    keys = {x.lower(): x for x in raw}

    def axis(k):
        for opt in (
            k,
            k + "_deg",
            k + "_obj",
            k + "_j2000",
            k + "j2000",
            "mer_" + k,
            "coord_" + k,
            "mer_catalogue_" + k,
        ):
            if opt in keys:
                return keys[opt]
        raise KeyError(f"{p}: {k} missing, columns: {raw[:35]}")

    cols = [axis("ra"), axis("dec")]
    if roman:
        cols += ["n_filters"] + ["snr_f" + x for x in BANDS if "snr_f" + x in keys]
    t = pf.read(columns=cols)
    return [t[k].to_numpy().astype(float) for k in cols]


def roman_index(paths):
    chunks = []
    for i, p in enumerate(paths):
        a, d, n, *s = columns(p, True)
        sn = (
            np.maximum(0, np.nan_to_num(np.stack(s), nan=0, posinf=0, neginf=0)).max(
                axis=0
            )
            if s
            else np.ones(len(a))
        )
        if not (np.isfinite(a + d) & (abs(d) <= 90)).all():
            raise ValueError(f"Bad coordinates in {p}")
        chunks.append(
            np.column_stack([a, d, n, sn, np.full(len(a), i), np.arange(len(a))])
        )
    return np.vstack(chunks)


def associate(tree, paths, radius):
    # Unique within the search circle in BOTH catalogues. All rows participate.
    seen = np.zeros(tree.n, dtype=np.int32)
    hits = {}
    total = 0
    for j, p in enumerate(paths):
        a, d = columns(p)
        good = np.flatnonzero(np.isfinite(a + d) & (abs(d) <= 90))
        total += len(good)
        if not len(good):
            continue
        x = xyz(a[good], d[good])
        bound = 2 * np.sin(radius * RAD / 2)
        dist, idx = tree.query(x, k=2, distance_upper_bound=bound, workers=2)
        near = np.flatnonzero(np.isfinite(dist[:, 0]))
        if not len(near):
            continue
        for group in tree.query_ball_point(x[near], bound):
            seen[group] += 1
        for k in near[~np.isfinite(dist[near, 1])]:
            r = int(idx[k, 0])
            hits[r] = (j, int(good[k]), float(2 * np.arcsin(dist[k, 0] / 2) / RAD))
    return {i: v for i, v in hits.items() if seen[i] == 1}, dict(
        valid_rows=total, roman_with_neighbor=int((seen > 0).sum())
    )


def pull(paths, requests):
    # Open only the required row groups and keep at most a few images in each Arrow batch.
    out = {}
    byfile = defaultdict(list)
    for i, (j, row, sep) in requests.items():
        byfile[int(j)].append((int(row), i, sep))
    for j, req in byfile.items():
        p = paths[j]
        pf = pq.ParquetFile(p)
        keys = {k.lower(): k for k in pf.schema_arrow.names}
        cols = [keys[x] for x in ("image", "object_id") if x in keys]
        if "image" not in keys:
            print("No image struct:", p, flush=True)
            continue
        offset = 0
        for g in range(pf.num_row_groups):
            end = offset + pf.metadata.row_group(g).num_rows
            wanted = {row - offset: (i, s) for row, i, s in req if offset <= row < end}
            offset = end
            if not wanted:
                continue
            b0 = 0
            for batch in pf.iter_batches(batch_size=8, row_groups=[g], columns=cols):
                for k in list(wanted):
                    if b0 <= k < b0 + len(batch):
                        i, s = wanted.pop(k)
                        record = batch.slice(k - b0, 1).to_pylist()[0]
                        out[i] = (
                            record[keys["image"]],
                            dict(
                                file=str(p),
                                row=offset - pf.metadata.row_group(g).num_rows + k,
                                object_id=str(record.get(keys.get("object_id"))),
                                separation_arcsec=s,
                            ),
                        )
                b0 += len(batch)
                if not wanted:
                    break
    return out


def planes(im):
    if not isinstance(im, dict) or not {"band", "flux", "scale"} <= set(im):
        return []
    result = []
    for k, b in enumerate(im["band"]):
        label = str(b).upper().split("/")[-1]
        z = np.asarray(im["flux"][k], float)
        scale = float(np.atleast_1d(im["scale"])[k])
        if z.ndim != 2 or not (0 < scale < 2):
            continue
        ok = np.isfinite(z)
        if im.get("ivar") is not None:
            ok &= np.asarray(im["ivar"][k], float) > 0
        elif im.get("mask") is not None:
            ok &= np.asarray(im["mask"][k], bool)
        yy, xx = np.indices(z.shape)
        rr = np.hypot(yy - (z.shape[0] - 1) / 2, xx - (z.shape[1] - 1) / 2) * scale
        central = rr < 0.45
        if not central.any() or ok[central].mean() < 0.85:
            continue
        bg = z[ok & (rr > 1.8)]
        if len(bg) < 20:
            continue
        sky = np.median(bg)
        noise = max(1e-20, 1.4826 * np.median(np.abs(bg - sky)))
        y = np.where(ok, z - sky, 0)
        peak = np.percentile(y[central], 95)
        if peak < 2 * noise:
            continue
        # Order known filters by wavelength, keep native resolution.
        m = re.search(r"F(\d{3})", label)
        wave = (
            int(m[1])
            if m
            else {"VIS": 70, "Y": 100, "J": 125, "H": 160}.get(label.split("_")[-1], k)
        )
        result.append((wave, label, y, scale, noise, peak, rr))
    return sorted(result, key=lambda t: t[0])


def quality(ps):
    # Prefer extended emission in the inner 2 arcsec over a single bright core.
    scores = []
    for _, _, z, scale, s, p, r in ps:
        inside = (r < 1.6) & (r > 0.32)
        area = np.sum(inside & (z > max(2 * s, 0.05 * p))) * scale**2
        scores.append(min(area, 2) * np.log1p(min(p / s, 150)) / (1 + abs(area - 1.1)))
    return max(scores, default=0)


def render(ps):
    chosen = [ps[0], ps[len(ps) // 2], ps[-1]] if len(ps) >= 3 else ps
    if len({(x[2].shape, x[3]) for x in chosen}) != 1:
        chosen = [max(ps, key=lambda x: x[5] / x[4])]
    # Per-band asinh for display only. No sharpening or synthesized structure.
    channels = []
    for _, _, z, scale, s, p, r in chosen:
        hi = max(np.percentile(z[r < 1.65], 99.85), p, 5 * s)
        soft = max(1.7 * s, hi / 45)
        channels.append(
            np.clip(np.arcsinh(np.maximum(z, 0) / soft) / np.arcsinh(hi / soft), 0, 1)
        )
    if len(channels) == 1:
        rgb = np.stack(channels * 3, -1)
    elif len(channels) == 2:
        rgb = np.stack([channels[1], (channels[0] + channels[1]) / 2, channels[0]], -1)
    else:
        rgb = np.stack(channels[::-1], -1)
    return rgb, chosen[0][3], "  ·  ".join(x[1] for x in chosen)


def page(row, panels, rank):
    n = len(panels)
    fig = plt.figure(figsize=(max(8, n * 3.65), 5.25), facecolor="#091221")
    fig.text(
        0.035,
        0.91,
        "One galaxy candidate, multiple views"
        if n > 1
        else "Roman WFI   /   Galaxy candidate",
        fontsize=18,
        color="white",
        weight="bold",
    )
    fig.text(
        0.036,
        0.847,
        f"ICRS   {row[0]:.7f}°   {row[1]:+.7f}°      /      4.2″ field per panel      /      Candidate {rank:02d}",
        color="#b7c8dd",
        fontsize=10,
    )
    for j, (name, ps) in enumerate(panels.items()):
        rgb, s, labels = render(ps)
        h, w = rgb.shape[:2]
        ax = fig.add_axes([0.03 + j * 0.94 / n, 0.18, 0.91 / n, 0.588])
        ax.imshow(
            rgb,
            origin="lower",
            extent=(-w * s / 2, w * s / 2, -h * s / 2, h * s / 2),
            interpolation="bilinear",
        )
        ax.set(xlim=(-2.1, 2.1), ylim=(-2.1, 2.1))
        ax.axis("off")
        ax.set_title(name, loc="left", color=COLORS[j], fontsize=12, weight="bold")
        ax.plot([-1.85, -0.85], [-1.82] * 2, lw=2, c="white")
        ax.text(-0.72, -1.89, "1″", color="white", fontsize=9)
        ax.text(0, -0.085, labels, transform=ax.transAxes, color="white", fontsize=9)
    fig.text(
        0.035,
        0.038,
        "Short to long wavelength   /   Independent asinh stretches   /   Native orientations and PSFs   /   Inspect associations before publication",
        color="#b7c8dd",
        fontsize=8,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--roman", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("roman-preview"))
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--radius", type=float, default=0.4)
    args = parser.parse_args()
    if args.limit < 1 or not 0 < args.radius <= 2:
        parser.error("Invalid limit or radius")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    base = args.root / "MultimodalUniverse_v1.6"
    roots = [base / "euclid_aion2_training/euclid/euclid"] + [
        base / n / n for n in ("cosmos", "candels_acs", "candels_wfc3")
    ]
    roman = files(args.roman)
    data = roman_index(roman)
    tree = cKDTree(xyz(data[:, 0], data[:, 1]))
    print("Roman:", len(data), flush=True)
    stats = dict(roman=len(data), radius_arcsec=args.radius)
    cats = {}
    for name, root in zip(NAMES, roots):
        try:
            paths = files(root)
            hits, info = associate(tree, paths, args.radius)
            cats[name] = (paths, hits)
            stats[name] = dict(**info, unique_pairs=len(hits))
        except (OSError, ValueError, KeyError) as e:
            stats[name] = dict(error=str(e))
        print(name, stats[name], flush=True)
        (out / "counts.json").write_text(json.dumps(stats, indent=2))
    hits = [set(cats[n][1]) if n in cats else set() for n in NAMES]
    pool = set.union(*hits)
    stats["Roman_JWST_HST"] = len(hits[1] & (hits[2] | hits[3]))
    stats["Roman_Euclid_JWST"] = len(hits[0] & hits[1])
    (out / "counts.json").write_text(json.dumps(stats, indent=2))
    if not pool:
        print("No unique matches found. Check counts.json for missing catalogues.")
        return

    def priority(i):
        e, j, a, w = [i in h for h in hits]
        return (
            int(j) + int(a or w) + int(e),
            int(a) + int(w),
            min(data[i, 2], 3),
            min(data[i, 3], 400),
            -i,
        )

    order = sorted(pool, key=priority, reverse=True)
    with (out / "matches.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "ra_deg",
                "dec_deg",
                "roman_partition",
                "roman_row",
                "n_filters",
                "max_snr",
            ]
            + [n + "_arcsec" for n in NAMES]
        )
        for i in order:
            a, d, n, s, j, k = data[i]
            writer.writerow(
                [a, d, roman[int(j)], int(k), int(n), s]
                + [
                    cats[name][1][i][2] if i in h else ""
                    for name, h in zip(NAMES, hits)
                ]
            )
    # Reserve room for Euclid even if another field has more surveys.
    subset = sorted(hits[0], key=priority, reverse=True)[: args.limit // 3] + order
    ids = list(dict.fromkeys(subset))[: args.limit]
    fetched = pull(roman, {i: (data[i, 4], data[i, 5], 0.0) for i in ids})
    views = {i: {"Roman WFI": planes(im)} for i, (im, _) in fetched.items()}
    manifest = {i: {"Roman WFI": meta} for i, (_, meta) in fetched.items()}
    for name, (paths, links) in cats.items():
        for i, (im, meta) in pull(
            paths, {i: links[i] for i in ids if i in links}
        ).items():
            manifest[i][name] = meta
            ps = planes(im)
            if ps:
                views[i][name] = ps
    valid = [i for i in ids if views[i]["Roman WFI"] and len(views[i]) > 1]
    valid.sort(
        key=lambda i: (len(views[i]) >= 3, quality(views[i]["Roman WFI"])), reverse=True
    )
    if not valid:
        print(
            "No suitable multi-panel candidate. Inspect matches.csv and increase --limit."
        )
        return
    with PdfPages(out / "candidates.pdf") as pdf:
        for rank, i in enumerate(valid, 1):
            fig = page(data[i], views[i], rank)
            pdf.savefig(fig)
            if rank <= 5:
                fig.savefig(out / f"candidate-{rank:02d}.png", dpi=200)
            plt.close(fig)
            manifest[i]["ra_dec_deg"] = data[i, :2].tolist()
            manifest[i]["shown"] = list(views[i])
    (out / "provenance.json").write_text(
        json.dumps([manifest[i] for i in valid], indent=2)
    )
    print(
        "Review:",
        out / "candidates.pdf",
        len(valid),
        "candidates. Confirm centroids, orientation, masks, credits and release terms before sharing.",
    )


if __name__ == "__main__":
    main()
