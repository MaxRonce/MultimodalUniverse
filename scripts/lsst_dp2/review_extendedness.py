"""Compare Rubin extendedness classifiers on matched magnitude bins, not on the filtered HATS."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
import os
from pathlib import Path
import random
import sqlite3

GROUPS = ("Both extended", "i only", "griz only", "Neither")
MAGS = range(18, 23)
BANDS = "ugrizy"
N = 20
SEED = 42


def classify(mag, i, score):
    import math

    if not (
        18 <= mag < 23 and i in (0, 1) and math.isfinite(score) and 0 <= score <= 1
    ):
        return None
    return int(mag), (0 if i == 1 else 2) + int(score < 0.8)


def mirrors(base):
    result = {}
    for i in range(7):
        root = base / ("lsst_dp2_raw" + (f"_ext{i:02}" if i else ""))
        db = (root / "download_manifest.sqlite").resolve(strict=True)
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
            for t, p in con.execute(
                "SELECT tract,patch FROM coadds WHERE status='complete' AND band='i'"
            ):
                if (t, p) in result:
                    raise ValueError(f"Overlapping mirror patches: {t}/{p}")
                result[t, p] = db
    return result


def candidates(out, keys, index):
    import numpy as np
    from scripts.lsst_dp2.query_dense_patch_catalog import (
        DEFAULT_TAP_URL,
        _authenticated_tap,
        patch_predicate,
        run_async_query,
    )

    cols = (
        "objectId",
        "tract",
        "patch",
        "coord_ra",
        "coord_dec",
        "i_cModelMag",
        "i_extendedness",
        "griz_model_extendedness",
    )
    query = (
        f"SELECT {', '.join(cols)} FROM dp2.Object AS obj WHERE {patch_predicate(keys)} "
        "AND i_cModelMag >= 18 AND i_cModelMag < 23"
    )
    cache = out / f"candidates-{index}.json"
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved["query"] != query:
            raise ValueError("Different inventory, choose a new output directory")
        return saved["rows"]
    service = _authenticated_tap(DEFAULT_TAP_URL, os.environ["RSP_TOKEN"])
    tab = run_async_query(service, query, 2000000, 3, 10)
    names = {name.lower(): name for name in tab.colnames}
    rows = []
    for values in zip(*(tab[names[c.lower()]] for c in cols), strict=True):
        if any(np.ma.is_masked(v) for v in values):
            continue
        oid, t, p, ra, dec, mag, i, score = values
        if classify(mag, i, score) is None or not np.isfinite([ra, dec]).all():
            continue
        rows.append(
            [
                str(int(oid)),
                int(t),
                int(p),
                float(ra),
                float(dec),
                float(mag),
                int(i),
                float(score),
            ]
        )
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(query=query, rows=rows)))
    tmp.replace(cache)
    return rows


def render(out, row, planes):
    import numpy as np
    from PIL import Image, ImageDraw

    oid, t, p, ra, dec, mag, i, score = row
    m, g = classify(mag, i, score)
    # One linear flux scale per source, shared across all available bands.
    # A robust central high percentile avoids setting white from a distant neighbor.
    highs = []
    for f, valid in planes.values():
        core = f[65:95, 65:95][valid[65:95, 65:95]]
        if core.size:
            highs.append(np.percentile(core, 99.5))
    f, valid = planes["i"]
    high = max([1.0e-6, np.percentile(f[valid], 95), *highs])
    panel = Image.new("RGB", (6 * 164, 210), "#101318")
    draw = ImageDraw.Draw(panel)
    draw.text(
        (6, 3),
        f"{GROUPS[g]}    i = {mag:.2f}    i_ext = {i}    griz = {score:.3f}    ID {oid}",
        fill="white",
    )
    for j, b in enumerate(BANDS):
        x = j * 164 + 2
        draw.text((x + 76, 23), b, fill="white")
        if b not in planes or not planes[b][1].any():
            draw.text((x + 43, 114), "No coverage", fill="#acb4bf")
            continue
        f, valid = planes[b]
        pixels = (255 * np.clip(f / high, 0, 1)).astype("uint8")
        rgb = np.repeat(pixels[:, :, None], 3, axis=2)
        rgb[~valid] = [32, 43, 59]
        panel.paste(Image.fromarray(rgb[::-1]), (x, 44))
    panel.save(out / f"{oid}.png")
    return dict(
        id=oid,
        group=g,
        mag_bin=m,
        mag=mag,
        i=i,
        score=score,
        tract=t,
        patch=p,
        bands="".join(b for b in BANDS if b in planes and planes[b][1].any()),
        white_njy=float(high),
    )


def extract(out, rows, db):
    from scripts.lsst_dp2.coadd import make_stamp, open_maskedimage

    t, p = rows[0][1:3]
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
        paths = dict(
            con.execute(
                "SELECT band,output_path FROM coadds WHERE tract=? AND patch=? AND status='complete'",
                (t, p),
            )
        )
    chosen = {}
    for b in "iugrzy":
        if b not in paths or (b != "i" and not chosen):
            continue
        with open_maskedimage(paths[b]) as coadd:
            for row in rows:
                oid = row[0]
                if b != "i" and oid not in chosen:
                    continue
                f, _, valid, _ = make_stamp(coadd, row[3], row[4])
                if b == "i":
                    if not valid[79:81, 79:81].all():
                        continue
                    chosen[oid] = {}
                chosen[oid][b] = (f, valid)
    return [render(out, row, chosen[row[0]]) for row in rows if row[0] in chosen]


def sheets(out, items):
    from PIL import Image, ImageDraw

    panels = defaultdict(list)
    for r in items:
        panels[r["mag_bin"], r["group"]].append(r)
    for m in MAGS:
        board = Image.new("RGB", (4 * 170, 5 * 197 + 60), "#101318")
        draw = ImageDraw.Draw(board)
        draw.text(
            (6, 5),
            f"Rubin DP2    |    i band    |    {m} <= i < {m + 1}    |    160 x 160 px",
            fill="white",
        )
        for g, label in enumerate(GROUPS):
            x = 170 * g + 5
            draw.text((x, 33), label, fill="#81d8cb")
            for k, r in enumerate(panels[m, g][:5]):
                y = 55 + k * 197
                with Image.open(out / (r["id"] + ".png")) as im:
                    board.paste(im.crop((494, 44, 654, 204)), (x, y))
                draw.text(
                    (x, y + 163),
                    "i %.2f   griz %.3f" % (r["mag"], r["score"]),
                    fill="white",
                )
        board.save(out / f"compare-{m}.png")


def build(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "gallery.json").exists():
        raise SystemExit(
            "Complete gallery already exists; use upload or a new directory"
        )
    dbs = mirrors(args.raw)
    rng = random.Random(SEED)
    keys = sorted(dbs)
    rng.shuffle(keys)
    cells = {(m, g): [] for m in MAGS for g in range(4)}
    seen = set()
    for idx in range(8):
        batch = keys[idx * 64 : (idx + 1) * 64]
        if not batch:
            break
        pool = defaultdict(list)
        for row in candidates(out, batch, idx):
            if row[0] not in seen:
                pool[classify(*row[5:])].append(row)
                seen.add(row[0])
        for rows in pool.values():
            rows.sort(key=lambda r: r[0])
            rng.shuffle(rows)
        while True:
            patches = defaultdict(list)
            for cell, items in cells.items():
                for _ in range(min(N - len(items), len(pool[cell]))):
                    row = pool[cell].pop()
                    patches[tuple(row[1:3])].append(row)
            if not patches:
                break
            for k, (key, rows) in enumerate(patches.items(), 1):
                for item in extract(out, rows, dbs[key]):
                    cells[item["mag_bin"], item["group"]].append(item)
                if k % 10 == 0:
                    print(f"Batch {idx + 1}: {k}/{len(patches)} patches", flush=True)
        print("Filled cells:", {str(c): len(v) for c, v in cells.items()}, flush=True)
        if all(len(v) == N for v in cells.values()):
            break
    if not all(len(v) == N for v in cells.values()):
        raise SystemExit("Insufficient eligible candidates; no upload")
    items = [r for cell in cells.values() for r in cell]
    sheets(out, items)
    (out / "gallery.json").write_text(json.dumps(items, indent=2))
    print("READY:", len(items), "objects in", out)


def upload(args):
    if not args.authorized:
        raise SystemExit("Confirm restricted project access with --authorized")
    import wandb

    out = args.out
    items = json.loads((out / "gallery.json").read_text())
    if len({r["id"] for r in items}) != 400 or any(
        not r["id"].isdigit() for r in items
    ):
        raise ValueError("Invalid gallery")
    config = dict(
        seed=SEED,
        threshold=0.8,
        per_bin=N,
        selection="18 <= i < 23; both classifiers valid; central i 2x2 valid",
        rendering="linear 0 to per-object white_njy; masked pixels blue-grey; no smoothing",
    )
    with wandb.init(
        entity="maxronce-universit-de-tours",
        project="MMU_data",
        mode="online",
        name="Rubin DP2 - extendedness review",
        job_type="dataset-review",
        save_code=False,
        config=config,
        dir=str(out),
    ) as run:
        table = wandb.Table(
            columns=[
                "group",
                "mag_bin",
                "i_mag",
                "i_extendedness",
                "griz_score",
                "ugrizy_panel",
                "object_id",
                "bands",
                "white_njy",
            ]
        )
        for r in items:
            table.add_data(
                GROUPS[r["group"]],
                r["mag_bin"],
                r["mag"],
                r["i"],
                r["score"],
                wandb.Image(str(out / (r["id"] + ".png"))),
                r["id"],
                r["bands"],
                r["white_njy"],
            )
        run.log(
            {
                "review/objects": table,
                "review/i_band": [
                    wandb.Image(
                        str(out / f"compare-{m}.png"), caption=f"{m} <= i < {m + 1}"
                    )
                    for m in MAGS
                ],
            }
        )
        print("W&B:", run.url, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("build")
    gen.add_argument("--raw", type=Path, required=True)
    pub = sub.add_parser("upload")
    pub.add_argument("--authorized", action="store_true")
    for cmd in (gen, pub):
        cmd.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    (build if opts.command == "build" else upload)(opts)
