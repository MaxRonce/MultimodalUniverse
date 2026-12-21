"""Upload a complete Roman gallery to W&B without reading HATS or the science cubes."""

import argparse
import csv
import math
import os
from collections import defaultdict
from itertools import product
from pathlib import Path

from PIL import Image

BANDS = "f062 f087 f106 f129 f146 f158 f184 f213".split()
BINS = ("03-05", "05-10", "10-20", "20-30", "30-50", "50-100", "100+")
GROUPS = list(product(("bright", "middle", "faint"), ("small", "medium", "large")))


def read_gallery(folder):
    with (folder / "selection.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        groups[row["snr_bin"], row["mag_group"], row["size_group"]].append(row)
    if len(rows) != 630 or len({r["object_id"] for r in rows}) != 630:
        raise ValueError("Expected 630 distinct objects")
    for label in BINS:
        files = [folder / f"overview_{label}.png"]
        for mag, size in GROUPS:
            if len(groups[label, mag, size]) != 10:
                raise ValueError(f"Incomplete group {label} {mag} {size}")
            files.append(folder / f"snr_{label}_{mag}_{size}.png")
        for path in files:
            with Image.open(path) as im:
                if im.size != (1584, 2030):
                    raise ValueError(f"Unexpected sheet size: {path}")
                im.verify()
    return rows[0]["reference"].upper(), groups


def upload(folder):
    ref, groups = read_gallery(folder)
    import wandb

    project = os.environ.get("WANDB_PROJECT", "MMU-Roman")
    config = dict(
        reference=ref,
        gallery_job=folder.name,
        filters=BANDS,
        snr_bins=list(BINS),
        sampling="Magnitude thirds within S/N, size thirds within magnitude",
        magnitude="AB within 0.4 arcsec",
        size="Apparent R50 within 1 arcsec, no PSF correction",
        display="Independent asinh stretches; dash indicates missing coverage",
    )
    name = f"roman-gallery-{ref.lower()}-{folder.name}"
    with wandb.init(
        project=project,
        entity=os.getenv("WANDB_ENTITY"),
        name=name,
        job_type="gallery",
        mode="online",
        dir=str(folder),
        config=config,
    ) as run:
        if run.offline or not run.url:
            raise RuntimeError("W&B online run required")
        print("W&B", run.url, flush=True)
        (folder / "wandb-url.txt").write_text(run.url + "\n")
        table = wandb.Table(
            columns=[
                "object_id",
                "cutout",
                "snr_bin",
                "snr",
                "mag_ab",
                "r50_arcsec",
                "mag_group",
                "size_group",
                "bands",
                "ra",
                "dec",
            ]
            + ["snr_" + b for b in BANDS]
        )
        for label in BINS:
            key = label.replace("+", "_plus").replace("-", "_")
            preview = wandb.Image(
                str(folder / f"overview_{label}.png"), caption=f"{ref} S/N {label}"
            )
            details = []
            for mag, size in GROUPS:
                path = folder / f"snr_{label}_{mag}_{size}.png"
                details.append(
                    wandb.Image(str(path), caption=f"{ref} S/N {label} | {mag} | {size}")
                )
                with Image.open(path) as im:
                    for i, row in enumerate(groups[label, mag, size]):
                        # The exporter writes selection.csv in the same order as the sheet rows.
                        y = 120 + 188 * i
                        strip = Image.new("RGB", (1584, 228), "#09111d")
                        strip.paste(im.crop((0, 80, 1584, 120)), (0, 0))
                        strip.paste(im.crop((0, y, 1584, y + 188)), (0, 40))
                        snrs = [float(row["snr_" + b]) for b in BANDS]
                        table.add_data(
                            row["object_id"],
                            wandb.Image(strip),
                            label,
                            float(row["snr"]),
                            float(row["mag_ab"]),
                            float(row["r50_arcsec"]),
                            mag,
                            size,
                            row["bands"],
                            float(row["ra"]),
                            float(row["dec"]),
                            *[v if math.isfinite(v) else None for v in snrs],
                        )
            run.log({f"overview/snr_{key}": preview, f"boards/snr_{key}": details})
            print("Logged S/N", label, flush=True)
        run.log({"gallery/cutouts": table})
        run.summary.update({"n_objects": 630, "n_boards": 63, "n_overviews": 7})
        artifact = wandb.Artifact(name=name, type="roman-gallery")
        for filename in ("gallery.zip", "selection.csv"):
            artifact.add_file(str(folder / filename))
        run.log_artifact(artifact).wait()
    print("W&B upload finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    upload(parser.parse_args().folder.resolve())
