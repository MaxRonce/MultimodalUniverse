"""Prepare GALAH DR4 Parquet shards and build a local Hugging Face HATS collection."""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits
from filelock import FileLock

from .download import (
    CATALOG,
    observations,
    positive,
    receipt_db,
    selection_arguments,
    spectrum_path,
)

CATALOG_NAME = "galah_dr4"
REPORT = "galah-dr4-build.json"
SHARD_ROWS = 512
SHARDS_PER_DIRECTORY = 256


def field(name, dtype, description, unit=None):
    metadata = {"description": description}
    if unit is not None:
        metadata["unit"] = unit
    return pa.field(name, dtype, metadata=metadata)


SPECTRUM = pa.struct(
    [
        field(
            "lambda",
            pa.list_(pa.float64()),
            "Wavelength grid from the GALAH single fit",
            "Angstrom",
        ),
        field(
            "flux", pa.list_(pa.float64()), "Observed continuum-normalised flux", "1"
        ),
        field(
            "ivar",
            pa.list_(pa.float64()),
            "Inverse variance of the observed normalised flux",
            "1",
        ),
        field(
            "mask",
            pa.list_(pa.bool_()),
            "True for pixels selected by the GALAH fit (FITS mob)",
        ),
        field(
            "model_flux",
            pa.list_(pa.float64()),
            "Best-fitting normalised model flux",
            "1",
        ),
    ]
)
SCHEMA = pa.schema(
    [
        field("object_id", pa.string(), "GALAH observation identifier as text"),
        field("sobject_id", pa.int64(), "Native GALAH observation identifier"),
        field("gaiadr3_source_id", pa.int64(), "Gaia DR3 counterpart, if available"),
        field("ra", pa.float64(), "Right ascension from allspec", "deg"),
        field("dec", pa.float64(), "Declination from allspec", "deg"),
        field("mjd", pa.float32(), "Modified Julian date from allspec", "d"),
        field("survey_name", pa.string(), "GALAH observing programme"),
        field("flag_red", pa.int32(), "GALAH data reduction bitmask"),
        field("flag_sp", pa.int32(), "GALAH spectroscopic analysis bitmask"),
        field(
            "rv_comp_1",
            pa.float32(),
            "Barycentric radial velocity of the primary component",
            "km/s",
        ),
        field(
            "e_rv_comp_1",
            pa.float32(),
            "Uncertainty on the primary radial velocity",
            "km/s",
        ),
        field(
            "spectrum",
            SPECTRUM,
            "GALAH DR4 single-fit spectrum. Arrays are aligned on the same grid.",
        ),
    ]
)


def read_spectrum(path):
    with fits.open(path, memmap=False) as hdus:
        table = hdus[1].data
        wavelength = np.asarray(table["wave"], dtype=np.float64)
        flux = np.asarray(table["sob"], dtype=np.float64)
        sigma = np.asarray(table["uob"], dtype=np.float64)
        model = np.asarray(table["smod"], dtype=np.float64)
        mask = np.asarray(table["mob"], dtype=bool)

    if (
        not len(wavelength)
        or not np.isfinite(wavelength).all()
        or np.any(np.diff(wavelength) <= 0)
    ):
        raise ValueError(
            f"{path}: expected a finite, strictly increasing wavelength grid"
        )
    valid = np.isfinite(sigma) & (sigma > 0) & np.isfinite(flux)
    ivar = np.zeros_like(sigma)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ivar[valid] = np.square(1 / sigma[valid])
    ivar[~np.isfinite(ivar)] = 0
    return {
        "lambda": wavelength,
        "flux": flux,
        "ivar": ivar,
        "mask": mask,
        "model_flux": model,
    }


def prepare(root, shards, ids, limit):
    catalog = root / CATALOG
    selected = observations(catalog, ids, limit)
    if not (root / "single-fit-download.sqlite").is_file():
        raise FileNotFoundError("Run the GALAH DR4 download stage first")
    with closing(receipt_db(root)) as db:
        receipts = dict(db.execute("SELECT sobject_id, available FROM spectra"))
    pending = sum(obs not in receipts for obs in selected)
    if pending:
        raise ValueError(
            f"Download has no result for {pending:,} selected observations"
        )
    available = {int(obs) for obs in selected if receipts[obs]}
    if not available:
        raise ValueError("No GALAH single-fit spectra in the selected sample")

    shards.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(shards) + ".lock", timeout=0):
        if shards.exists():
            raise FileExistsError(f"Prepared shards already exist at {shards}")
        with TemporaryDirectory(prefix=f".{shards.name}-", dir=shards.parent) as temp:
            stage = Path(temp)
            with fits.open(catalog, memmap=True) as hdus:
                data = hdus[1].data
                indices = np.flatnonzero(np.isin(data["sobject_id"], list(available)))
                if len(indices) != len(available):
                    raise ValueError(
                        "Catalog rows do not match available observation IDs"
                    )
                for start in range(0, len(indices), SHARD_ROWS):
                    rows = []
                    for index in indices[start : start + SHARD_ROWS]:
                        obs = int(data["sobject_id"][index])
                        metadata = {
                            name: data[name][index] for name in SCHEMA.names[2:-1]
                        }
                        if metadata["gaiadr3_source_id"] <= 0:
                            metadata["gaiadr3_source_id"] = None
                        metadata["survey_name"] = metadata["survey_name"].strip()
                        if not (
                            0 <= metadata["ra"] < 360 and -90 <= metadata["dec"] <= 90
                        ):
                            raise ValueError(f"{obs}: invalid HATS coordinates")
                        rows.append(
                            {
                                **metadata,
                                "object_id": str(obs),
                                "sobject_id": obs,
                                "spectrum": read_spectrum(spectrum_path(root, obs)),
                            }
                        )
                    table = pa.Table.from_pylist(rows, schema=SCHEMA)
                    shard = start // SHARD_ROWS
                    directory = stage / f"{shard // SHARDS_PER_DIRECTORY:03d}"
                    directory.mkdir(exist_ok=True)
                    pq.write_table(
                        table,
                        directory / f"part-{shard:05d}.parquet",
                        compression="zstd",
                        compression_level=3,
                        use_dictionary=False,
                    )
            (stage / REPORT).write_text(
                json.dumps(
                    {
                        "release": "GALAH DR4",
                        "mmu_version": "1.6",
                        "source_catalog": CATALOG,
                        "source_product": "GALAH DR4 analysis_products_single single_fit_spectrum",
                        "selection": {"ids": ids, "limit": limit},
                        "selected_observations": len(selected),
                        "missing_single_fit": len(selected) - len(available),
                        "rows": len(available),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            stage.rename(shards)
    print(f"Prepared {len(available):,} observations in {shards}", flush=True)


def verify_catalog(catalog, shards, expected_rows):
    ids = set()
    partitions = sorted((catalog / "dataset").rglob("Npix=*.parquet"))
    if not partitions:
        raise ValueError(f"No data partitions found in {catalog}")
    sample = None
    for path in partitions:
        parquet = pq.ParquetFile(path)
        file_ids = parquet.read(columns=["sobject_id"])["sobject_id"].to_pylist()
        if len(file_ids) != len(set(file_ids)) or not ids.isdisjoint(file_ids):
            raise ValueError(f"{path}: duplicate GALAH observation ID")
        ids.update(file_ids)
        if sample is None and file_ids:
            sample = next(
                parquet.iter_batches(batch_size=1, columns=SCHEMA.names)
            ).to_pylist()[0]
    if len(ids) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows:,} HATS observations, found {len(ids):,}"
        )
    selected = set()
    for path in sorted(shards.rglob("part-*.parquet")):
        parquet = pq.ParquetFile(path)
        file_ids = parquet.read(columns=["sobject_id"])["sobject_id"].to_pylist()
        selected.update(file_ids)
        if sample["sobject_id"] in file_ids:
            values = parquet.read()["spectrum"][
                file_ids.index(sample["sobject_id"])
            ].as_py()
            for name in values:
                np.testing.assert_array_equal(sample["spectrum"][name], values[name])
    if ids != selected:
        raise ValueError("HATS and prepared GALAH observation IDs differ")


def write_dataset_card(catalog):
    template = Path(__file__).with_name("dataset_card.md").read_text(encoding="utf-8")
    card = template.replace("__CATALOG_NAME__", catalog.name)
    (catalog.parent / "README.md").write_text(card, encoding="utf-8")


def build_hats(args):
    from mmu.hats_import import (
        cleanup_hats_ingest_workspace,
        write_hats_from_parquet_dir,
    )

    report_path = args.shards / REPORT
    report = json.loads(report_path.read_text(encoding="utf-8"))
    catalog = Path(
        write_hats_from_parquet_dir(
            args.shards,
            args.output,
            args.name,
            chunksize=SHARD_ROWS,
            pixel_threshold=4096,
            compression_level=3,
            n_workers=args.workers,
            debug=args.debug,
            resume=args.resume,
            retain_checkpoints=True,
        )
    )
    verify_catalog(catalog, args.shards, report["rows"])
    collection = catalog.parent
    shutil.copyfile(report_path, collection / REPORT)
    write_dataset_card(catalog)
    cleanup_hats_ingest_workspace(args.output, args.name)
    print(
        f"Validated {report['rows']:,} GALAH DR4 observations in {collection}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--root", type=Path, required=True)
    prepare_parser.add_argument("--shards", type=Path, required=True)
    selection_arguments(prepare_parser)
    hats_parser = commands.add_parser("hats")
    hats_parser.add_argument("--shards", type=Path, required=True)
    hats_parser.add_argument("--output", type=Path, required=True)
    hats_parser.add_argument("--name", default=CATALOG_NAME)
    hats_parser.add_argument("--workers", type=positive, default=4)
    hats_parser.add_argument("--debug", action="store_true")
    hats_parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.shards, args.ids, args.limit)
    else:
        build_hats(args)


if __name__ == "__main__":
    main()
