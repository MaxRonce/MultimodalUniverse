"""Extract aligned native-pixel North stamps in bounded Parquet row groups."""

import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits
from astropy.wcs import WCS
from filelock import FileLock

from .archive import BANDS, atomic_json, brick_products, fingerprint, load_json
from .catalog import SIZE, signature

FILTERS = ("bass-g", "bass-r", "mzls-z")
SCALE = 0.262
NJY_PER_NANOMAGGY = 3630.780547701002
EXTRACTION_VERSION = 1
PIXEL_VETO = tuple(
    (1 << 1) | (1 << 11) | (1 << (2 + i)) | (1 << (5 + i)) for i in range(len(BANDS))
)


def _image_hdu(hdus):
    # fpack stores the image in an extension. For maskbits the first image is optical.
    return next(hdu for hdu in hdus if hdu.is_image and hdu.header.get("NAXIS") == 2)


def _verified(path):
    state = load_json(path.with_name(path.name + ".verified.json"))
    if not state["sha256"] or state["file"] != fingerprint(path):
        raise ValueError(f"Missing or stale coadd verification: {path}")
    return state["file"]


def _open_brick(stack, brick, raw):
    files = {product: raw / path for product, path in brick_products(brick).items()}
    hdus = {
        product: _image_hdu(stack.enter_context(fits.open(path, memmap=False)))
        for product, path in files.items()
    }
    reference = hdus["image-g"]
    wcs = WCS(reference.header).celestial
    ny, nx = reference.shape
    x = np.array([0, (nx - 1) / 2, nx - 1, 0, nx - 1])
    y = np.array([0, (ny - 1) / 2, ny - 1, ny - 1, 0])
    world = wcs.all_pix2world(x, y, 0)
    for product, hdu in hdus.items():
        other = WCS(hdu.header).celestial
        if hdu.shape != reference.shape or not np.allclose(
            other.all_world2pix(*world, 0), (x, y), rtol=0, atol=1e-4
        ):
            raise ValueError(f"Mismatched coadd grid for {brick} {product}")
    flux = [hdus[f"image-{band}"].data for band in BANDS]
    ivar = [hdus[f"invvar-{band}"].data for band in BANDS]
    return wcs, flux, ivar, hdus["maskbits"].data


def stamp(flux_planes, ivar_planes, flags, x, y):
    if not np.isfinite(x) or not np.isfinite(y):
        raise ValueError("Invalid WCS position for a selected North source")
    px, py = round(x), round(y)
    height, width = flags.shape
    if not (0 <= px < width and 0 <= py < height):
        return None
    center_flags = int(flags[py, px])
    for flux, ivar, veto in zip(flux_planes, ivar_planes, PIXEL_VETO):
        f, w = flux[py, px], ivar[py, px]
        if center_flags & veto or not (np.isfinite(f) and np.isfinite(w) and w > 0):
            return None

    x0, y0 = int(np.ceil(x - SIZE / 2)), int(np.ceil(y - SIZE / 2))
    sx, sy = max(x0, 0), max(y0, 0)
    ex, ey = min(x0 + SIZE, width), min(y0 + SIZE, height)
    original = np.s_[sy:ey, sx:ex]
    cutout = np.s_[sy - y0 : ey - y0, sx - x0 : ex - x0]
    out_flux = np.zeros((len(BANDS), SIZE, SIZE), dtype=np.float32)
    out_ivar = np.zeros_like(out_flux)
    mask = np.zeros(out_flux.shape, dtype=np.bool_)
    flags = flags[original]
    for index, (flux, ivar, veto) in enumerate(
        zip(flux_planes, ivar_planes, PIXEL_VETO)
    ):
        f = np.asarray(flux[original], dtype=np.float32)
        w = np.asarray(ivar[original], dtype=np.float32)
        good = np.isfinite(f) & np.isfinite(w) & (w > 0) & ((flags & veto) == 0)
        scaled_flux, scaled_ivar = out_flux[index][cutout], out_ivar[index][cutout]
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            np.multiply(f, NJY_PER_NANOMAGGY, out=scaled_flux, where=good)
            np.divide(w, NJY_PER_NANOMAGGY**2, out=scaled_ivar, where=good)
        good &= np.isfinite(scaled_flux) & np.isfinite(scaled_ivar) & (scaled_ivar > 0)
        scaled_flux[~good] = 0
        scaled_ivar[~good] = 0
        mask[index][cutout] = good
    if not mask[:, py - y0, px - x0].all():
        return None
    return out_flux, out_ivar, mask


def _cube(cutouts, index, component_type):
    pixels = pa.array(
        np.stack([row[index] for row in cutouts]).reshape(-1), type=component_type
    )
    arrays = len(BANDS) * len(cutouts)
    rows = pa.LargeListArray.from_arrays(
        np.arange(arrays * SIZE + 1, dtype=np.int64) * SIZE, pixels
    )
    planes = pa.LargeListArray.from_arrays(
        np.arange(arrays + 1, dtype=np.int64) * SIZE, rows
    )
    return pa.LargeListArray.from_arrays(
        np.arange(len(cutouts) + 1, dtype=np.int64) * len(BANDS), planes
    )


def image_table(sources, indices, cutouts):
    table = sources.take(pa.array(indices, type=pa.int64()))
    psf = np.column_stack(
        [table[f"psfsize_{band}"].to_numpy() for band in BANDS]
    ).ravel()
    offsets = np.arange(len(indices) + 1, dtype=np.int32) * len(BANDS)
    image = [
        pa.array([FILTERS] * len(indices), type=pa.list_(pa.string())),
        _cube(cutouts, 0, pa.float32()),
        _cube(cutouts, 1, pa.float32()),
        _cube(cutouts, 2, pa.bool_()),
        pa.ListArray.from_arrays(
            offsets, pa.array(psf, mask=~np.isfinite(psf) | (psf <= 0))
        ),
        pa.array([[SCALE] * len(BANDS)] * len(indices), type=pa.list_(pa.float32())),
    ]
    definitions = [
        ("band", {}),
        ("flux", {"unit": "nJy/pixel", "shape": "3,160,160"}),
        ("ivar", {"unit": "(nJy/pixel)^-2", "shape": "3,160,160"}),
        ("mask", {"description": "True marks a valid pixel", "shape": "3,160,160"}),
        ("psf_fwhm", {"unit": "arcsec"}),
        ("scale", {"unit": "arcsec/pixel"}),
    ]
    fields = [
        pa.field(name, array.type, metadata=metadata)
        for (name, metadata), array in zip(definitions, image)
    ]
    table = table.append_column(
        "image", pa.StructArray.from_arrays(image, fields=fields)
    )
    ids = [
        f"{release}:{brick}:{obj}"
        for release, brick, obj in zip(
            table["release"].to_pylist(),
            table["brickid"].to_pylist(),
            table["objid"].to_pylist(),
        )
    ]
    return table.add_column(0, "object_id", pa.array(ids, type=pa.string()))


def extract_brick(brick, sources, raw, row_group):
    paths = [raw / relative for relative in brick_products(brick).values()]
    snapshot = [_verified(path) for path in paths]
    ra, dec = sources["ra"].to_numpy(), sources["dec"].to_numpy()
    if not np.all(
        np.isfinite(ra)
        & np.isfinite(dec)
        & (ra >= 0)
        & (ra < 360)
        & (np.abs(dec) <= 90)
    ):
        raise ValueError(f"Invalid coordinates in {brick}")
    with ExitStack() as stack:
        wcs, flux, ivar, flags = _open_brick(stack, brick, raw)
        x, y = wcs.all_world2pix(ra, dec, 0)
        indices, cutouts = [], []
        for index, (px, py) in enumerate(zip(x, y)):
            result = stamp(flux, ivar, flags, px, py)
            if result is None:
                continue
            indices.append(index)
            cutouts.append(result)
            if len(indices) == row_group:
                yield image_table(sources, indices, cutouts)
                indices, cutouts = [], []
        if indices:
            yield image_table(sources, indices, cutouts)
    if [fingerprint(path) for path in paths] != snapshot:
        raise RuntimeError(f"Raw coadds changed while extracting {brick}")


def state_paths(run, prefix, index):
    name = f"{index:05d}"
    return (
        run / "extraction" / prefix / f"{name}.parquet",
        run / "extraction-state" / prefix / f"{name}.json",
    )


def read_checkpoint(output, marker, identity, candidates):
    state = load_json(marker)
    if (
        state["input"] != identity
        or state["candidates"] != candidates
        or not 0 <= state["rows"] <= candidates
    ):
        raise ValueError(f"Extraction checkpoint differs from {marker}")
    expected = fingerprint(output) if output.is_file() else None
    if state["file"] != expected or bool(state["rows"]) != bool(expected):
        raise ValueError(f"Extraction data and checkpoint disagree: {output}")
    return state


def extract_batch(run, raw, prefix, index, bricks, table, identity):
    output, marker = state_paths(run, prefix, index)
    candidates = sum(count for _, count in bricks)
    output.parent.mkdir(parents=True, exist_ok=True)
    marker.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(marker) + ".lock"):
        if marker.exists():
            return read_checkpoint(output, marker, identity, candidates)["rows"]
        temporary = output.with_suffix(".parquet.part")
        offset = rows = 0
        writer = None
        try:
            for brick, count in bricks:
                sources = table.slice(offset, count)
                offset += count
                if len(sources) != count or set(sources["brickname"].to_pylist()) != {
                    brick
                }:
                    raise ValueError(f"Parent plan and rows disagree for {brick}")
                if (
                    len(set(sources["brickid"].to_pylist())) != 1
                    or len(set(sources["objid"].to_pylist())) != count
                ):
                    raise ValueError(
                        f"Duplicate IDs or inconsistent BRICKID in {brick}"
                    )
                for batch in extract_brick(brick, sources, raw, identity["row_group"]):
                    if writer is None:
                        writer = pq.ParquetWriter(
                            temporary,
                            batch.schema,
                            compression="zstd",
                            compression_level=identity["compression"],
                            use_dictionary=False,
                        )
                    writer.write_table(batch)
                    rows += batch.num_rows
            if writer:
                writer.close()
                writer = None
                os.replace(temporary, output)
            elif output.exists():
                raise ValueError(f"Unexpected existing nonempty shard: {output}")
            atomic_json(
                marker,
                {
                    "input": identity,
                    "rows": rows,
                    "candidates": candidates,
                    "file": fingerprint(output) if rows else None,
                },
            )
        finally:
            if writer:
                writer.close()
            temporary.unlink(missing_ok=True)
    return rows


def extraction_identity(run, raw, plan, row_group, compression):
    identity = {
        "plan": signature(plan),
        "raw": str(raw),
        "row_group": row_group,
        "compression": compression,
        "extraction_version": EXTRACTION_VERSION,
    }
    path = run / "extraction-config.json"
    with FileLock(str(path) + ".lock"):
        if path.exists() and load_json(path) != identity:
            raise ValueError(
                f"Extraction options changed for {run}; use the original options"
            )
        if not path.exists():
            atomic_json(path, identity)
    return identity


def extract_prefixes(run, raw, plan, prefixes, workers, row_group, compression):
    identity = extraction_identity(run, raw, plan, row_group, compression)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for prefix in prefixes:
            entry = plan["prefixes"][prefix]
            pending = []
            offset = 0
            for index, bricks in enumerate(entry["batches"]):
                count = sum(rows for _, rows in bricks)
                output, marker = state_paths(run, prefix, index)
                if marker.exists():
                    read_checkpoint(output, marker, identity, count)
                else:
                    pending.append((index, bricks, offset, count))
                offset += count
            if not pending:
                continue

            tables = []
            for name, group, expected in entry["inputs"]:
                path = run / "parent" / name
                if fingerprint(path) != expected:
                    raise ValueError(f"Parent shard changed: {path}")
                tables.append(
                    pq.ParquetFile(path).read_row_group(group, use_threads=False)
                )
            table = pa.concat_tables(tables).sort_by(
                [("brickname", "ascending"), ("objid", "ascending")]
            )
            # Pilot plans contain an initial subset of the bricks in this prefix.
            futures = [
                pool.submit(
                    extract_batch,
                    run,
                    raw,
                    prefix,
                    index,
                    bricks,
                    table.take(np.arange(start, start + count)),
                    identity,
                )
                for index, bricks, start, count in pending
            ]
            rows = sum(future.result() for future in futures)
            print(
                f"North prefix {prefix}: committed {rows:,} cutouts in {len(futures)} shards",
                flush=True,
            )
