---
pretty_name: "Legacy Surveys North DR11 — Multimodal Universe"
tags:
  - astronomy
  - galaxies
  - astronomical-imaging
  - multimodal-universe
  - legacy-surveys
  - hats
  - parquet
size_categories:
  - 10M<n<100M
viewer: false
---

# Legacy Surveys North DR11

**39.18 million galaxy cutouts · BASS `g/r` and MzLS `z` · Science flux, inverse variance, and validity masks**

This Multimodal Universe collection pairs three-band optical cutouts from the DESI Legacy Imaging Surveys DR11 North with source positions, Tractor morphology, and catalog photometry. Each cutout covers approximately **42 arcsec × 42 arcsec** at the native coadd pixel scale. The HATS layout lets LSDB select regions of the sky and crossmatch them with other catalogs. [DR11 release description](https://www.legacysurvey.org/dr11/description/) · [Multimodal Universe](https://arxiv.org/abs/2412.02527)

![Eight color composites from DR11 North showing sources with different colors, sizes, and morphologies](./preview-dr11-north.png)

*Eight examples from the validation brick `1148p832`. The colors map `z/r/g` to red/green/blue with a common nonlinear display stretch. Labels show the Tractor `OBJID` and model type. Image data credit: Legacy Surveys / BASS / MzLS.*

## What is included

| HATS component | Rows | Spatial partitions | Size on disk |
| --- | ---: | ---: | ---: |
| Primary catalog | 39,179,955 | 99,281 | 12.930 TB |
| 10-arcsec margin cache | 5,044,291 | 99,313 | 1.810 TB |
| Full collection | | | **14.740 TB** |

The primary catalog has **one cutout per source**, for 117,539,865 individual flux planes. The margin holds boundary copies for spatial crossmatches. Read the primary catalog for counts, sampling, and training. The repository root contains `collection.properties` and the build report `north-build.json`. Sizes use decimal TB.

## Read a region with LSDB

After publication, install `lsdb` and `huggingface_hub`. This cone search reads the image and photometry columns around the first preview source. [LSDB on Hugging Face](https://docs.lsdb.io/en/latest/data-access/hats-huggingface.html)

```python
import lsdb
import numpy as np

root = "hf://datasets/hugging-science/MMU_LegacySurvey_North_DR11@main"
north = lsdb.open_catalog(
    f"{root}/legacysurvey_dr11_north",
    columns=["object_id", "ra", "dec", "flux_z", "mw_transmission_z", "image"],
)

nearby = north.cone_search(115.14854585, 83.22503098, radius_arcsec=30).compute()
cutout = nearby.loc[nearby["object_id"] == "11011:659747:1504", "image"].iloc[0]
flux = np.stack([np.stack(plane) for plane in cutout["flux"]]).astype(np.float32)
ivar = np.stack([np.stack(plane) for plane in cutout["ivar"]]).astype(np.float32)
valid = np.stack([np.stack(plane) for plane in cutout["mask"]]).astype(bool)
```

For crossmatches, pass `margin_cache=f"{root}/legacysurvey_dr11_north_10arcs"` to `lsdb.open_catalog`.

## Sample definition

The build starts from the official DR11 North sweeps (release code `11011`). It selects brick-primary sources with Tractor types `REX`, `EXP`, `DEV`, or `SER` and an extinction-corrected AB model magnitude **`z < 21`**. It requires positive observation counts in all three bands and vetoes catalog `MASKBITS` 0–7 and 11. Of 39,182,603 candidates, 2,648 had a cutout center that failed the pixel validity check in at least one band. Tractor types describe the fitted light profile. [DR11 file and catalog definitions](https://www.legacysurvey.org/dr11/files/) · [Legacy Surveys mask bits](https://www.legacysurvey.org/dr11/bitmasks/)

## Image data

Every image array uses the axis order **`(band, y, x)`**, with the same band order throughout.

| Field | Shape | Meaning |
| --- | --- | --- |
| `image.band` | `(3,)` | `bass-g`, `bass-r`, `mzls-z` |
| `image.flux` | `(3, 160, 160)` | Science flux in nJy per pixel |
| `image.ivar` | `(3, 160, 160)` | Coadd inverse variance in `(nJy/pixel)^−2` |
| `image.mask` | `(3, 160, 160)` | Boolean valid-pixel mask, where `True` means usable |
| `image.psf_fwhm` | `(3,)` | Local PSF FWHM per band in arcsec, nullable |
| `image.scale` | `(3,)` | Pixel scale per band, 0.262 arcsec/pixel |

Invalid pixels have zero flux and IVAR. The mask combines finite flux, positive finite coadd IVAR, and the per-band coadd flags. Resampling in the source coadds correlates pixel noise. The IVAR planes describe per-pixel uncertainties.

For positive integrated flux `F` in nJy, the AB magnitude is `31.4 − 2.5 × log10(F)` in each band. Catalog `flux_*` and `fiberflux_*` retain the survey's nanomaggies (AB zero point 22.5). The extinction correction is applied to the selection; the stored image flux retains the coadd calibration. [DR11 photometry and calibration](https://www.legacysurvey.org/dr11/description/)

## Catalog columns

| Group | Scalar fields |
| --- | --- |
| Identity and sky position | `object_id` (`RELEASE:BRICKID:OBJID`), `release`, `brickid`, `objid`, `brickname`, `ra`, `dec` (degrees) |
| Tractor morphology | `type`, `shape_r`, `shape_e1`, `shape_e2` |
| Masks and Galactic extinction | `maskbits`, `ebv`, `mw_transmission_z` |
| Photometry and imaging quality | `flux_*`, `fiberflux_*`, `psfdepth_*`, `psfsize_*`, `nobs_*` for `g`, `r`, and `z` |
| Spatial index | `_healpix_29` |

This selection describes the DR11 North footprint and a depth-limited optical sample. The HATS layout is spatial. Choose train and validation regions appropriate for your study.

## Citation and acknowledgments

Cite Dey et al. (2019), *Overview of the DESI Legacy Imaging Surveys*, and the Multimodal Universe Collaboration (2024), *The Multimodal Universe*. Acknowledge the Legacy Surveys, BASS, and MzLS using the survey's guidance. [Legacy Surveys paper](https://arxiv.org/abs/1804.08657) · [Multimodal Universe paper](https://arxiv.org/abs/2412.02527) · [Survey acknowledgments and image-use terms](https://www.legacysurvey.org/acknowledgment/)
