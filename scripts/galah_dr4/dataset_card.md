---
pretty_name: GALAH DR4 stellar spectra — Multimodal Universe v1.6
language:
  - en
tags:
  - astronomy
  - spectroscopy
  - stars
  - galah
  - multimodal
  - hats
configs:
  - config_name: default
    data_files:
      - split: train
        path: "__CATALOG_NAME__/dataset/**/Npix=*.parquet"
---

# GALAH DR4 stellar spectra

This Multimodal Universe v1.6 collection contains per-observation stellar spectra from GALAH DR4. It joins the public single-fit spectra to the official `allspec` catalog by `sobject_id`. Repeated observations of the same star are separate rows. The collection includes the spectra for which Data Central supplies a single-fit FITS product. An observation can lack this product if its fit did not run to completion. The accompanying build report records how many catalog rows were selected and how many products were unavailable. [GALAH DR4 data products](https://doi.org/10.1017/pasa.2025.26)

The FITS product concatenates the available HERMES arms on a velocity-corrected wavelength grid. The flux has been continuum-normalised by GALAH's single-observation fit. Pixel arrays keep their original length and sampling. [GALAH DR4 documentation](https://www.galah-survey.org/dr4/overview/)

| Field | Description |
| --- | --- |
| `object_id`, `sobject_id` | Same GALAH observation identifier as a string and as an integer |
| `gaiadr3_source_id` | Gaia DR3 source identifier, null when no counterpart is supplied |
| `ra`, `dec` | Sky coordinates from `allspec` in degrees |
| `mjd`, `survey_name` | Observation time and observing programme |
| `flag_red`, `flag_sp` | GALAH reduction and spectroscopic quality flags |
| `rv_comp_1`, `e_rv_comp_1` | Primary radial velocity and its uncertainty in km/s |
| `spectrum.lambda` | Wavelength in Å |
| `spectrum.flux` | Continuum-normalised observed flux |
| `spectrum.ivar` | Inverse variance from the published flux uncertainty. Invalid flux or uncertainty gives zero weight. |
| `spectrum.mask` | GALAH pixel selection for the fit, with the original FITS `mob` values |
| `spectrum.model_flux` | Best-fitting model on the observed wavelength grid |

The Hugging Face `train` split contains the entire primary catalog. The default HATS margin duplicates rows near spatial partition boundaries for crossmatching. Group repeat observations by Gaia source before defining training and evaluation splits when a Gaia identifier is available.

Cite Buder et al. (2025) and acknowledge the GALAH collaboration, the Anglo-Australian Telescope and AAO Data Central. The collection also uses Gaia DR3 cross-identifications supplied by GALAH. [GALAH citation and acknowledgement guidance](https://www.galah-survey.org/dr4/cite_us/)
