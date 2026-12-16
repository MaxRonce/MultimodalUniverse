import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from scripts.lsst_dp2.audit_rubin import original, sky, verify


@pytest.mark.parametrize("sat", ["SAT", "SATURATED"])
def test_edge_and_bad_pixels(tmp_path, sat):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [41, 41]
    wcs.wcs.crval = [12, 0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    data = np.ones((100, 100), dtype="f4")
    image = fits.ImageHDU(data, wcs.to_header(), name="IMAGE")
    image.header["BUNIT"] = "nJy"
    var = fits.ImageHDU(4 * data, name="VARIANCE")
    var.header["BUNIT"] = "nJy2"
    var.data[10, 10] = 0
    mask = fits.ImageHDU(np.zeros_like(data, dtype="i4"), name="MASK")
    mask.header["MP_" + sat] = 1
    mask.header["MP_NO_DATA"] = 2
    mask.data[20, 20] = 2
    path = tmp_path / "coadd.fits"
    fits.HDUList([fits.PrimaryHDU(), image, var, mask]).writeto(path)
    raw, mapping = original(path, dict(ra=12.0, dec=0.0))
    assert mapping == {sat: 1, "NO_DATA": 2}
    f, _, bits, valid = raw
    assert valid.sum() == 9998
    verify(raw, f, valid / 4, bits, valid)
    with pytest.raises(ValueError, match="ivar"):
        verify(raw, f, valid / 2, bits, valid)
    with pytest.raises(ValueError, match="invalid weights"):
        verify(raw, f, np.full_like(f, 0.25), bits, valid)
    with pytest.raises(ValueError, match="mask_bits"):
        verify(raw, f, valid / 4, bits * 0, valid)


def test_normalized_background():
    f = np.random.default_rng(42).normal(100.0, 2.0, size=(160, 160))
    valid = np.ones_like(f, dtype=bool)
    _, sigma, rho = sky(f, np.full_like(f, 0.25), valid)
    assert abs(sigma - 1) < 0.04
    assert abs(rho) < 0.04
    assert sky(f, np.ones_like(f), valid)[1] == pytest.approx(2 * sigma)
    assert sky(f, np.ones_like(f), ~valid) is None
