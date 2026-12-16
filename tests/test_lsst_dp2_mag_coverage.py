from scripts.lsst_dp2.audit_mag_coverage import summarize


def test_new_and_unavailable_are_distinct():
    full = dict.fromkeys("ugrizy", "complete")
    none = dict.fromkeys("ugrizy", "unavailable")
    local = {
        (1, 1): full,
        (1, 2): none,
        (1, 3): dict(none, i="complete"),
        (1, 4): dict(none, r="complete"),
    }
    result = summarize({(1, k): k for k in range(1, 6)}, local, 1e9)
    assert result["sources"] == 15
    assert result["covered_any"] == 8
    assert result["covered_i"] == 4
    assert result["covered_six"] == 1
    assert result["no_local_band_known"] == 2
    assert result["new_patches"] == 1
    assert result["sources_on_new_patches"] == 5
    assert result["known_unavailable_products"] == 16
    assert result["new_band_queries"] == 6
    assert result["estimated_GB_if_all_available"] == 6
