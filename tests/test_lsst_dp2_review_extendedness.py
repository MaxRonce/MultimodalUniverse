from types import SimpleNamespace
import json
import numpy as np
from PIL import Image
import scripts.lsst_dp2.review_extendedness as review


def test_groups():
    assert review.classify(18, 1, 0.8) == (18, 0)
    assert review.classify(19.2, 1, 0.79) == (19, 1)
    assert review.classify(20, 0, 1.0) == (20, 2)
    assert review.classify(22.9, 0, 0.0) == (22, 3)
    assert review.classify(23, 1, 1.0) is None
    assert review.classify(20, 0, np.nan) is None
    assert review.classify(20, -1, 0.0) is None


def test_balanced_gallery(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "mirrors", lambda base: {(1, 2): None})
    rows = []
    for m in review.MAGS:
        for i in [0, 1]:
            for score in [0.2, 0.9]:
                for _ in range(21):
                    rows.append(
                        [str(10**18 + len(rows)), 1, 2, 0.0, 0.0, m + 0.1, i, score]
                    )
    monkeypatch.setattr(review, "candidates", lambda *args: rows)
    plane = np.ones((160, 160))
    monkeypatch.setattr(
        review,
        "extract",
        lambda out, rs, db: [
            review.render(out, r, {"i": (plane, plane > 0)}) for r in rs
        ],
    )
    review.build(SimpleNamespace(raw=tmp_path, out=tmp_path))
    items = json.loads((tmp_path / "gallery.json").read_text())
    assert len({r["id"] for r in items}) == 400
    for m in review.MAGS:
        for g in range(4):
            assert sum(r["mag_bin"] == m and r["group"] == g for r in items) == 20
        with Image.open(tmp_path / f"compare-{m}.png") as im:
            assert im.getpixel((40, 80)) == (255, 255, 255)
