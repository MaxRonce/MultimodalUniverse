import pickle

import numpy as np
import pytest
from distributed import Client

from scripts.lsst_dp2 import recover_hats as recovery


def test_alignment(tmp_path):
    path = tmp_path / "alignment.pickle"
    values = np.arange(60).reshape(-1, 3)
    original = pickle.dumps(values)
    path.write_bytes(original)
    with open(recovery.mapped_alignment(path), "rb") as stream:
        mapped = pickle.load(stream)
    assert isinstance(mapped, np.memmap) and not mapped.flags.writeable
    np.testing.assert_array_equal(mapped, values)
    assert path.read_bytes() == original


def test_window():
    with Client(
        processes=False, n_workers=2, threads_per_worker=1, dashboard_address=None
    ) as client:
        window = recovery.Window(client, 3, 10)
        for size in (20, 1, 0):
            tokens = []
            for i in range(size):
                tokens.append(window.submit(pow, base=i, exp=2))
                assert window.sent - window.done <= 3
            window.finish(tokens, "map")
        with pytest.raises(ZeroDivisionError):
            window.finish([window.submit(pow, base=0, exp=-1)], "bad")


def test_timeout():
    with Client(processes=False, n_workers=1, dashboard_address=None) as client:
        window = recovery.Window(client, 1, 0.01)
        window.last = window.logged = 0
        with pytest.raises(TimeoutError):
            window.drain()
