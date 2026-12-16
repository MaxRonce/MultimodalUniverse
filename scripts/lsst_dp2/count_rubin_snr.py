"""Count Rubin DP2 galaxies by i-band cModel SNR using aggregate TAP queries."""

import argparse
import csv
import json
import os
from pathlib import Path


def counts(args):
    from scripts.lsst_dp2.query_dense_patch_catalog import (
        DEFAULT_TAP_URL,
        _authenticated_tap,
        run_async_query,
    )

    service = _authenticated_tap(DEFAULT_TAP_URL, os.environ["RSP_TOKEN"])
    cuts = (
        "i_extendedness = 1 AND griz_model_extendedness >= 0.8 "
        "AND sersic_no_data_flag = 0 AND sersic_unknown_flag = 0 "
        "AND sersic_reff_major > 0.6"
    )
    cache = args.out / "counts.json"
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    with (args.out / "snr.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "snr_min",
                "i_lt_21",
                "21_to_22",
                "22_to_23",
                "i_lt_22",
                "i_lt_23",
                "fraction_21_to_23",
            ]
        )
        for t in [None, *sorted(set(args.snr))]:
            predicate = cuts
            if t is not None:
                predicate += f" AND i_cModelFluxErr > 0 AND i_cModelFlux >= {t} * i_cModelFluxErr"
            totals = []
            for mag in (21, 22, 23):
                query = f"SELECT COUNT(*) AS n FROM dp2.Object WHERE i_cModelMag < {mag} AND {predicate}"
                if query not in saved:
                    result = run_async_query(service, query, 2, 3, 10)
                    saved[query] = int(result[0][0])
                    tmp = cache.with_suffix(".tmp")
                    tmp.write_text(json.dumps(saved, indent=2))
                    tmp.replace(cache)
                totals.append(saved[query])
            a, b, c = totals
            if not 0 <= a <= b <= c:
                raise ValueError(totals)
            if t is None and a != 10358863:
                print("WARNING: i<21 differs from original inventory")
            share = (c - a) / c if c else float("nan")
            label = "all" if t is None else str(t)
            writer.writerow([label, a, b - a, c - b, b, c, share])
            stream.flush()
            print(
                f"SNR {label}: i<21 {a:,} | i<22 {b:,} | i<23 {c:,} | 21<=i<23 {share:.2%}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snr", nargs="+", type=int, default=[5, 10, 20, 50, 100])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    counts(args)
