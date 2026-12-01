"""Redraw rule_compare.pdf / rule_compare_default.pdf from the existing CSV.

No simulation is run: the rows are read from ``log/sweep/rule_rounds_rounds.csv``
exactly as produced by ``play.rule_rounds``, so the plotted numbers are unchanged.
Only the figure text comes from ``rule_rounds.plot`` (now Chinese).
"""

from __future__ import annotations

import argparse
import csv
import os

import play.rule_rounds as rr

NUMERIC = ("mean_lat", "max_lat", "mean_head", "max_head", "ms_per_step")


def typed(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for row in rows:
        for key in NUMERIC:
            row[key] = float(row[key])
        row["round"] = int(row["round"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="log/sweep/rule_rounds_rounds.csv")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    rows = typed(args.csv)
    plan = rr.parse_plan(rr.DEFAULT_PLAN)
    os.makedirs(args.outdir, exist_ok=True)

    # tuned hyper-parameters: expansion never triggers, so the table has three rows
    rr.ARMS = ["osvgp", "bijl", "agp"]
    rr.plot(rows, "trained", plan, os.path.join(args.outdir, "rule_compare.pdf"))
    print("wrote rule_compare.pdf")

    # unit hyper-parameters: three rules x {no expansion, expansion}
    rr.ARMS = ["osvgp", "osvgp_add", "bijl", "bijl_add", "agp", "agp_add"]
    rr.plot(rows, "default", plan, os.path.join(args.outdir, "rule_compare_default.pdf"))
    print("wrote rule_compare_default.pdf")


if __name__ == "__main__":
    main()