"""Merge a re-measured subset into the six-rule result set.

``rule_rounds --add-only`` writes only the expansion arms; this script replaces
those rows in the base CSV and regenerates the summary with the same aggregation
as ``play.rule_rounds.summarise``.

Usage::

    python -m play.merge_rule_rounds --base six_rules --extra six_rules_add3
"""

from __future__ import annotations

import argparse
import csv
import os

from play.rule_rounds import FIELDS, SUMMARY_FIELDS, summarise

OUT_DIR = "log/sweep"


FLOAT_FIELDS = ("mean_lat", "max_lat", "mean_head", "max_head", "ms_per_step")
INT_FIELDS = ("round", "steps", "incremental", "noise")


def read(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for row in rows:
        for key in FLOAT_FIELDS:
            row[key] = float(row[key])
        for key in INT_FIELDS:
            row[key] = int(row[key])
        row["terminated"] = str(row["terminated"]).lower() in ("true", "1")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True)
    ap.add_argument("--extra", required=True)
    args = ap.parse_args()

    base_path = os.path.join(OUT_DIR, f"{args.base}_rounds.csv")
    extra_path = os.path.join(OUT_DIR, f"{args.extra}_rounds.csv")

    base = read(base_path)
    extra = read(extra_path)
    replaced = {row["arm"] for row in extra}

    merged = [row for row in base if row["arm"] not in replaced] + extra
    order = {name: i for i, name in enumerate(
        ["osvgp", "osvgp_add", "bijl", "bijl_add", "agp", "agp_add"])}
    merged.sort(key=lambda r: (r["train_scenario"], r["test_track"],
                               order.get(r["arm"], 99), r["round"]))

    with open(base_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({k: r[k] for k in FIELDS} for r in merged)

    summary_path = os.path.join(OUT_DIR, f"{args.base}_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summarise(merged))

    print(f"replaced arms: {', '.join(sorted(replaced))}")
    print(f"rows: {len(merged)} -> {base_path}")
    print(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()