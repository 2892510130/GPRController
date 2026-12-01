"""Plot the six-rule round comparison produced by ``play.rule_rounds``.

One figure per (scene, metric): 4 scenes = {bad_wheel, delay} x {same, cross},
2 metrics = mean |lateral error| and mean |heading error|, so eight files with
one curve per arm (osvgp / osvgp_add / bijl / bijl_add / agp / agp_add).

Usage::

    python -m play.plot_rule_rounds --tag six_rules
    python -m play.plot_rule_rounds --tag six_rules --outdir figure/gpmpc
"""

from __future__ import annotations

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLE = {
    "osvgp":     dict(color="#1f77b4", ls="-",  marker="o"),
    "osvgp_add": dict(color="#1f77b4", ls="--", marker="s"),
    "bijl":      dict(color="#d62728", ls="-",  marker="^"),
    "bijl_add":  dict(color="#d62728", ls="--", marker="v"),
    "agp":       dict(color="#2ca02c", ls="-",  marker="D"),
    "agp_add":   dict(color="#2ca02c", ls="--", marker="x"),
}

LABELS = {
    "osvgp": "OSVGP",
    "osvgp_add": "OSVGP（扩充）",
    "bijl": "Bijl",
    "bijl_add": "Bijl（扩充）",
    "agp": "ASGP（滑动窗口）",
    "agp_add": "ASGP（扩充）",
}

METRICS = (
    ("lat", "mean_lat", 1000.0, r"均值 $|\bar d|$ (mm)"),
    ("head", "mean_head", 1.0, r"均值 $|\bar\theta_e|$ (rad)"),
)


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for row in rows:
        row["round"] = int(row["round"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="six_rules")
    ap.add_argument("--dir", default="log/sweep", help="where the CSV lives")
    ap.add_argument("--outdir", default=None,
                    help="figure directory (default: <dir>/<tag>_figures)")
    args = ap.parse_args()

    csv_path = os.path.join(args.dir, f"{args.tag}_rounds.csv")
    rows = load(csv_path)
    outdir = args.outdir or os.path.join(args.dir, f"{args.tag}_figures")
    os.makedirs(outdir, exist_ok=True)

    scenes = sorted({(r["train_scenario"], r["test_track"]) for r in rows})
    arms = [a for a in LABELS if any(r["arm"] == a for r in rows)]

    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "font.size": 9, "axes.linewidth": 0.8,
                         "legend.frameon": False, "axes.grid": True,
                         "grid.alpha": 0.3, "grid.linewidth": 0.5})

    written = []
    for scenario, track in scenes:
        for key, field, scale, ylabel in METRICS:
            fig, ax = plt.subplots(figsize=(4.8, 3.2))
            for arm in arms:
                sel = sorted(
                    (r for r in rows
                     if r["train_scenario"] == scenario
                     and r["test_track"] == track
                     and r["arm"] == arm),
                    key=lambda r: r["round"],
                )
                if not sel:
                    continue
                x = [r["round"] for r in sel]
                y = [float(r[field]) * scale for r in sel]
                ax.plot(x, y, lw=1.3, ms=3.4, label=LABELS[arm], **STYLE[arm])
            ax.set_yscale("log")
            ax.set_xlabel("轮次")
            ax.set_ylabel(ylabel)
            ax.set_xticks(range(0, 10, 1))
            ax.set_title(f"训练 {scenario}，部署 {track}", fontsize=9)
            ax.legend(fontsize=6.4, ncol=2, loc="upper right")
            fig.tight_layout()
            for ext in ("pdf", "png"):
                path = os.path.join(outdir, f"{scenario}_{track}_{key}.{ext}")
                fig.savefig(path, bbox_inches="tight")
                written.append(path)
            plt.close(fig)

    for path in written:
        print("wrote", path)


if __name__ == "__main__":
    main()