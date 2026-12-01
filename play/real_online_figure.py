"""Redraw the real-car deployment figure (figure 4.15) from the thesis table.

The values are exactly the ones listed in the "实车在线学习的逐次部署结果"
table (mean lateral error, mm): the nominal MPC at x = 0 and the five
deployments at x = 1..5.  Nothing is re-run; only the labels are Chinese.
"""

from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 与论文表格一致：名义 MPC 与第 1--5 次部署的均值横向误差（mm）
DATA = {
    "50 ms 延迟": dict(nominal=5.83, rounds=[2.65, 3.41, 2.93, 2.11, 1.84], log=False),
    "单侧驱动力不足": dict(nominal=30.90, rounds=[3.02, 1.99, 3.39, 4.03, 3.45], log=True),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                         "legend.frameon": False, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    for ax, (title, d) in zip(axes, DATA.items()):
        xs = [0] + list(range(1, len(d["rounds"]) + 1))
        ys = [d["nominal"]] + d["rounds"]
        # 名义 MPC（x=0）与第 1 次部署之间也用线连起来，便于看出起点到第一次部署的下降
        ax.plot(xs, ys, "-", color="#1f77b4", lw=1.4, zorder=2)
        ax.plot(xs[1:], ys[1:], "o", color="#1f77b4", ms=4.5, label="零阶 GP-MPC（默认）", zorder=3)
        ax.plot([0], [ys[0]], "s", color="#7f7f7f", ms=6, label="名义 MPC", zorder=4)
        ax.axhline(ys[0], color="#7f7f7f", lw=1.0, ls=":", zorder=1)
        for x, y in zip(xs[1:], ys[1:]):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=7.5, color="#1f77b4")
        ax.annotate(f"{ys[0]:.2f}", (0, ys[0]), textcoords="offset points",
                    xytext=(4, 6), ha="left", fontsize=7.5, color="#555555")
        if d["log"]:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("部署次序")
        ax.set_ylabel(r"均值 $|\bar d|$ (mm)")
        ax.set_xticks(xs)
        ax.set_xlim(-0.4, len(xs) - 0.5)
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, "real_online_rounds.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()