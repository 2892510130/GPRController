"""Regenerate the three real-vehicle figures straight from the controller logs.

The logs live outside this repository (one file per deployment, written by the
on-board controller).  Each line is tagged, e.g.

    [MPC Controller] error  -0.004 -0.0099 0.0018 0.009
    [MPC Controller] mpc predict error   ...
    [MPC Controller] gpr predict error   ...

``error`` columns 0/1 are the lateral error (m) and the heading error (rad);
``mpc predict error`` / ``gpr predict error`` are the residual predicted by the
nominal model and by the GP, which gives the improvement in 6.3.

Figures
-------
``fig1``  control accuracy, 2 x 2 bars (condition x metric), four configurations
``fig2``  prediction improvement, 1 x 2 grouped bars (v and omega)
``fig3``  deployment sequence, 1 x 2 line plots (nominal at x = 0)

Usage
-----
    python -m play.real_vehicle_figures --logs "D:/data/graduate" \
        --outdir ../zjuthesis/figure/gpmpc

Without ``--outdir`` the PDFs go to ``log/sweep/real_figures``.
``--only fig1 fig2`` restricts which figures are produced.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np

DEFAULT_LOGS = r"C:\Users\pc\Desktop\Personal\Code\KnowledgeGallery\Graduate_Data\graduate"

# configuration name -> tag, colour
CONFIGS = [
    ("名义", "nominal", "#B0B0B0"),
    ("零阶\n（默认）", "z_def", "#4E79A7"),
    ("零阶\n（训练）", "z_trn", "#F28E2B"),
    ("一阶\n（训练）", "o_trn", "#E15759"),
]

FILES = {
    "delay": {
        "nominal": "delay1_nominal.txt",
        "z_def": "delay1_nog_notrained.txt",
        "z_trn": "delay1_nog_trained.txt",
        "o_trn": "delay1_g_trained1.txt",
    },
    "bad": {
        "nominal": "bad_wheel_95100.txt",
        "z_def": "bad_nog_notrained2.txt",
        "z_trn": "bad_nog_trained.txt",
        "o_trn": "bad_g_trained.txt",
    },
}
TITLES = {"delay": "（a）50 ms 通信延迟", "bad": "（b）单侧驱动力不足"}

# nominal deployment + four update rounds, zero-order default configuration
ROUNDS = {
    "delay": ["delay1_nog_notrained.txt"]
             + [f"delay1_nog_notrained_update{i}.txt" for i in (1, 2, 3, 4)],
    "bad": ["bad_nog_notrained2.txt"]
           + [f"bad_nog_notrained_update{i}.txt" for i in (1, 2, 3, 4)],
}

TAGS = {
    "[MPC Controller] error": "error",
    "[MPC Controller] mpc predict error": "mpc_err",
    "[MPC Controller] gpr predict error": "gpr_err",
}
NUM = re.compile(r"-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")


def read_log(path: str | Path) -> dict[str, np.ndarray]:
    """Parse one controller log into arrays, one row per control step."""
    cols: dict[str, list[list[float]]] = {k: [] for k in TAGS.values()}
    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            for tag, key in TAGS.items():
                if line.startswith(tag):
                    cols[key].append([float(x) for x in NUM.findall(line[len(tag):])])
                    break
    return {k: np.array(v) for k, v in cols.items() if v}


def tracking(logs: str, name: str) -> tuple[float, float]:
    """Mean lateral error (mm) and mean heading error (rad)."""
    err = np.abs(read_log(Path(logs) / name)["error"])
    return 1000.0 * err[:, 0].mean(), err[:, 1].mean()


def improvement(logs: str, name: str) -> tuple[float, float]:
    """Residual-prediction improvement of the GP over the nominal model (%)."""
    data = read_log(Path(logs) / name)
    mpc, gpr = np.abs(data["mpc_err"]), np.abs(data["gpr_err"])
    return (100.0 * (1.0 - gpr[:, 0].sum() / mpc[:, 0].sum()),
            100.0 * (1.0 - gpr[:, 1].sum() / mpc[:, 1].sum()))


def _style(plt) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.axisbelow": True,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "font.size": 9,
    })


def fig1(logs: str, outdir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 4.9))
    fig.subplots_adjust(hspace=0.42, wspace=0.24)

    for col, cond in enumerate(("delay", "bad")):
        lat = [tracking(logs, FILES[cond][k])[0] for _, k, _ in CONFIGS]
        head = [1000.0 * tracking(logs, FILES[cond][k])[1] for _, k, _ in CONFIGS]
        for row, (vals, ylabel, fmt) in enumerate((
                (lat, "均值横向误差 (mm)", "{:.2f}"),
                (head, r"均值航向误差 ($\times10^{-3}$ rad)", "{:.1f}"))):
            ax = axes[row][col]
            x = np.arange(len(CONFIGS))
            bars = ax.bar(x, vals, width=0.62, color=[c for _, _, c in CONFIGS],
                          edgecolor="white", linewidth=0.7, zorder=3)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v * 1.02, fmt.format(v),
                        ha="center", va="bottom", fontsize=7.6, color="#333333")
            ax.set_ylim(0, 1.16 * max(vals))
            ax.set_xticks(x)
            ax.set_xticklabels([lab for lab, _, _ in CONFIGS], fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8.5)
            ax.grid(axis="x", visible=False)
            if row == 0:
                ax.set_title(TITLES[cond], fontsize=10, fontweight="bold", pad=8)

    fig.savefig(os.path.join(outdir, "fig1_control_accuracy.pdf"))
    plt.close(fig)


def fig2(logs: str, outdir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    _style(plt)
    configs = CONFIGS[1:]                       # the nominal model is the baseline
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.25), sharey=True)
    fig.subplots_adjust(wspace=0.16)

    for ax, cond in zip(axes, ("delay", "bad")):
        dv = [improvement(logs, FILES[cond][k])[0] for _, k, _ in configs]
        dw = [improvement(logs, FILES[cond][k])[1] for _, k, _ in configs]
        x, w = np.arange(len(configs)), 0.36
        b1 = ax.bar(x - w / 2, dv, width=w, color=[c for _, _, c in configs],
                    edgecolor="white", linewidth=0.7, zorder=3)
        b2 = ax.bar(x + w / 2, dw, width=w, color=[c for _, _, c in configs],
                    alpha=0.45, edgecolor="white", linewidth=0.7, hatch="///", zorder=3)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}",
                        ha="center", va="bottom", fontsize=7.6, color="#333333")
        ax.set_xticks(x)
        ax.set_xticklabels([lab for lab, _, _ in configs], fontsize=8)
        ax.set_title(TITLES[cond], fontsize=10, fontweight="bold", pad=8)
        ax.set_ylim(0, 105)
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("预测误差下降幅度 (%)", fontsize=8.5)
    fig.legend(handles=[mpatches.Patch(facecolor="#888888", label="线速度 $v$"),
                        mpatches.Patch(facecolor="#888888", alpha=0.45, hatch="///",
                                       label="角速度 $\\omega$")],
               loc="lower center", ncol=2, fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, -0.07))
    fig.savefig(os.path.join(outdir, "fig2_prediction_accuracy.pdf"))
    plt.close(fig)


def fig3(logs: str, outdir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.1))
    for ax, cond in zip(axes, ("delay", "bad")):
        nominal = tracking(logs, FILES[cond]["nominal"])[0]
        rounds = [tracking(logs, name)[0] for name in ROUNDS[cond]]
        x = np.arange(1, len(rounds) + 1)
        ax.plot(x, rounds, "o-", color="#1f77b4", lw=1.4, ms=4.5,
                label="OSVGP-MPC（在线更新）")
        ax.plot([0, x[0]], [nominal, rounds[0]], "--", color="0.55", lw=0.9, zorder=1)
        ax.plot([0], [nominal], "s", color="0.35", ms=5.5, label="名义 MPC（无 GP）")
        ax.set_title(TITLES[cond][3:], fontsize=10, fontweight="bold", pad=8)
        ax.set_xlabel("部署次序")
        ax.set_ylabel("均值横向误差 (mm)")
        ax.set_xticks(range(0, 6))
        ax.set_xticklabels(["名义"] + [str(i) for i in range(1, 6)])
        if cond == "bad":
            ax.set_yscale("log")
        ax.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "real_online_rounds.pdf"))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", default=DEFAULT_LOGS, help="directory holding the controller logs")
    ap.add_argument("--outdir", default=os.path.join("log", "sweep", "real_figures"))
    ap.add_argument("--only", nargs="*", default=["fig1", "fig2", "fig3"],
                    choices=["fig1", "fig2", "fig3"])
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    for name in args.only:
        {"fig1": fig1, "fig2": fig2, "fig3": fig3}[name](args.logs, args.outdir)
        print(f"{name} -> {os.path.join(args.outdir, name)}")

    print("\n数值核对（均值横向误差 mm / 航向 rad / 预测改善 %）")
    for cond in ("delay", "bad"):
        for label, key, _ in CONFIGS:
            lat, head = tracking(args.logs, FILES[cond][key])
            dv, dw = improvement(args.logs, FILES[cond][key])
            print(f"  {cond:5s} {label.splitlines()[0]:<8} "
                  f"|d|={lat:6.2f}  |th|={head:.4f}  dv={dv:6.2f}  dw={dw:6.2f}")
    for cond in ("delay", "bad"):
        vals = " ".join(f"{tracking(args.logs, n)[0]:.2f}" for n in ROUNDS[cond])
        print(f"  {cond:5s} 部署序列: nominal {tracking(args.logs, FILES[cond]['nominal'])[0]:.2f} -> {vals}")


if __name__ == "__main__":
    main()