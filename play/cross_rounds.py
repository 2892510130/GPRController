"""Round-based cross-domain experiment (section 4.6.2.4 of the thesis).

Mirrors ``play.unlearn_rounds`` / ``play.rule_rounds``: the model is trained on
``full_track_opt`` under the 50 ms delay scenario and deployed on the mirrored
loop under the *same* delay, for ``--rounds`` episodes. Round 0 fits the model
and performs no online update; round r >= 1 loads the model saved at the end of
round r-1 and keeps updating.

The four configurations of the online-learning subsection are the default set::

    trained, no expansion      GPy maximum-likelihood hyper-parameters
    trained, expansion         + threshold-triggered inducing points
    default, no expansion      unit hyper-parameters (uninformed prior)
    default, expansion         + threshold-triggered inducing points

``--arms all`` adds the two optional arms that use the posterior-variance
criterion instead of the residual-subspace threshold.  ``--arms core`` (default)
keeps the four; the summary and the figure follow the same switch, and both can
also be produced from an existing CSV with ``--summary-only``.

Usage::

    python -m play.cross_rounds --rounds 10                 # 4 arms
    python -m play.cross_rounds --rounds 10 --arms all      # 6 arms
    python -m play.cross_rounds --summary-only              # redraw from CSV
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np

from controller import MPCList
from play.mpc_closed_loop import SimulationRunner
from play.pipeline_sweep import record_nominal, train_from_record
from play.unlearn_rounds import default_params
from trajectory import Trajectory
from utils import Config

BASE_CONFIG = "config/mpc/linear_mpc_frenet.yaml"
TRAIN_TRACK = "config/track/full_track_opt.yaml"
TEST_TRACK = "config/track/full_track_mirror.yaml"
OUT_DIR = "log/sweep"

# both stages keep the 50 ms communication delay (delay_window=2 -> one step)
SCENARIO = dict(delay_window=2, bad_wheel=False, wheel_left=0.975, wheel_right=1.0)

# arm -> params, update_mu_su, add_mu_su, criterion, threshold, ratio
ARMS = {
    "trained-noninc":   dict(params="trained", add=False, criterion="subspace", threshold=0.01, ratio=3.5),
    "trained-inc":      dict(params="trained", add=True,  criterion="subspace", threshold=0.01, ratio=3.5),
    "default-noninc":   dict(params="default", add=False, criterion="subspace", threshold=0.01, ratio=3.5),
    "default-inc":      dict(params="default", add=True,  criterion="subspace", threshold=0.01, ratio=3.5),
    # optional: the posterior-variance criterion, incremental only
    "trained-inc-var":  dict(params="trained", add=True,  criterion="variance", threshold=0.01, ratio=3.5),
    "default-inc-var":  dict(params="default", add=True,  criterion="variance", threshold=0.01, ratio=3.5),
}
CORE_ARMS = ["trained-noninc", "trained-inc", "default-noninc", "default-inc"]
EXTRA_ARMS = ["trained-inc-var", "default-inc-var"]

LABELS = {
    "trained-noninc": "trained params, no expansion",
    "trained-inc": "trained params + expansion",
    "default-noninc": "default params, no expansion",
    "default-inc": "default params + expansion",
    "trained-inc-var": "trained params + variance expansion",
    "default-inc-var": "default params + variance expansion",
}
STYLE = {
    "trained-noninc": dict(color="#7f7f7f", ls="--", marker="s"),
    "trained-inc": dict(color="#d62728", ls="-", marker="^"),
    "default-noninc": dict(color="#1f77b4", ls="--", marker="o"),
    "default-inc": dict(color="#2ca02c", ls="-", marker="D"),
    "trained-inc-var": dict(color="#ff7f0e", ls=":", marker="v"),
    "default-inc-var": dict(color="#9467bd", ls=":", marker="P"),
}

FIELDS = ["arm", "params", "add", "criterion", "round", "steps", "mean_lat",
          "max_lat", "mean_head", "max_head", "m_final", "triggers", "ms_per_step"]


def run_round(arm, rnd, track, data_path, n_data, param_sets, prefix, add_noise=True):
    spec = ARMS[arm]
    cfg = Config.from_yaml(BASE_CONFIG)
    for key, value in SCENARIO.items():
        setattr(cfg.sim, key, value)
    cfg.sim.add_noise = add_noise
    cfg.mpc.R = np.diag([0.1, 0.1])
    cfg.mpc.max_input = [1.0, 1.5]
    cfg.mpc.record_data = False
    cfg.mpc.print_time = False
    cfg.mpc.log_path = f"{OUT_DIR}/cr_{arm}_{rnd}.txt"

    cfg.gaussian.gpr_method = 0
    cfg.gaussian.update_mu_su = rnd > 0
    cfg.gaussian.add_mu_su = bool(spec["add"]) and rnd > 0
    cfg.gaussian.update_method = "vfe"
    cfg.gaussian.lambda_ = 1.0
    cfg.gaussian.inducing_criterion = spec["criterion"]
    cfg.gaussian.inducing_threshold = spec["threshold"]
    cfg.gaussian.variance_ratio = spec["ratio"]
    cfg.gaussian.path = data_path
    cfg.gaussian.total_data_number = n_data
    cfg.gaussian.params = param_sets[spec["params"]]
    cfg.gaussian.read_model = rnd > 0
    cfg.gaussian.save_path = prefix
    cfg.gaussian.load_path = prefix
    np.random.seed(0)

    t0 = time.perf_counter()
    mpc = MPCList[cfg.mpc.mpc_name](cfg, track.path, track.speed_profile)
    runner = SimulationRunner(mpc, cfg)
    runner.run_full_simulation()
    sim_s = time.perf_counter() - t0
    mpc.save_model()
    mpc.logger.close_log()

    err = np.abs(np.asarray(runner.state, dtype=float))
    steps = int(err.shape[0])
    try:
        m_final = "/".join(str(gp.M) for gp in mpc.model.gaussian_model.gps)
        triggers = sum(gp.M for gp in mpc.model.gaussian_model.gps) - 80
    except Exception:
        m_final, triggers = "-", -1
    return dict(
        arm=arm, params=spec["params"], add=int(spec["add"]),
        criterion=spec["criterion"], round=rnd, steps=steps,
        mean_lat=float(err[:, 0].mean()), max_lat=float(err[:, 0].max()),
        mean_head=float(err[:, 1].mean()), max_head=float(err[:, 1].max()),
        m_final=m_final, triggers=int(triggers),
        ms_per_step=round(1000.0 * sim_s / max(steps, 1), 2),
    )


def load_rows(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for row in rows:
        row["round"] = int(row["round"])
        for key in ("mean_lat", "max_lat", "mean_head", "max_head", "ms_per_step"):
            row[key] = float(row[key])
    return rows


def summarise(rows, arms):
    print(f"\n{'arm':<17}{'r0 |d|':>9}{'r4 |d|':>9}{'r9 |d|':>9}"
          f"{'r0 |th|':>10}{'r4 |th|':>10}{'r9 |th|':>10}{'M':>10}")
    for arm in arms:
        sel = sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["round"])
        if not sel:
            continue
        by = {r["round"]: r for r in sel}
        r0, r4, r9 = by.get(0), by.get(4, sel[-1]), by.get(9, sel[-1])
        print(f"{arm:<17}{r0['mean_lat'] * 1000:>9.2f}{r4['mean_lat'] * 1000:>9.2f}"
              f"{r9['mean_lat'] * 1000:>9.2f}"
              f"{r0['mean_head']:>10.4f}{r4['mean_head']:>10.4f}{r9['mean_head']:>10.4f}"
              f"{r9['m_final']:>10}")


def plot(rows, arms, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.8,
                         "legend.frameon": False, "axes.grid": True,
                         "grid.alpha": 0.3, "grid.linewidth": 0.5})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    for ax, key, ylabel, scale in ((axes[0], "mean_lat", "mean $|d|$ (mm)", 1000.0),
                                   (axes[1], "mean_head", r"mean $|\theta_e|$ (rad)", 1.0)):
        for arm in arms:
            sel = sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["round"])
            if not sel:
                continue
            ax.plot([r["round"] for r in sel], [r[key] * scale for r in sel],
                    lw=1.3, ms=3.2, label=LABELS[arm], **STYLE[arm])
        ax.set_xlabel("round")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(0, 10))
    axes[0].legend(fontsize=6.2, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    if path.endswith(".png"):
        # a vector copy for the thesis
        fig.savefig(path[:-4] + ".pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--arms", choices=["core", "all"], default="core",
                    help="core = the four configurations of the online-learning "
                         "subsection; all = core + the two variance-criterion arms")
    ap.add_argument("--tag", default="cross_rounds")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--summary-only", action="store_true",
                    help="skip the simulation and only summarise/plot an existing CSV")
    args = ap.parse_args()

    arms = CORE_ARMS + (EXTRA_ARMS if args.arms == "all" else [])
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, f"{args.tag}_rounds.csv")

    if args.summary_only:
        rows = load_rows(csv_path)
    else:
        add_noise = not args.no_noise
        train_track = Trajectory(TRAIN_TRACK)
        test_track = Trajectory(TEST_TRACK)

        raw = record_nominal("delay", f"{args.tag}_train", train_track,
                             add_noise=add_noise)
        data_path, n_data, fitted = train_from_record(
            raw, f"{args.tag}_train", 40, 3, 0, args.restarts
        )
        param_sets = {"trained": fitted, "default": default_params()}

        rows = []
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            for arm in arms:
                prefix = f"log/save_{args.tag}_{arm}"
                for rnd in range(args.rounds):
                    print(f"[{arm} round={rnd}]", flush=True)
                    row = run_round(arm, rnd, test_track, data_path, n_data,
                                    param_sets, prefix, add_noise=add_noise)
                    rows.append(row)
                    writer.writerow(row)
                    fh.flush()
                    print("    mean|lat|={:.2f} mm  max|lat|={:.2f} mm  mean|head|={:.4f}  "
                          "M={} triggers={} {:.1f} ms/step".format(
                              row["mean_lat"] * 1000, row["max_lat"] * 1000,
                              row["mean_head"], row["m_final"], row["triggers"],
                              row["ms_per_step"]), flush=True)

    present = [a for a in arms if any(r["arm"] == a for r in rows)]
    summarise(rows, present)
    fig_path = os.path.join(OUT_DIR, f"{args.tag}_{len(present)}arms.png")
    plot(rows, present, fig_path)
    print(f"\nresults -> {csv_path}\nfigure  -> {fig_path}")


if __name__ == "__main__":
    main()