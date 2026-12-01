"""Multi-round comparison of the three zero-order online update rules.

Design (section 4.6.2.5 of the thesis)
--------------------------------------
The update rule is the only variable: every arm starts from the same fitted
model (trained on the 50 ms delay recording of the original track), keeps the
same 40 inducing points, and only differs in how the posterior is maintained.

    osvgp   rank-one variational recursion (this work)
    bijl    sequential moment matching on the FITC factors
    agp     fixed-length sliding window over the data buffer

Each rule is also run with the threshold-triggered inducing-point expansion
switched on (``*_add``), so rule x expansion interaction can be seen.

The deployment is a two-phase schedule (default ``mirror:delay*5,mirror:normal*5``):

* phase 1 - the mirrored track *with* the delay: a genuine input-domain shift;
* phase 2 - the same mirrored track *without* the delay: the domain is now the
  one the model has just adapted to, only the operating condition changes.

So the same run contains a cross-domain phase and a same-domain phase, and each
phase boundary produces one transient whose decay speed is what the three rules
are compared on.

Round 0 of every arm fits the model and performs no online update; round r >= 1
loads the model saved at the end of round r-1.

Usage::

    python -m play.rule_rounds                          # 10 rounds, 1 seed
    python -m play.rule_rounds --seeds 3                # average three seeds
    python -m play.rule_rounds --params trained         # one parameter set
    python -m play.rule_rounds --plan "same:normal*10"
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
OUT_DIR = "log/sweep"

TRACKS = {
    "same": "config/track/full_track_opt.yaml",
    "mirror": "config/track/full_track_mirror.yaml",
}
TRAIN_TRACK = "same"

SCENARIOS = {
    "normal": dict(delay_window=1, bad_wheel=False, wheel_left=0.975, wheel_right=1.0),
    # delay_window=2 buffers the command by one step = 50 ms at dt = 0.05 s
    "delay": dict(delay_window=2, bad_wheel=False, wheel_left=0.975, wheel_right=1.0),
    "bad_wheel": dict(delay_window=1, bad_wheel=True, wheel_left=0.925, wheel_right=1.0),
}
DEFAULT_PLAN = "mirror:delay*5,mirror:normal*5"

ARMS = {
    "osvgp": ("vfe", False),
    "osvgp_add": ("vfe", True),
    "bijl": ("bijl", False),
    "bijl_add": ("bijl", True),
    "agp": ("window", False),
    "agp_add": ("window", True),
}
LABEL = {
    "osvgp": "OSVGP", "osvgp_add": "OSVGP（扩充）",
    "bijl": "Bijl", "bijl_add": "Bijl（扩充）",
    "agp": "ASGP（滑动窗口）", "agp_add": "ASGP（滑动窗口，扩充）",
}
STYLE = {
    "osvgp": dict(color="#1f77b4", ls="-", marker="o"),
    "osvgp_add": dict(color="#1f77b4", ls="--", marker="o"),
    "bijl": dict(color="#d62728", ls="-", marker="^"),
    "bijl_add": dict(color="#d62728", ls="--", marker="^"),
    "agp": dict(color="#2ca02c", ls="-", marker="D"),
    "agp_add": dict(color="#2ca02c", ls="--", marker="D"),
}

FIELDS = ["params", "arm", "seed", "round", "track", "scenario", "steps",
          "mean_lat", "max_lat", "mean_head", "max_head", "head20_lat",
          "head20_head", "recover_steps", "m_final", "triggers", "ms_per_step"]
HEAD_STEPS = 20


def parse_plan(plan: str) -> list[dict]:
    """``"mirror:delay*5,normal*5"`` -> per-round {track, scenario} entries."""
    entries = []
    for part in plan.split(","):
        part = part.strip()
        if not part:
            continue
        spec, _, count = part.partition("*")
        spec = spec.strip()
        track, _, scenario = spec.partition(":")
        track = track.strip() or TRAIN_TRACK
        scenario = (scenario or "normal").strip()
        if track not in TRACKS:
            raise ValueError(f"unknown track '{track}'")
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario '{scenario}'")
        entries.extend([dict(track=track, scenario=scenario)] * (int(count) if count else 1))
    return entries


def run_round(arm, rnd, entry, track, data_path, n_data, params, prefix,
              seed=0, add_noise=True):
    rule, expand = ARMS[arm]
    cfg = Config.from_yaml(BASE_CONFIG)
    for key, value in SCENARIOS[entry["scenario"]].items():
        setattr(cfg.sim, key, value)
    cfg.sim.add_noise = add_noise
    cfg.mpc.R = np.diag([0.1, 0.1])
    cfg.mpc.max_input = [1.0, 1.5]
    cfg.mpc.record_data = False
    cfg.mpc.print_time = False
    cfg.mpc.log_path = f"{OUT_DIR}/rr_{arm}_{seed}_{rnd}.txt"

    cfg.gaussian.gpr_method = 0
    cfg.gaussian.update_method = rule
    cfg.gaussian.lambda_ = 1.0
    cfg.gaussian.update_mu_su = rnd > 0
    cfg.gaussian.add_mu_su = bool(expand) and rnd > 0
    cfg.gaussian.inducing_criterion = "subspace"
    cfg.gaussian.inducing_threshold = 0.01
    cfg.gaussian.path = data_path
    cfg.gaussian.total_data_number = n_data
    cfg.gaussian.params = params
    cfg.gaussian.read_model = rnd > 0
    cfg.gaussian.save_path = prefix
    cfg.gaussian.load_path = prefix
    np.random.seed(seed)

    t0 = time.perf_counter()
    mpc = MPCList[cfg.mpc.mpc_name](cfg, track.path, track.speed_profile)
    runner = SimulationRunner(mpc, cfg)
    runner.run_full_simulation()
    sim_s = time.perf_counter() - t0
    mpc.save_model()
    mpc.logger.close_log()

    err = np.abs(np.asarray(runner.state, dtype=float))
    steps = int(err.shape[0])

    head = float(err[:HEAD_STEPS, 0].mean())
    head_h = float(err[:HEAD_STEPS, 1].mean())
    steady = float(np.median(err[-max(20, steps // 10):, 0]))
    tol = 1.5 * max(steady, 1e-6)
    smooth = np.convolve(err[:, 0], np.ones(10) / 10, mode="valid")
    peak = int(np.argmax(err[:, 0]))
    after = np.where(smooth <= tol)[0]
    after = after[after > peak]
    recover = int(after[0]) if after.size else steps - peak

    try:
        m_final = "/".join(str(gp.M) for gp in mpc.model.gaussian_model.gps)
        triggers = sum(gp.M for gp in mpc.model.gaussian_model.gps) - 80
    except Exception:
        m_final, triggers = "-", -1
    return dict(
        arm=arm, seed=seed, round=rnd, track=entry["track"],
        scenario=entry["scenario"], steps=steps,
        mean_lat=float(err[:, 0].mean()), max_lat=float(err[:, 0].max()),
        mean_head=float(err[:, 1].mean()), max_head=float(err[:, 1].max()),
        head20_lat=head, head20_head=head_h, recover_steps=recover,
        m_final=m_final, triggers=int(triggers),
        ms_per_step=round(1000.0 * sim_s / max(steps, 1), 2),
    )


def _segments(plan):
    starts = [0] + [i for i in range(1, len(plan)) if plan[i] != plan[i - 1]]
    return starts


def plot(rows, param_name, plan, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "font.size": 8, "axes.linewidth": 0.8,
                         "legend.frameon": False, "axes.grid": True,
                         "grid.alpha": 0.3, "grid.linewidth": 0.5})
    rounds = list(range(len(plan)))
    starts = _segments(plan)
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.2))
    for ax, key, ylabel, scale in (
            (axes[0], "mean_lat", r"全轮均值 $|d|$ (mm)", 1000.0),
            (axes[1], "max_lat", r"轮内峰值 $|d|$ (mm)", 1000.0)):
        for arm in ARMS:
            series = []
            for r in rounds:
                vals = [row[key] for row in rows
                        if row["params"] == param_name and row["arm"] == arm
                        and row["round"] == r]
                series.append(np.mean(vals) * scale if vals else np.nan)
            ax.plot(rounds, series, lw=1.3, ms=3.2, label=LABEL[arm], **STYLE[arm])
        for i, s in enumerate(starts):
            if i == 0:
                continue
            ax.axvline(s - 0.5, color="0.35", lw=0.9, ls=":")
            name = f"{plan[s]['track']}/{plan[s]['scenario']}"
            ax.annotate(name, (s - 0.45, 1.0), xycoords=("data", "axes fraction"),
                        fontsize=6, va="top", ha="left", color="0.35")
        ax.set_xlabel("轮次")
        ax.set_ylabel(ylabel)
        ax.set_xticks(rounds)
    axes[0].legend(fontsize=6.2, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    if path.endswith(".png"):
        fig.savefig(path[:-4] + ".pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", default=DEFAULT_PLAN,
                    help="per-round schedule, e.g. 'mirror:delay*5,mirror:normal*5'")
    ap.add_argument("--params", choices=["both", "trained", "default"], default="both")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--train-scenario", default="delay", choices=list(SCENARIOS))
    ap.add_argument("--tag", default="rule_rounds")
    ap.add_argument("--no-noise", action="store_true")
    args = ap.parse_args()

    plan = parse_plan(args.plan)
    rounds = len(plan)
    param_sets_wanted = ["trained", "default"] if args.params == "both" else [args.params]

    os.makedirs(OUT_DIR, exist_ok=True)
    add_noise = not args.no_noise
    track_objs = {name: Trajectory(path) for name, path in TRACKS.items()}

    raw = record_nominal(args.train_scenario, f"{args.tag}_train",
                         track_objs[TRAIN_TRACK], add_noise=add_noise)
    data_path, n_data, fitted = train_from_record(
        raw, f"{args.tag}_train", 40, 3, 0, args.restarts)
    pools = {"trained": fitted, "default": default_params()}

    rows = []
    csv_path = os.path.join(OUT_DIR, f"{args.tag}_rounds.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for param_name in param_sets_wanted:
            for arm in ARMS:
                for seed in range(args.seeds):
                    prefix = f"log/save_{args.tag}_{param_name}_{arm}_{seed}"
                    for rnd, entry in enumerate(plan):
                        print(f"[{param_name} {arm} seed={seed} round={rnd} "
                              f"{entry['track']}/{entry['scenario']}]", flush=True)
                        row = run_round(arm, rnd, entry, track_objs[entry["track"]],
                                        data_path, n_data, pools[param_name], prefix,
                                        seed=seed, add_noise=add_noise)
                        row["params"] = param_name
                        rows.append(row)
                        writer.writerow(row)
                        fh.flush()
                        print("    mean|lat|={:.2f} mm  peak={:.1f} mm  mean|head|={:.4f}"
                              "  M={} trig={} {:.1f} ms/step".format(
                                  row["mean_lat"] * 1000, row["max_lat"] * 1000,
                                  row["mean_head"], row["m_final"], row["triggers"],
                                  row["ms_per_step"]), flush=True)

    starts = _segments(plan)
    marks = sorted(set([s - 1 for s in starts if s > 0] + starts + [rounds - 1]))
    header = "  ".join(f"r{m}" for m in marks)
    for label, key, scale in (("whole round", "mean_lat", 1000.0),
                              ("peak", "max_lat", 1000.0)):
        print(f"\n--- {label}  (mm) ---")
        print(" " * 26 + header)
        for param_name in param_sets_wanted:
            for arm in ARMS:
                vals = []
                for m in marks:
                    sel = [r[key] * scale for r in rows
                           if r["params"] == param_name and r["arm"] == arm
                           and r["round"] == m]
                    vals.append(np.mean(sel) if sel else np.nan)
                ms = np.mean([r["ms_per_step"] for r in rows
                              if r["params"] == param_name and r["arm"] == arm])
                print(f"{param_name + ' ' + arm:<26}" + "  ".join(f"{v:6.1f}" for v in vals)
                      + f"   {ms:5.1f} ms/step")
    short = [r for r in rows if int(r["steps"]) < 390]
    print(f"\nepisodes terminated early: {len(short)}")

    for param_name in param_sets_wanted:
        fig_path = os.path.join(OUT_DIR, f"{args.tag}_{param_name}.png")
        plot(rows, param_name, plan, fig_path)
        print(f"figure  -> {fig_path}")
    print(f"results -> {csv_path}")


if __name__ == "__main__":
    main()