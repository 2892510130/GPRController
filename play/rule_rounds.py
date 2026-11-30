"""Round-based comparison of the online update rules (section 4.6.2.4).

Six arms = three update rules x {no expansion, expansion}::

    osvgp      rank-one variational recursion            (update_method="vfe")
    osvgp_add  the same recursion + inducing expansion
    bijl       non-variational FITC moment matching      (update_method="bijl")
    bijl_add   the same + inducing expansion
    agp        fixed-length sliding window of data       (update_method="window")
    agp_add    the same + inducing expansion

Expansion is one shared rule for every method: ``check_new_inducing_var``
exceeding 1% of the prior variance adds a point, and nothing is ever pruned
(pruning needs a full re-fit, which does not fit the control budget).

Four scenes = two abnormal training conditions x two deployment tracks::

    bad_wheel / same     model trained on the wheel-fault recording, deployed on
                         the same track under the normal condition
    bad_wheel / cross    the same model deployed on the mirrored track
    delay / same         model trained on the 50 ms delay recording, same track
    delay / cross        the same model deployed on the mirrored track

Deployment is always the normal condition, so every arm has to forget the wrong
prior induced by the abnormal training condition. Round 0 fits the model and
performs no online update; round r >= 1 loads the model saved at the end of
round r-1 and keeps updating.

The online model uses the uninformed (unit) hyper-parameters of the 4.6.2.3
"default" class by default; ``--params trained`` switches to the GPy-fitted ones.

Usage::

    python -m play.rule_rounds --rounds 10
    python -m play.rule_rounds --rounds 10 --params trained
    python -m play.rule_rounds --rounds 10 --tracks same
    python -m play.rule_rounds --rounds 10 --no-noise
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

TRAIN_TRACK = "config/track/full_track_opt.yaml"
TRACKS = {
    "same": "config/track/full_track_opt.yaml",
    "cross": "config/track/full_track_mirror.yaml",
}

# abnormal conditions used for recording / training; deployment is the normal one
TRAIN_SCENARIOS = {
    # one side keeps 92.5% of the commanded wheel speed
    "bad_wheel": dict(delay_window=1, bad_wheel=True, wheel_left=0.925, wheel_right=1.0),
    # delay_window=2 buffers the command by 1 step = 50 ms at dt = 0.05 s
    # (delay_window=3 would be 100 ms)
    "delay": dict(delay_window=2, bad_wheel=False, wheel_left=0.975, wheel_right=1.0),
}
# normal condition used for deployment
TEST_SCENARIO = dict(delay_window=1, bad_wheel=False, wheel_left=0.975, wheel_right=1.0)

# display name -> gaussian.update_method
RULES = {
    "osvgp": "vfe",
    "bijl": "bijl",
    "agp": "window",
}

FIELDS = ["train_scenario", "test_track", "arm", "rule", "incremental", "noise",
          "round", "steps", "terminated", "mean_lat", "max_lat", "mean_head",
          "max_head", "m_final", "ms_per_step"]

SUMMARY_FIELDS = ["train_scenario", "test_track", "arm", "mean_lat_r1_9",
                  "mean_lat_r9", "max_lat_r1_9", "mean_head_r1_9", "mean_head_r9",
                  "m_final", "ms_per_step"]


def arms(names=None, expand=True, only_add=False) -> list[dict]:
    """Build the arm list; every rule gets an expansion variant when ``expand``."""
    out = []
    for name in (names or list(RULES)):
        if not only_add:
            out.append(dict(arm=name, rule=RULES[name], incremental=False))
        if expand:
            out.append(dict(arm=f"{name}_add", rule=RULES[name], incremental=True))
    return out


def run_round(arm, rule, incremental, rnd, noise, track, track_path, data_path,
              n_data, params, prefix, window_size=0, log_tag=None,
              inducing_cap=3.0):
    cfg = Config.from_yaml(BASE_CONFIG)
    for key, value in TEST_SCENARIO.items():
        setattr(cfg.sim, key, value)
    cfg.sim.add_noise = noise
    cfg.mpc.R = np.diag([0.1, 0.1])
    cfg.mpc.max_input = [1.0, 1.5]
    cfg.mpc.record_data = False
    cfg.mpc.print_time = False
    stem = log_tag or arm
    cfg.mpc.log_path = f"{OUT_DIR}/rr_{stem}_{'n' if noise else 'nn'}_{rnd}.txt"

    cfg.gaussian.gpr_method = 0
    cfg.gaussian.update_mu_su = rnd > 0        # round 0: no online update
    cfg.gaussian.add_mu_su = incremental and rnd > 0
    cfg.gaussian.update_method = rule
    cfg.gaussian.lambda_ = 0.99 if rule == "window" else 1.0
    cfg.gaussian.window_size = window_size
    cfg.gaussian.inducing_cap_ratio = inducing_cap
    cfg.gaussian.path = data_path
    cfg.gaussian.total_data_number = n_data
    cfg.gaussian.params = params
    cfg.gaussian.read_model = rnd > 0          # round 0: fit, later: read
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
    except Exception:
        m_final = "-"
    return dict(
        arm=arm, rule=rule, incremental=int(incremental),
        noise=int(noise), round=rnd, steps=steps,
        terminated=bool(getattr(runner, "simulation_finished", False)),
        mean_lat=float(err[:, 0].mean()), max_lat=float(err[:, 0].max()),
        mean_head=float(err[:, 1].mean()), max_head=float(err[:, 1].max()),
        m_final=m_final, ms_per_step=round(1000.0 * sim_s / max(steps, 1), 2),
    )


def summarise(rows) -> list[dict]:
    groups = {}
    for row in rows:
        key = (row["train_scenario"], row["test_track"], row["arm"])
        groups.setdefault(key, []).append(row)

    out = []
    for (scenario, track, arm), group in groups.items():
        group = sorted(group, key=lambda r: int(r["round"]))
        tail = [r for r in group if int(r["round"]) >= 1]
        last = group[-1]
        out.append(dict(
            train_scenario=scenario, test_track=track, arm=arm,
            mean_lat_r1_9=round(float(np.mean([r["mean_lat"] for r in tail])) * 1000, 3),
            mean_lat_r9=round(float(last["mean_lat"]) * 1000, 3),
            max_lat_r1_9=round(float(np.mean([r["max_lat"] for r in tail])) * 1000, 3),
            mean_head_r1_9=round(float(np.mean([r["mean_head"] for r in tail])), 5),
            mean_head_r9=round(float(last["mean_head"]), 5),
            m_final=last["m_final"],
            ms_per_step=round(float(np.mean([r["ms_per_step"] for r in group])), 2),
        ))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--tag", default=None,
                    help="artifact prefix (default: rr_<params>)")
    ap.add_argument("--params", choices=["default", "trained"], default="default",
                    help="hyper-parameters of the online model")
    ap.add_argument("--train-scenarios", nargs="*", default=list(TRAIN_SCENARIOS),
                    choices=list(TRAIN_SCENARIOS))
    ap.add_argument("--tracks", nargs="*", default=list(TRACKS), choices=list(TRACKS))
    ap.add_argument("--rules", nargs="*", default=list(RULES), choices=list(RULES))
    ap.add_argument("--no-expand", action="store_true",
                    help="only run the non-expanding arms (3 instead of 6)")
    ap.add_argument("--add-only", action="store_true",
                    help="only run the expansion arms (used to re-measure after "
                         "changing the inducing-point cap)")
    ap.add_argument("--window-size", type=int, default=0,
                    help="buffer length of the agp rule (0 = keep the whole training set)")
    ap.add_argument("--inducing-cap", type=float, default=3.0,
                    help="expansion cap as a multiple of inducing_data_number "
                         "(the thesis 4.6.2.3 experiment used 10)")
    ap.add_argument("--no-noise", action="store_true",
                    help="disable process noise for recording, training and deployment")
    args = ap.parse_args()

    tag = args.tag or f"rr_{args.params}"
    os.makedirs(OUT_DIR, exist_ok=True)
    train_track = Trajectory(TRAIN_TRACK)
    tracks = {name: Trajectory(TRACKS[name]) for name in args.tracks}

    noise = not args.no_noise
    rows = []

    csv_path = os.path.join(OUT_DIR, f"{tag}_rounds.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()

        for scenario in args.train_scenarios:
            level = "n" if noise else "nn"
            train_tag = f"{tag}_train_{scenario}_{level}"
            print(f"\n=== train scenario={scenario} noise={noise} ({train_tag}) ===",
                  flush=True)
            raw = record_nominal(scenario, train_tag, train_track,
                                 wheel_left=TRAIN_SCENARIOS[scenario].get("wheel_left"),
                                 add_noise=noise)
            data_path, n_data, fitted = train_from_record(
                raw, train_tag, 40, 3, 0, args.restarts
            )
            params = fitted if args.params == "trained" else default_params()

            for track_name, track in tracks.items():
                print(f"--- deployment track={track_name} ---", flush=True)
                for spec in arms(args.rules, expand=not args.no_expand,
                                 only_add=args.add_only):
                    prefix = f"log/save_{tag}_{scenario}_{track_name}_{spec['arm']}"
                    for rnd in range(args.rounds):
                        print(f"[{scenario}/{track_name} {spec['arm']} round={rnd}]",
                              flush=True)
                        try:
                            row = run_round(
                                spec["arm"], spec["rule"], spec["incremental"], rnd,
                                noise, track, TRACKS[track_name], data_path, n_data,
                                params, prefix, window_size=args.window_size,
                                log_tag=f"{tag}_{scenario}_{track_name}_{spec['arm']}",
                                inducing_cap=args.inducing_cap,
                            )
                        except Exception as exc:
                            print(f"    FAILED: {type(exc).__name__}: {exc}", flush=True)
                            continue
                        row["train_scenario"] = scenario
                        row["test_track"] = track_name
                        writer.writerow({k: row[k] for k in FIELDS})
                        fh.flush()
                        rows.append(row)
                        print("    mean|lat|={:.5f} max|lat|={:.5f} mean|head|={:.5f} "
                              "steps={} M={} {:.1f} ms/step".format(
                                  row["mean_lat"], row["max_lat"], row["mean_head"],
                                  row["steps"], row["m_final"], row["ms_per_step"]),
                              flush=True)

    summary = summarise(rows)
    summary_path = os.path.join(OUT_DIR, f"{tag}_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)

    print(f"\nresults -> {csv_path}")
    print(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()