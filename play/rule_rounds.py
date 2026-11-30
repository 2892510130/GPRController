"""Round-based comparison of the online update rules (section 4.6.2.3 protocol).

Default matrix: 4 configurations x {noise, no noise} = 8 arms::

    vfe-noninc   rank-one variational recursion, no expansion (OSVGP)
    vfe-inc      the same recursion plus inducing-point expansion (OSVGP + add)
    bijl-noninc  non-variational FITC moment matching (Bijl & van Wingerden)
    window-noninc fixed-length sliding window, posterior rebuilt every step (ASGP)

Each arm runs ``--rounds`` control episodes under the *normal* condition, after
being trained on data recorded under the *wheel-fault* condition:

* round 0  fits the model from the recording and performs **no** online update
  (the "wrong prior" baseline);
* round r >= 1 loads the model saved at the end of round r-1 and keeps updating.

``incremental`` toggles ``gaussian.add_mu_su`` (threshold-triggered inducing-point
expansion). It is mechanically independent of the update rule, but it only makes
sense as a separate design axis for rules that do not already own an expansion
mechanism: Bijl is a pure mu/Su recursion, and AGP (``update_method="agp"``)
already ships its own marginal-contribution add/prune. ``--expand-rules`` adds
incremental arms for other rules if the question is "does expansion help rule X".

By default the online model uses the *uninformed* hyper-parameters of the 4.6.2.3
"default" class (unit signal variance, unit ARD length-scales, tiny likelihood
noise), because that is the regime in which the round-based protocol is meant to
show adaptation: a well-trained prior already fits the residuals, leaving little
for the update rules to improve. Pass ``--params trained`` to use the GPy-fitted
hyper-parameters instead; the recorded data and the optimized inducing inputs are
the same either way, so the two runs differ only in the kernel hyper-parameters.

Usage::

    python -m play.rule_rounds --rounds 10          # 8 arms, default hyper-parameters
    python -m play.rule_rounds --rounds 10 --params trained
    python -m play.rule_rounds --rounds 10 --train-scenario delay
    python -m play.rule_rounds --rounds 10 --no-noise   # deterministic, seed-free
    python -m play.rule_rounds --rounds 10 --expand-rules vfe bijl

    # sliding-window length study: 0 keeps the whole training set
    python -m play.rule_rounds --rounds 10 --rules window --only-noise \
        --train-scenario delay --window-size 100 --tag wsw_delay_100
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
TRACK = "config/track/full_track_opt.yaml"
OUT_DIR = "log/sweep"

# abnormal conditions used for recording / training; deployment is always the
# normal condition above, so each arm has to "forget" the abnormal dynamics.
TRAIN_SCENARIOS = {
    # one side keeps 92.5% of the commanded wheel speed
    "bad_wheel": dict(delay_window=1, bad_wheel=True, wheel_left=0.925, wheel_right=1.0),
    # 100 ms communication delay == 2 control steps at dt = 0.05 s
    "delay": dict(delay_window=2, bad_wheel=False, wheel_left=0.975, wheel_right=1.0),
}
# normal condition used for deployment
TEST_SCENARIO = dict(delay_window=1, bad_wheel=False, wheel_left=0.975, wheel_right=1.0)

RULES = ("vfe", "bijl", "window")

FIELDS = ["arm", "rule", "incremental", "noise", "round", "steps", "terminated",
          "mean_lat", "max_lat", "mean_head", "max_head", "m_final", "ms_per_step"]


def arms(rules=RULES, expand_rules=("vfe",)) -> list[dict]:
    """Build the arm list.

    ``add_mu_su`` is mechanically independent of the update rule, but it is only
    a meaningful *design axis* for the rules that do not already own an
    expansion mechanism. Bijl is a pure mu/Su recursion, and AGP already ships
    its own marginal-contribution add/prune, so pairing them with the flag asks
    a different question. The default therefore expands only ``vfe``, giving
    {vfe, vfe+add, bijl, window} = 4 arms per noise level.
    """
    out = []
    for rule in rules:
        out.append(dict(arm=f"{rule}-noninc", rule=rule, incremental=False))
        if rule in expand_rules:
            out.append(dict(arm=f"{rule}-inc", rule=rule, incremental=True))
    return out


def run_round(arm, rule, incremental, rnd, noise, track, data_path, n_data,
              params, prefix, window_size=0, log_tag=None):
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
    cfg.gaussian.lambda_ = 1.0
    cfg.gaussian.window_size = window_size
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--tag", default=None,
                    help="artifact prefix (default: rr_<params>_<train-scenario>)")
    ap.add_argument("--params", choices=["default", "trained"], default="default",
                    help="hyper-parameters of the online model: the uninformed unit "
                         "prior of the 4.6.2.3 'default' class (default), or the "
                         "GPy-fitted ones (trained)")
    ap.add_argument("--train-scenario", choices=list(TRAIN_SCENARIOS),
                    default="bad_wheel",
                    help="abnormal condition used for recording and training; "
                         "deployment is always the normal condition")
    ap.add_argument("--rules", nargs="*", default=list(RULES), choices=list(RULES))
    ap.add_argument("--window-size", type=int, default=0,
                    help="buffer length of the 'window' rule (0 = keep the whole "
                         "training set and rotate one row per step)")
    ap.add_argument("--no-noise", action="store_true",
                    help="disable process noise for recording, training and deployment")
    ap.add_argument("--only-noise", action="store_true",
                    help="run only the noisy half (skip the noise-free half)")
    ap.add_argument("--expand-rules", nargs="*", default=["vfe"],
                    choices=list(RULES),
                    help="rules that also get an 'incremental' arm (default: vfe only)")
    args = ap.parse_args()

    tag = args.tag or f"rr_{args.params}_{args.train_scenario}"
    os.makedirs(OUT_DIR, exist_ok=True)
    track = Trajectory(TRACK)
    train_spec = TRAIN_SCENARIOS[args.train_scenario]

    noise_levels = [False] if args.no_noise else [True, False]
    if args.only_noise:
        noise_levels = [True]

    csv_path = os.path.join(OUT_DIR, f"{tag}_rounds.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()

        for noise in noise_levels:
            level = "n" if noise else "nn"
            train_tag = f"{tag}_train_{level}"
            print(f"\n=== noise={noise}: recording + training ({train_tag}) ===", flush=True)
            raw = record_nominal(args.train_scenario, train_tag, track,
                                 wheel_left=train_spec.get("wheel_left"),
                                 add_noise=noise)
            data_path, n_data, fitted = train_from_record(
                raw, train_tag, 40, 3, 0, args.restarts
            )
            # ``--params default`` keeps the recorded data and the optimized
            # inducing inputs but replaces the hyper-parameters with the
            # uninformed unit prior, exactly as the 4.6.2.3 "default" class does.
            params = fitted if args.params == "trained" else default_params()
            print(f"[params] mode={args.params}", flush=True)

            for spec in arms(args.rules, args.expand_rules):
                prefix = f"log/save_{tag}_{level}_{spec['arm']}"
                for rnd in range(args.rounds):
                    label = f"{spec['arm']} noise={noise} round={rnd}"
                    print(f"[{label}]", flush=True)
                    try:
                        row = run_round(spec["arm"], spec["rule"], spec["incremental"],
                                        rnd, noise, track, data_path, n_data,
                                        params, prefix,
                                        window_size=args.window_size,
                                        log_tag=f"{tag}_{spec['arm']}")
                    except Exception as exc:
                        print(f"    FAILED: {type(exc).__name__}: {exc}", flush=True)
                        continue
                    writer.writerow(row)
                    fh.flush()
                    print("    mean|lat|={:.5f} max|lat|={:.5f} mean|head|={:.5f} "
                          "steps={} M={} {:.1f} ms/step".format(
                              row["mean_lat"], row["max_lat"], row["mean_head"],
                              row["steps"], row["m_final"], row["ms_per_step"]),
                          flush=True)

    print(f"\nresults -> {csv_path}")


if __name__ == "__main__":
    main()