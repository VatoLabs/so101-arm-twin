"""Command line: `so101-arm-twin fit <hf_dataset_id> --out DIR` and `so101-arm-twin score DIR`."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")


def _common(p):
    from .config import DEFAULT_CACHE
    p.add_argument("--cache", default=str(DEFAULT_CACHE), help="folder for downloaded datasets and the Menagerie model "
                   f"(default {DEFAULT_CACHE})")
    p.add_argument("--menagerie", help="folder with Menagerie's robotstudio_so101 (default: download the pinned "
                   "commit into the cache)")
    p.add_argument("--threads", type=int, default=8, help="rollout threads and worker processes (default 8)")
    p.add_argument("--offline", action="store_true", help="use only files already in the cache")


def _setup(a):
    from . import config, menagerie
    config.cache = Path(a.cache).expanduser()
    config.threads = a.threads
    config.offline = a.offline
    menagerie.use(a.menagerie)


def _report(arm, S):
    h = S["held_out"]
    mt, lag = S["moving_tip_mm"], S["time_lag_ms_median"]
    print(f"\n{arm['id']}: held-out moving tip RMS, {len(h['episodes'])} episodes, {h['moving_rows']} moving rows"
          + ("" if S["valid"] else "  (NOT VALID: too little held-out data or a non-finite replay)"))

    def ms(x):
        return "n/a" if x is None else f"{x:.0f} ms"

    print(f"  real arm lag behind its goal: {ms(lag['real'])}")
    label = {"stock": "stock Menagerie", "generic": "generic (pid5)"}
    for m, v in mt.items():
        line = f"  {label.get(m, m.replace('fit_', 'fitted, ')):<20s} {v:7.2f} mm   lag {ms(lag[m])}"
        if m in S["over_generic"]:
            r = S["over_generic"][m]
            line += (f"   {r['point']:.3f} x generic, 95 % CI [{r['lo']:.3f}, {r['hi']:.3f}], better on "
                     f"{h['beats_generic_episodes'][m]}/{h['n_compared']} episodes")
        print(line)
    if S["stall_scored"]:
        sp = S["stall_scored"]["pooled"]
        print(f"  stall group ({len(S['stall_scored']['episodes'])} episodes, not in the numbers above): "
              + ", ".join(f"{label.get(m, m)} {sp[m]['moving']['tip_mm']:.2f} mm" for m in mt if sp[m]["moving"]))


def cmd_fit(a):
    from . import pipeline, rules
    _setup(a)
    out = Path(a.out)
    try:
        arm = pipeline.select(a.dataset, out)
    except pipeline.Rejected as e:
        sys.exit(f"{a.dataset} rejected at {e.args[0]}: {e.args[1]}")
    sp = arm["split"]
    print(f"{arm['id']}: {arm['total_episodes']} episodes, units {arm['units']}, {arm['fps']} fps; by rule "
          f"{arm['episode_rules']}; held-out {len(sp['held_out'])}, fit split {sp['fit_moving_s']:.0f} s moving",
          flush=True)
    for amount in a.amount.split(","):
        if amount not in rules.AMOUNTS:
            sys.exit(f"unknown amount {amount}; choose from {', '.join(rules.AMOUNTS)}")
        if amount not in sp["amounts"]:
            print(f"amount {amount}: not enough fit data, skipped")
            continue
        res = pipeline.fit(arm, amount, out)
        print(f"fit {amount}: {len(res['episodes'])} episodes, {res['moving_s']:.0f} s moving, cost "
              f"{res['cost_start']:.3e} -> {res['cost_end']:.3e}, {res['wall_s']:.0f} s, at bound: "
              f"{res['at_bound'] or 'none'}", flush=True)
        print(f"  parameters {out / f'fit_{amount}.json'}\n  model      {out / f'model_{amount}' / 'scene.xml'}")
    _report(arm, pipeline.score(arm, out))


def cmd_score(a):
    from . import pipeline
    _setup(a)
    arm = pipeline.load_selection(a.out)
    extra = {}
    if a.params:
        P = json.loads(Path(a.params).read_text())
        P = P.get("arms", P)  # a file keyed by arm id (the leave-one-arm-out sets) or one parameter set
        P = P.get(arm["id"], P)
        if "per_joint" not in P:
            sys.exit(f"{a.params}: no per_joint entry (for {arm['id']})")
        extra[a.name] = P["per_joint"]
    _report(arm, pipeline.score(arm, a.out, extra))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="so101-arm-twin", description="Fit a MuJoCo SO-101 model to one arm's public "
                                 "LeRobot dataset and score it on held-out episodes.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="select episodes, fit, write parameters and a MuJoCo model, score held-out episodes")
    f.add_argument("dataset", help="Hugging Face dataset id, e.g. namespace/name")
    f.add_argument("--out", required=True, help="output folder")
    f.add_argument("--amount", default="primary", help="fit data: 60, 180 (seconds of moving data) or primary "
                   "(600 s, or all if less); comma-separated for several (default primary)")
    _common(f)
    f.set_defaults(run=cmd_fit)
    s = sub.add_parser("score", help="score the held-out episodes again from an output folder of `fit`")
    s.add_argument("out", help="output folder of a previous `fit`")
    s.add_argument("--params", help="also score this parameter file (JSON with per_joint, or keyed by arm id); "
                   "'loao' = the packaged leave-one-arm-out generic sets")
    s.add_argument("--name", default="custom", help="label for --params (default custom)")
    _common(s)
    s.set_defaults(run=cmd_score)
    a = ap.parse_args(argv)
    if getattr(a, "params", None) == "loao":
        from importlib import resources
        a.params = str(resources.files("so101_arm_twin").joinpath("data/generic_loao.json"))
    a.run(a)


if __name__ == "__main__":
    main()
