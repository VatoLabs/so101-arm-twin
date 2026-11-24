"""The three steps: select (gates, episode rules, split), fit, score. Each writes JSON into the output folder."""
import collections
import json
import time
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np
from mujoco import minimize

from . import __version__, config, engine, episodes, hub, model, rules, scoring

DL_CAP_BYTES = 3e9
RIDGE = 1e-3  # residual entries RIDGE * x (x = log factor on generic): ties directions the data cannot identify
MAX_ITER = 30
FD_LOG = 0.01  # forward-difference step in log factor
MIN_COMPARE_MOVING = 30  # moving rows an episode needs to count in the per-episode comparison
MIN_HELD_MOVING_ROWS = 300


class Rejected(Exception):
    """The dataset failed a gate. args: (stage, reason)."""


# ------------------------------------------------------------------------------------------------- select
def select(did, out, own=False, min_fit_s=None, split_seed=None):
    """Download the dataset's metadata and joint data, apply every gate and episode rule, split fit / held-out.
    Writes <out>/selection.json and returns the arm record.
    own: the user's own recording (hub.own_gate instead of the public-data name and size gates).
    min_fit_s: moving seconds the fit split needs (default rules.FIT_MIN_MOVING_S).
    split_seed: function arm record -> split seed (rules.split_entropy); default the seed from the dataset id."""
    min_fit_s = rules.FIT_MIN_MOVING_S if min_fit_s is None else min_fit_s
    try:
        info = json.loads(hub.fetch(did, "meta/info.json").read_text())
    except (OSError, ValueError) as e:  # gated, missing, not a LeRobot dataset (Hub errors subclass OSError)
        raise Rejected("meta", f"meta/info.json: {type(e).__name__}: {str(e)[:120]}") from e
    why = hub.own_gate(info) if own else hub.meta_gate(did, info)
    if why:
        raise Rejected("meta", why)
    why = None if own else hub.so101_gate(did, info)
    if why:
        raise Rejected("so101_only", why)
    try:
        paths, has_settings = hub.episode_index(did, info)
        files, new = hub.data_files_and_sizes(did, paths)
        if new > DL_CAP_BYTES:
            raise Rejected("download_cap", f"{new / 1e6:.0f} MB would pass the {DL_CAP_BYTES / 1e9:.0f} GB cap")
        sample = hub.sample_episodes(list(paths))
        frames = hub.load_frames(did, paths, sorted(paths))
    except (OSError, ValueError, KeyError) as e:
        raise Rejected("download", f"{type(e).__name__}: {str(e)[:120]}") from e
    # gates on a seeded 10-episode sample: present, contiguous, on one encoder tick grid
    fs = {e: frames[e] for e in sample if e in frames}
    if len(fs) < len(sample):
        raise Rejected("sample_gate", f"sampled episodes missing ({len(fs)}/{len(sample)})")
    if [e for e, (t, _, _, fi) in fs.items() if not rules.contiguous(t, fi)]:
        raise Rejected("sample_gate", "non-contiguous frames in sample")
    units, unit_info = hub.grid_units(np.vstack([s for _, s, _, _ in fs.values()]))
    if units not in ("degrees", "range_m100_100"):
        raise Rejected("sample_gate", f"units: {units or unit_info}")
    cams = [k for k, x in info["features"].items() if x.get("dtype") == "video"]
    arm = {"id": did, "namespace": did.split("/")[0], "model": "SO-101", "fps": info["fps"],
           "codebase_version": info["codebase_version"], "robot_type": info["robot_type"],
           "total_episodes": info["total_episodes"], "units": units, "unit_info": unit_info, "cameras": cams,
           "wrist_camera": [k for k in cams if any(w in k.lower() for w in hub.WRIST_WORDS)],
           "data_files": files, "new_download_bytes": new, "robot_settings_column": has_settings}
    rec, env = rules.classify(arm, frames, sorted(paths))
    arm["episodes"] = {str(e): v for e, v in rec.items()}
    arm["envelope_deg"] = env
    arm["content_key"] = rules.content_key(frames, sorted(paths))
    arm["split"] = sp = rules.split(did, rec, split_seed(arm) if split_seed else None)
    kept = [v for v in rec.values() if v["rule"] is None]
    post = sum(v["post_warmup"] for v in kept)
    arm["in_range_frac"] = sum(v["in_range"] for v in kept) / post if post else 0.0
    arm["episode_rules"] = dict(collections.Counter(v["rule"] or ("stall" if v.get("stall_joints") else "clean")
                                                    for v in rec.values()))
    if own:
        arm["robot_settings"] = hub.robot_settings(did, info) if has_settings else []
    if sp["fit_moving_s"] < min_fit_s:
        raise Rejected("arm_level", f"fit split has {sp['fit_moving_s']:.0f} s of moving data, needs "
                                    f"{min_fit_s:.0f} s; episodes by rule: {arm['episode_rules']}")
    if arm["in_range_frac"] < rules.MIN_IN_RANGE:
        raise Rejected("arm_level", f"only {arm['in_range_frac']:.2f} of rows inside Menagerie's joint ranges, "
                                    f"needs {rules.MIN_IN_RANGE}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps({"version": __version__, "arm": arm,
                                                    "date": time.strftime("%Y-%m-%d %H:%M:%S %z")}, indent=1))
    return load_selection(out)


def load_selection(out):
    return json.loads((Path(out) / "selection.json").read_text())["arm"]


def generic_folder(out):
    """The generic set written as a model folder (the Engine's base model)."""
    folder = Path(out) / "model_generic"
    if not (folder / "scene.xml").exists():
        model.build(model.per_joint(np.zeros(30)), folder, source="generic (pid5)")
    return folder


# ------------------------------------------------------------------------------------------------- fit
def lm_fit(segs, base, label, max_iter=MAX_ITER):
    """30 log factors on the generic values, ridge, forward-difference Jacobian, Levenberg-Marquardt
    (mujoco.minimize.least_squares); the best evaluated point is kept."""
    eng = engine.Engine(segs, base)
    lo, hi = model.bounds()
    nx = len(lo)
    log = {"evals": 0, "history": []}
    t0 = time.time()

    def res_many(X):
        sims = eng.run([model.per_joint(x) for x in X])
        log["evals"] += len(X)
        return np.stack([np.r_[engine.residual(segs, s), RIDGE * np.asarray(x).ravel()] for s, x in zip(sims, X)], 1)

    def residual(x):
        X = x.T if x.ndim == 2 else x[None]
        r = res_many(X)
        cost = 0.5 * float(r[:, 0] @ r[:, 0])
        log["history"].append({"x": X[0].tolist(), "cost": cost, "t": time.time() - t0})
        print(f"{label} eval {log['evals']} cost {cost:.6e} t {time.time() - t0:.0f} s", flush=True)
        return r

    def jacobian(x, r):
        x = x.ravel()
        X, hs = [], []
        for i in range(nx):
            h = FD_LOG if x[i] + FD_LOG <= hi[i] else -FD_LOG
            xi = x.copy()
            xi[i] += h
            X.append(xi)
            hs.append(h)
        return (res_many(np.array(X)) - r.reshape(-1, 1)) / np.array(hs)[None]

    _, trace = minimize.least_squares(np.zeros(nx), residual, bounds=(lo, hi), jacobian=jacobian, max_iter=max_iter,
                                      xtol=1e-4, verbose=0)
    best = min(log["history"], key=lambda h: h["cost"])
    return np.array(best["x"]), best, log, trace, lo, hi, time.time() - t0


def fit(arm, amount, out, max_iter=MAX_ITER):
    """Fit on the first `amount` of the fit split. Writes <out>/fit_<amount>.json and <out>/model_<amount>/."""
    out = Path(out)
    eps = arm["split"]["amounts"][amount]["episodes"]
    assert not set(eps) & set(arm["split"]["held_out"]), "fit refused a held-out episode"
    assert not set(eps) & set(arm["split"]["stall_scored"]), "fit refused a stall episode"
    Es = episodes.load(arm, eps)
    segs = [episodes.segment(f"{arm['id']}/{e}", Es[e]) for e in eps]
    x, best, log, trace, lo, hi, wall = lm_fit(segs, generic_folder(out), f"fit {amount}", max_iter)
    res = {"arm": arm["id"], "amount": amount, "episodes": eps, "moving_s": arm["split"]["amounts"][amount]["moving_s"],
           "x": x.tolist(), "names": model.names(), "per_joint": model.per_joint(x), "generic": model.generic()["values"],
           "cost_start": log["history"][0]["cost"], "cost_end": best["cost"], "iterations": len(trace),
           "residual_evaluations": log["evals"], "wall_s": wall, "segments": len(segs),
           "rows": {"moving": int(sum(s["moving"].sum() for s in segs)), "still": int(sum(s["still"].sum() for s in segs))},
           "at_bound": [n for n, v, a, b in zip(model.names(), x, lo, hi) if np.isclose(v, a) or np.isclose(v, b)],
           "ridge": RIDGE, "max_iter": max_iter, "version": __version__, "mujoco": mujoco.__version__}
    (out / f"fit_{amount}.json").write_text(json.dumps(res, indent=1))
    model.build(res["per_joint"], out / f"model_{amount}", source=f"fit_{amount}.json ({arm['id']})")
    return res


# ------------------------------------------------------------------------------------------------- score
def _stock_task(a):
    i, mass, com, t, goal, q0 = a
    return i, engine.replay_rows(model.stock_model(mass, com), t, goal, q0)


def stock_replays(Es):
    tasks = sorted([(i, E["plan"]["mass"], E["plan"]["com"], E["rows_t"], E["rows_goal"], E["rows_q"][0])
                    for i, E in enumerate(Es)], key=lambda x: -len(x[3]))
    with get_context("fork").Pool(config.threads) as pool:
        got = dict(pool.imap_unordered(_stock_task, tasks))
    return [got[i] for i in range(len(Es))]


def score(arm, out, extra=None):
    """Replay the held-out episodes (and the stall group) with stock Menagerie, the generic set, every fit in
    `out`, and optionally `extra` = {name: per-joint parameters}. Writes <out>/score.json and returns it."""
    out = Path(out)
    params = {"generic": model.per_joint(np.zeros(30))}
    fits = {}
    for amount in arm["split"]["amounts"]:
        f = out / f"fit_{amount}.json"
        if f.exists():
            fits[amount] = json.loads(f.read_text())
            params[f"fit_{amount}"] = fits[amount]["per_joint"]
    params.update(extra or {})
    models = ["stock", *params]
    A = {"arm": arm["id"], "n_fit_episodes": {k: len(v["episodes"]) for k, v in fits.items()},
         "fit_moving_s": {k: v["moving_s"] for k, v in fits.items()}}
    for group in ("held_out", "stall_scored"):
        eps = arm["split"][group]
        if not eps:
            A[group] = None
            continue
        Es = episodes.load(arm, eps)
        EL = [Es[e] for e in eps]
        segs = [episodes.segment(f"{arm['id']}/{e}", Es[e]) for e in eps]
        sims = engine.Engine(segs, generic_folder(out)).run(list(params.values()))
        replay = {"stock": stock_replays(EL), **dict(zip(params, sims))}
        rows = [{"episode": e, **{m: scoring.score_episode(EL[j], replay[m][j]) for m in models}}
                for j, e in enumerate(eps)]
        pooled = {m: scoring.pool_scores([r[m] for r in rows]) for m in models}
        compared = [r for r in rows if r["stock"]["moving"]["n"] >= MIN_COMPARE_MOVING]
        A[group] = {"episodes": eps, "per_episode": rows, "pooled": pooled,
                    "moving_rows": pooled["stock"]["moving"]["n"] if pooled["stock"]["moving"] else 0,
                    "n_compared": len(compared),
                    "beats_generic_episodes": {m: int(sum(r[m]["moving"]["tip_mm"] < r["generic"]["moving"]["tip_mm"]
                                                          for r in compared)) for m in models[2:]},
                    "all_finite": all(r[m]["finite"] for r in rows for m in models)}
    h = A["held_out"]
    mt = {m: h["pooled"][m]["moving"]["tip_mm"] for m in models}
    sq = {m: [r[m]["moving"]["sum_tip2"] for r in h["per_episode"]] for m in models}
    A["moving_tip_mm"] = mt
    A["over_generic"] = {m: dict(zip(("point", "lo", "hi"), scoring.boot_ratio([sq], m, "generic"))) for m in models[2:]}
    A["generic_over_stock"] = mt["generic"] / mt["stock"]
    lag = {m: h["pooled"][m]["time_lag_ms_median"] or {"real": None, "model": None} for m in models}
    A["time_lag_ms_median"] = {"real": lag["stock"]["real"], **{m: lag[m]["model"] for m in models}}
    A["valid"] = bool(h["n_compared"] >= rules.HELD_MIN and h["moving_rows"] >= MIN_HELD_MOVING_ROWS and h["all_finite"])
    A["version"], A["mujoco"] = __version__, mujoco.__version__
    (out / "score.json").write_text(json.dumps(A, indent=1))
    return A
