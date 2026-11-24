"""The score: tip error between a replay and the logged arm on moving rows, pooled over episodes."""
import numpy as np

from . import model

# Menagerie so101.xml joint ranges [rad], pan..wrist_flex
MJ_RANGE = np.array([[-1.91986, 1.91986], [-1.7453293, 1.7453293], [-1.69, 1.69], [-1.658063, 1.658063]])
RANGE_MARGIN = np.radians(1.0)
WARMUP_S = 0.5
MOVING_MM_S = 20.0
LAG_GRID_MS = np.arange(0, 301, 1)
BOOT_SEED, BOOT_N = 0, 5000


def in_range(q):
    """Rows whose pan..wrist_flex are at least 1 deg inside Menagerie's joint ranges."""
    q = np.asarray(q)[:, :4]
    return np.all((q >= MJ_RANGE[:, 0] + RANGE_MARGIN) & (q <= MJ_RANGE[:, 1] - RANGE_MARGIN), axis=1)


def speed_mm_s(tip, t):
    """Tip speed per row [mm/s], 0 at the first row."""
    return np.r_[0.0, np.linalg.norm(np.diff(tip, axis=0), axis=1) / np.diff(t)] * 1000


def masks(E, tip_real):
    """Scored rows: after the warm-up and in range. Moving = logged tip speed > 20 mm/s, still = the rest."""
    ok = (E["t"] >= WARMUP_S - 1e-9) & in_range(E["q"])
    speed = speed_mm_s(tip_real, E["t"])
    return {"moving": ok & (speed > MOVING_MM_S), "still": ok & (speed <= MOVING_MM_S)}, ok


def rms_mm(x):
    return float(np.sqrt(np.mean(np.sum(x ** 2, axis=1))) * 1000) if len(x) else None


def time_lag_ms(t, tip_x, tip_goal, m):
    """Shift tau minimising RMS |tip_x(t) - tip_goal(t - tau)| over rows m (goal path linear in time)."""
    if m.sum() < 5:
        return None
    best, arg = np.inf, None
    for tau in LAG_GRID_MS:
        ts = t[m] - tau / 1000
        g = np.stack([np.interp(ts, t, tip_goal[:, c]) for c in range(3)], 1)
        r = np.mean(np.sum((tip_x[m] - g) ** 2, 1))
        if r < best:
            best, arg = r, int(tau)
    return arg


def score_episode(E, q_model):
    """Per row class: squared-error sums (for pooling) and RMS. Joint errors in radians, tip by Menagerie FK."""
    tr, tm, tg = model.tip(E["q"]), model.tip(q_model), model.tip(E["goal"])
    rows, ok = masks(E, tr)
    out = {"n_frames": len(E["t"]), "n_scored": int(ok.sum()), "finite": bool(np.all(np.isfinite(q_model)))}
    for name, m in rows.items():
        e_tip = np.sum((tm[m] - tr[m]) ** 2, 1)
        e_j = (q_model[m] - E["q"][m]) ** 2
        out[name] = {"n": int(m.sum()), "sum_tip2": float(e_tip.sum()), "sum_j2": e_j.sum(0).tolist(),
                     "sum_lag_real2": float(np.sum((tg[m] - tr[m]) ** 2)),
                     "sum_lag_model2": float(np.sum((tg[m] - tm[m]) ** 2)),
                     "tip_mm": rms_mm(tm[m] - tr[m]),
                     "joint_mrad": (np.sqrt(e_j.mean(0)) * 1000).tolist() if m.any() else None}
    mv = rows["moving"]
    out["time_lag_ms"] = {"real": time_lag_ms(E["t"], tr, tg, mv), "model": time_lag_ms(E["t"], tm, tg, mv)}
    return out


def pool_scores(eps):
    """Pooled RMS over all rows of a class across episodes."""
    out = {}
    for c in ("moving", "still"):
        n = sum(e[c]["n"] for e in eps)
        if n == 0:
            out[c] = None
            continue
        out[c] = {"n": n, "tip_mm": float(np.sqrt(sum(e[c]["sum_tip2"] for e in eps) / n) * 1000),
                  "joint_mrad": (np.sqrt(np.sum([e[c]["sum_j2"] for e in eps], 0) / n) * 1000).tolist(),
                  "real_lag_mm": float(np.sqrt(sum(e[c]["sum_lag_real2"] for e in eps) / n) * 1000),
                  "model_lag_mm": float(np.sqrt(sum(e[c]["sum_lag_model2"] for e in eps) / n) * 1000)}
    lags = [e["time_lag_ms"] for e in eps if e["time_lag_ms"]["model"] is not None]
    out["time_lag_ms_median"] = {"real": float(np.median([x["real"] for x in lags])),
                                 "model": float(np.median([x["model"] for x in lags]))} if lags else None
    return out


def boot_ratio(groups, num, den, seed=BOOT_SEED, n=BOOT_N):
    """Paired bootstrap, stratified by arm: resample each arm's held-out episodes with replacement. Statistic:
    sqrt(sum num / sum den) over all resampled moving rows (pooled RMS ratio). Returns (point, lo, hi) at 95 %.
    `groups`: one dict per arm, each holding per-episode squared-error sums under the keys `num` and `den`."""
    point, r = boot_draws(groups, num, den, seed, n)
    return point, float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def boot_draws(groups, num, den, seed=BOOT_SEED, n=BOOT_N):
    """(point, the n bootstrap ratios) of boot_ratio."""
    rng = np.random.default_rng(seed)
    point = float(np.sqrt(sum(np.sum(g[num]) for g in groups) / sum(np.sum(g[den]) for g in groups)))
    sn, sd = np.zeros(n), np.zeros(n)
    for g in groups:
        k = len(g[num])
        idx = rng.integers(0, k, (n, k))
        sn += np.asarray(g[num])[idx].sum(1)
        sd += np.asarray(g[den])[idx].sum(1)
    return point, np.sqrt(sn / sd)
