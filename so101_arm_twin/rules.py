"""The pre-registered episode rules and the fit / held-out split. All thresholds were fixed before any score.
Angles here are LeRobot degrees, arm joints pan..wrist_roll; the gripper is never used."""
import hashlib
import zlib

import numpy as np

from . import episodes, hub, scoring

SPLIT_SEED = 20261122
HELD_FRAC, HELD_MIN, HELD_MAX = 0.30, 3, 20
STALL_SCORE_MAX = 10
FIT_MIN_MOVING_S = 300.0
MIN_IN_RANGE = 0.60
AMOUNTS = {"60": 60.0, "180": 180.0, "primary": 600.0}  # moving seconds of fit data (primary: 600 s, or all if less)
MIN_EP_MOVING_ROWS = 30
LEAD_WINDOW_S = 0.5  # leading-jump trim window (= scorer warm-up)
JUMP_DEG_S = 450.0  # dropped-frame jump: 1.5 x 5.22 rad/s, the top joint speed of our servo model; not a servo spec
TOFF_GOAL_STILL_DEG, TOFF_RUN_S, TOFF_SETTLE_S, TOFF_MOVE_DEG = 0.1, 1.0, 0.5, 5.0
FROZEN_DEG, FROZEN_GOAL_DEG = 0.05, 5.0
LIM_MARGIN_DEG, LIM_FRAC, ENV_MARGIN_DEG = 1.0, 0.01, 2.0
STALL_ERR_DEG, STALL_VEL_DEG_S, STALL_RUN_S = 8.0, 5.0, 0.5
MJ_RANGE5 = np.degrees(np.r_[scoring.MJ_RANGE, [[-2.7438473, 2.8412063]]])  # Menagerie ranges pan..roll [deg]
RULES = ("missing_in_data", "non_contiguous", "off_grid_or_recalibrated", "frame_jump", "torque_off",
         "goal_past_follower_envelope", "no_motion")  # goals past Menagerie's range: flag only


def runs(mask, min_len):
    """[(start, stop)] of True runs of at least min_len samples."""
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.flatnonzero(np.diff(m.astype(int)))
    return [(a, b) for a, b in zip(d[0::2], d[1::2]) if b - a >= min_len]


def contiguous(t, frame_index):
    return bool(np.array_equal(frame_index, np.arange(len(frame_index))) and np.all(np.diff(t) > 0))


def on_grid(state, units, unit_info):
    """Every row of this episode on the dataset's tick grid (same calibration as the dataset's sample)."""
    v = np.asarray(state, float)[:, :5]
    if units == "degrees":
        return all(hub.near_grid(v[:, j] * 4095 / 360, unit_info[j] == "half") for j in range(5))
    x = (v + 100) * np.asarray(unit_info, float)[None] / 200
    return bool(np.all(np.abs(x - np.round(x)) < hub.GRID_TOL))


def frame_jump(s_deg, fps):
    return bool(np.any(np.abs(np.diff(s_deg, axis=0)) > JUMP_DEG_S / fps))


def lead_trim(s_deg, fps):
    """First frame index after the last jump that ends inside the first 0.5 s (stale first readings at episode
    start); 0 if none. Jumps after that window still fail the frame-jump rule."""
    k = np.flatnonzero(np.any(np.abs(np.diff(s_deg, axis=0)) > JUMP_DEG_S / fps, axis=1)) + 1
    k = k[k <= round(LEAD_WINDOW_S * fps)]
    return int(k.max()) if len(k) else 0


def torque_off(s_deg, g_deg, fps):
    """T1: goal constant >= 1 s while the follower moves > 5 deg after a 0.5 s settle. T2: all 5 joints frozen
    >= 1 s while the goal moves > 5 deg and is > 5 deg away."""
    gs = np.r_[False, np.all(np.abs(np.diff(g_deg, axis=0)) < TOFF_GOAL_STILL_DEG, axis=1)]
    for a, b in runs(gs, round(TOFF_RUN_S * fps)):
        k = a + round(TOFF_SETTLE_S * fps)
        if b - k >= 2 and np.any(np.ptp(s_deg[k:b], axis=0) > TOFF_MOVE_DEG):
            return "T1"
    fr = np.r_[False, np.all(np.abs(np.diff(s_deg, axis=0)) < FROZEN_DEG, axis=1)]
    for a, b in runs(fr, round(TOFF_RUN_S * fps)):
        gm = np.ptp(g_deg[a:b], axis=0) > FROZEN_GOAL_DEG
        far = np.max(np.abs(g_deg[a:b] - s_deg[a:b]), axis=0) > FROZEN_GOAL_DEG
        if np.any(gm & far):
            return "T2"
    return None


def past_menagerie(g_deg):
    lo, hi = MJ_RANGE5[:4, 0] - LIM_MARGIN_DEG, MJ_RANGE5[:4, 1] + LIM_MARGIN_DEG
    out = np.any((g_deg[:, :4] < lo) | (g_deg[:, :4] > hi), axis=1)
    return bool(out.mean() > LIM_FRAC)


def past_envelope(g_deg, env):
    lo, hi = env[0] - ENV_MARGIN_DEG, env[1] + ENV_MARGIN_DEG
    out = np.any((g_deg < lo) | (g_deg > hi), axis=1)
    return bool(out.mean() > LIM_FRAC)


def stall(s_deg, g_deg, t):
    """Joints that spend >= 0.5 s with |goal - state| > 8 deg and |velocity| < 5 deg/s: the follower stopped
    following (contact, stall or heavy grasp)."""
    fps = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else 30.0
    v = np.gradient(s_deg, t, axis=0)
    m = (np.abs(g_deg - s_deg) > STALL_ERR_DEG) & (np.abs(v) < STALL_VEL_DEG_S)
    return [j for j in range(5) if runs(m[:, j], round(STALL_RUN_S * fps))]


def classify(arm, frames, all_eps):
    """Per episode: first failing rule (or None), stall joints, moving info. The follower envelope comes from the
    episodes passing the data-integrity rules (contiguity, grid, jump, torque-off)."""
    fps = arm["fps"]
    rec, Es = {}, {}
    for e in all_eps:
        if e not in frames:
            rec[e] = {"rule": "missing_in_data"}
            continue
        t, s, _a, fi = frames[e]
        if not contiguous(t, fi) or len(t) < 2:
            rec[e] = {"rule": "non_contiguous"}
            continue
        if not on_grid(s, arm["units"], arm["unit_info"]):
            rec[e] = {"rule": "off_grid_or_recalibrated"}
            continue
        k = lead_trim(hub.to_lerobot_deg(s, arm["units"], arm["unit_info"], False), fps)
        if len(t) - k < 2:
            rec[e] = {"rule": "frame_jump", "trim": k}
            continue
        E = episodes.build(arm, episodes.trimmed(frames[e], k))
        sd, gd = np.degrees(E["q"]), np.degrees(E["goal"])
        if frame_jump(sd, fps):
            rec[e] = {"rule": "frame_jump", "trim": k}
            continue
        to = torque_off(sd, gd, fps)
        if to:
            rec[e] = {"rule": "torque_off", "torque_off_kind": to, "trim": k}
            continue
        rec[e] = {"rule": None, "trim": k}
        Es[e] = E
    if Es:
        st = np.vstack([np.degrees(E["q"]) for E in Es.values()])
        env = (st.min(0), st.max(0))
    else:
        env = None
    for e, E in Es.items():
        gd, sd = np.degrees(E["goal"]), np.degrees(E["q"])
        mi = episodes.moving_info(E)
        rec[e].update(mi)
        rec[e]["goal_past_menagerie_range_flag"] = past_menagerie(gd)  # a flag, not a drop rule
        if past_envelope(gd, env):
            rec[e]["rule"] = "goal_past_follower_envelope"
        elif mi["moving_rows"] < MIN_EP_MOVING_ROWS:
            rec[e]["rule"] = "no_motion"
        else:
            rec[e]["stall_joints"] = stall(sd, gd, E["t"])
    return rec, (env[0].tolist(), env[1].tolist()) if env else None


def content_key(frames, all_eps):
    """The dataset's identity from its content, not its name or folder: episode count and SHA-256 (first 16 hex
    digits) of every episode's index, timestamps, state and action, in episode order. A Hub id and a folder holding
    the same files get the same key."""
    h = hashlib.sha256()
    for e in sorted(all_eps):
        h.update(f"{int(e)}:".encode())
        if e in frames:
            for x in frames[e][:3]:
                h.update(np.ascontiguousarray(x, dtype=np.float64).tobytes())
    return f"{len(all_eps)}:{h.hexdigest()[:16]}"


def split_entropy(arm_id, content=None, index=0, base_seed=0):
    """Seed of split number `index`. With `content` (a content_key): from SPLIT_SEED, the base seed, the index and the
    content, so the name or folder of the dataset plays no part. Without: from the dataset id, as `fit` and the
    report do; split 0 is then that original single split."""
    if content is None:
        h = zlib.crc32(arm_id.encode())
        return [SPLIT_SEED, h] if index == 0 else [SPLIT_SEED, h, index]
    n, digest = content.split(":")
    return [SPLIT_SEED, base_seed, index, int(n), int(digest, 16)]


def split(arm_id, rec, entropy=None):
    """Clean (kept, no stall) episodes shuffled by a seed (default: from the arm id): held-out first, fit order
    after. `entropy`: a seed from split_entropy."""
    clean = sorted(e for e, r in rec.items() if r["rule"] is None and not r["stall_joints"])
    stalled = sorted(e for e, r in rec.items() if r["rule"] is None and r["stall_joints"])
    rng = np.random.default_rng(split_entropy(arm_id) if entropy is None else entropy)
    perm = [int(e) for e in rng.permutation(clean)]
    n_held = min(HELD_MAX, max(HELD_MIN, round(HELD_FRAC * len(clean))))
    held, fit = sorted(perm[:n_held]), perm[n_held:]
    st = [int(e) for e in rng.permutation(stalled)][:STALL_SCORE_MAX] if stalled else []
    amounts = {}
    total = float(sum(rec[e]["moving_s"] for e in fit))
    for name, target in AMOUNTS.items():
        if name != "primary" and total < target:
            continue
        acc, eps = 0.0, []
        for e in fit:
            if acc >= target:
                break
            eps.append(e)
            acc += rec[e]["moving_s"]
        amounts[name] = {"episodes": eps, "moving_s": acc}
    return {"held_out": held, "fit_order": fit, "fit_moving_s": total, "stall_scored": sorted(st),
            "n_clean": len(clean), "n_stall": len(stalled), "amounts": amounts}
