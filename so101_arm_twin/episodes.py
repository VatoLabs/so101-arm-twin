"""One logged episode as replay input: angles in radians, goal rows, payload, moving / still rows."""
import numpy as np

from . import hub, model, scoring

CAMERA_MASS, CAMERA_COM = 0.020, [0.0, 0.06, -0.04]  # wrist camera: 20 g point mass in the gripper body frame
BARE = {"mass": 0.0, "com": [0.0, 0.0, 0.0]}


def trimmed(frames, k):
    """Frames without the first k rows."""
    return tuple(x[k:] for x in frames)


def payload(arm):
    """20 g at the camera position when the dataset has a wrist camera, else nothing."""
    return {"mass": CAMERA_MASS, "com": list(CAMERA_COM)} if arm["wrist_camera"] else dict(BARE)


def build(arm, frames):
    """Frames (t, state, action, frame_index) -> episode dict. Angles are LeRobot angles read as Menagerie angles
    (no per-arm zero offset). Goals are zero-order hold at the dataset rate: goal[k] is sent right after q[k] is
    read, so it drives (t_k, t_{k+1}]; row k of rows_goal therefore holds goal[k - 1]."""
    t, s, a, _ = frames
    q = np.radians(hub.to_lerobot_deg(s, arm["units"], arm["unit_info"], False))
    g = np.radians(hub.to_lerobot_deg(a, arm["units"], arm["unit_info"], True))
    t = t - t[0]
    return {"t": t, "q": q, "goal": g, "rows_t": t.copy(), "rows_goal": np.vstack([g[:1], g[:-1]]),
            "rows_q": q.copy(), "plan": payload(arm)}


def moving_info(E):
    rows, ok = scoring.masks(E, model.tip(E["q"]))
    dt = np.r_[np.diff(E["t"]), np.median(np.diff(E["t"]))]
    return {"moving_rows": int(rows["moving"].sum()), "moving_s": float(dt[rows["moving"]].sum()),
            "post_warmup": int(np.sum(E["t"] >= scoring.WARMUP_S - 1e-9)), "in_range": int(ok.sum()),
            "duration_s": float(E["t"][-1])}


def segment(key, E):
    """Engine input for an episode: replay from rest at the logged start pose, target = logged angles."""
    rows, _ = scoring.masks(E, model.tip(E["q"]))
    return {"key": key, "t": E["rows_t"], "goal": E["rows_goal"], "q0": E["rows_q"][0],
            "mass": float(E["plan"]["mass"]), "com": list(E["plan"]["com"]), "target": E["rows_q"],
            "moving": rows["moving"], "still": rows["still"]}


def load(arm, eps):
    """{episode: episode dict} for episodes of a selected arm, from the cache, leading frames trimmed."""
    fr = hub.load_frames(arm["id"], hub.episode_files(arm), eps, local=True)
    return {e: build(arm, trimmed(fr[e], arm["episodes"][str(e)]["trim"])) for e in eps}
