"""Small synthetic LeRobot datasets (v3.0 layout) recorded on a simulated "real" arm, for the replication tests.
The arm is the generic model with some values scaled; its angles are put on the encoder tick grid."""
import json
from pathlib import Path

import numpy as np

from so101_arm_twin import engine, hub, model

FPS = 30


def goals(rng, n):
    """Smooth goal path in LeRobot degrees (n, 6): two slow sines per joint around a mid pose, clipped."""
    t = np.arange(n) / FPS
    mid = np.array([0.0, -20.0, 20.0, 30.0, 0.0])
    amp = np.array([30.0, 20.0, 20.0, 25.0, 30.0])
    g = np.zeros((n, 6))
    for j in range(5):
        f = rng.uniform(0.15, 0.4, 2)
        ph = rng.uniform(0, 2 * np.pi, 2)
        w = 0.5 * (np.sin(2 * np.pi * f[0] * t + ph[0]) + np.sin(2 * np.pi * f[1] * t + ph[1]))
        g[:, j] = mid[j] + amp[j] * np.clip(w, -0.4, 0.4)  # flat tops the follower reaches: one shared envelope
    g[:, 5] = 10.0
    return g


def record(m, g):
    """Replay goals on model m from rest at the first goal; state on the tick grid (LeRobot degrees, n x 6)."""
    t = np.arange(len(g)) / FPS
    gr = np.radians(g[:, :5])
    q = engine.replay_rows(m, t, np.vstack([gr[:1], gr[:-1]]), gr[0])
    s = np.zeros_like(g)
    s[:, :5] = np.round(np.degrees(q) / hub.TICK_DEG) * hub.TICK_DEG
    s[:, 5] = g[:, 5]
    return s


def write_dataset(folder, m, seed, n_episodes=8, seconds=20.0, robot_type="so101_follower"):
    import pandas as pd
    folder = Path(folder)
    rng = np.random.default_rng(seed)
    n = int(seconds * FPS)
    rows, eps = [], []
    for e in range(n_episodes):
        g = goals(rng, n)
        s = record(m, g)
        for k in range(n):
            rows.append({"episode_index": e, "frame_index": k, "timestamp": np.float32(k / FPS),
                         "observation.state": s[k].astype(np.float32), "action": g[k].astype(np.float32),
                         "index": e * n + k, "task_index": 0})
        eps.append({"episode_index": e, "data/chunk_index": 0, "data/file_index": 0, "length": n})
    (folder / "data" / "chunk-000").mkdir(parents=True)
    (folder / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(folder / "data" / "chunk-000" / "file-000.parquet")
    pd.DataFrame(eps).to_parquet(folder / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    feat = {"dtype": "float32", "shape": [6], "names": hub.NAMES}
    info = {"codebase_version": "v3.0", "robot_type": robot_type, "fps": FPS, "total_episodes": n_episodes,
            "total_frames": n_episodes * n, "chunks_size": 1000,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "features": {"observation.state": feat, "action": feat,
                         "timestamp": {"dtype": "float32", "shape": [1], "names": None}}}
    (folder / "meta" / "info.json").write_text(json.dumps(info))
    return folder


def real_arm(folder, factors):
    """The simulated 'real' arm: generic values times `factors` ({parameter: factor}) on every arm joint."""
    x = np.zeros(30)
    for k, v in factors.items():
        x[[i * len(model.FREE) + model.FREE.index(k) for i in range(5)]] = np.log(v)
    path = model.build(model.per_joint(x), folder, source="test arm")
    return model.native_model(path / "scene.xml", 0.0, [0.0, 0.0, 0.0])
