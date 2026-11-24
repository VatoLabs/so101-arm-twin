"""LeRobot datasets on the Hugging Face Hub: download (metadata and joint data only, never videos), metadata
gates, joint units from the encoder tick grid, and frame loading."""
import json
import re
from pathlib import Path

import numpy as np

from . import config

N_SAMPLE, SAMPLE_SEED = 10, 20261115  # episodes sampled for the unit and contiguity gates
NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
ROBOT_TYPES = {"so101_follower", "so100_follower", "so_follower"}
BAD_WORDS = ("sim", "mujoco", "isaac", "newton", "genesis", "synthetic", "procedural", "merged", "generalist",
             "pretrain")
WRIST_WORDS = ("wrist", "gripper", "hand", "eef")
TICK_DEG = 360 / 4095  # LeRobot degrees: (raw - mid) * 360 / 4095
GRID_TOL = 0.02
OWN_ROBOT_TYPES = {"so101_follower", "so_follower"}  # own data: LeRobot's SO follower names; so100_follower refused
LOCAL = {}  # dataset key -> folder of a LeRobot dataset on disk (own recordings); never downloaded or written to


# ------------------------------------------------------------------------------------------------- files
def register_local(did, folder):
    """Read dataset `did` from a LeRobot dataset folder on disk (meta/info.json, meta/episodes, data/)."""
    folder = Path(folder).expanduser()
    if not (folder / "meta" / "info.json").exists():
        raise FileNotFoundError(f"no meta/info.json in {folder}")
    LOCAL[did] = folder


def local_dir(did):
    return LOCAL[did] if did in LOCAL else config.cache / did.replace("/", "__")


def _no_hub(did):
    return config.offline or did in LOCAL


def fetch(did, filename):
    """Path of one dataset file in the cache, downloaded if needed (offline or local: must be there already)."""
    if _no_hub(did):
        p = local_dir(did) / filename
        if not p.exists():
            raise FileNotFoundError(f"offline and not in the cache: {p}")
        return p
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(did, filename, repo_type="dataset", local_dir=local_dir(did)))


def episode_index(did, info):
    """({episode: data file path}, whether the metadata has a robot_settings column)."""
    import pandas as pd
    if info["codebase_version"] == "v3.0":
        if _no_hub(did):
            files = [str(p.relative_to(local_dir(did))) for p in local_dir(did).glob("meta/episodes/**/*.parquet")]
        else:
            from huggingface_hub import HfApi
            files = [p for p in HfApi().list_repo_files(did, repo_type="dataset") if p.startswith("meta/episodes/")
                     and p.endswith(".parquet")]
        df = pd.concat([pd.read_parquet(fetch(did, p)) for p in sorted(files)])
        tpl = info["data_path"]
        paths = {int(r["episode_index"]): tpl.format(chunk_index=int(r["data/chunk_index"]),
                                                     file_index=int(r["data/file_index"]))
                 for _, r in df.iterrows()}
        return paths, "robot_settings" in df.columns
    rows = [json.loads(x) for x in fetch(did, "meta/episodes.jsonl").read_text().splitlines() if x.strip()]
    cs = info.get("chunks_size", 1000)
    paths = {int(r["episode_index"]): info["data_path"].format(episode_chunk=int(r["episode_index"]) // cs,
                                                               episode_index=int(r["episode_index"]))
             for r in rows}
    return paths, any("robot_settings" in r for r in rows)


def data_files_and_sizes(did, paths):
    """(sorted data files, bytes still to download). Sizes are read from the Hub before any download."""
    files = sorted(set(paths.values()))
    missing = [f for f in files if not (local_dir(did) / f).exists()]
    if _no_hub(did) or not missing:
        return files, 0
    from huggingface_hub import HfApi
    size = {}
    for i in range(0, len(files), 50):
        for p in HfApi().get_paths_info(did, files[i:i + 50], repo_type="dataset"):
            size[p.path] = int(getattr(p, "size", 0) or 0)
    return files, sum(size.get(f, 0) for f in missing)


def sample_episodes(eps):
    rng = np.random.default_rng(SAMPLE_SEED)
    eps = sorted(eps)
    return sorted(int(e) for e in rng.choice(eps, min(N_SAMPLE, len(eps)), replace=False))


def load_frames(did, paths, eps, local=False):
    """{episode: (t, state (n, 6), action (n, 6), frame_index)} (local: files in the cache only)."""
    import pandas as pd
    out = {}
    for p in sorted({paths[e] for e in eps}):
        df = pd.read_parquet(local_dir(did) / p if local else fetch(did, p),
                             columns=["episode_index", "frame_index", "timestamp", "observation.state", "action"])
        for e, g in df[df["episode_index"].isin(eps)].groupby("episode_index"):
            g = g.sort_values("frame_index")
            out[int(e)] = (g["timestamp"].to_numpy(float), np.stack(g["observation.state"].to_numpy()).astype(float),
                           np.stack(g["action"].to_numpy()).astype(float), g["frame_index"].to_numpy(int))
    return out


def episode_files(arm):
    """{episode: data file} from the files in the cache (no network)."""
    import pandas as pd
    out = {}
    for p in arm["data_files"]:
        df = pd.read_parquet(local_dir(arm["id"]) / p, columns=["episode_index"])
        out.update({int(e): p for e in df["episode_index"].unique()})
    return out


# ------------------------------------------------------------------------------------------------- gates
def model_of(did, robot_type):
    s = re.sub(r"[-_ ]", "", did.split("/")[1].lower())
    if "so101" in s or "soarm101" in s:
        return "SO-101"
    if "so100" in s:
        return "SO-100"
    return {"so101_follower": "SO-101", "so100_follower": "SO-100"}.get(robot_type)


def meta_gate(did, info):
    """None if meta/info.json passes the metadata gates, else the reason."""
    name = did.split("/")[1].lower()
    bad = [w for w in BAD_WORDS if w in name]
    if bad:
        return f"name contains {bad[0]}"
    if info.get("codebase_version") not in ("v2.1", "v3.0"):
        return f"codebase_version {info.get('codebase_version')}"
    if info.get("robot_type") not in ROBOT_TYPES:
        return f"robot_type {info.get('robot_type')}"
    feats = info.get("features", {})
    for k in ("observation.state", "action"):
        if feats.get(k, {}).get("names") != NAMES:
            return f"{k} names {str(feats.get(k, {}).get('names'))[:60]}"
    if (info.get("fps") or 0) < 20:
        return f"fps {info.get('fps')}"
    if (info.get("total_episodes") or 0) < N_SAMPLE:
        return f"{info.get('total_episodes')} episodes"
    if any(x.get("dtype") == "image" for x in feats.values()):
        return "images stored in parquet"
    if model_of(did, info["robot_type"]) is None:
        return "model unknown (so_follower, no so100/so101 in name)"
    return None


def own_gate(info):
    """None if meta/info.json of the user's own recording passes, else the reason. Like meta_gate without the
    name rules (own datasets can have any name; the user states it is an SO-101 follower) and without the
    10-episode minimum (the split rules decide whether there is enough data)."""
    if info.get("codebase_version") not in ("v2.1", "v3.0"):
        return f"codebase_version {info.get('codebase_version')}"
    if info.get("robot_type") not in OWN_ROBOT_TYPES:
        return f"robot_type {info.get('robot_type')} (needs one of {sorted(OWN_ROBOT_TYPES)})"
    feats = info.get("features", {})
    for k in ("observation.state", "action"):
        if feats.get(k, {}).get("names") != NAMES:
            return f"{k} names {str(feats.get(k, {}).get('names'))[:60]}"
    if (info.get("fps") or 0) < 20:
        return f"fps {info.get('fps')}"
    if any(x.get("dtype") == "image" for x in feats.values()):
        return "images stored in parquet"
    return None


def robot_settings(did, info):
    """Distinct values of a robot_settings column in the episode metadata (servo registers or firmware, when a
    recorder logs them), as JSON-safe values; [] when the column is absent."""
    import pandas as pd
    if info["codebase_version"] == "v3.0":
        files = sorted(str(p.relative_to(local_dir(did))) for p in local_dir(did).glob("meta/episodes/**/*.parquet"))
        df = pd.concat([pd.read_parquet(fetch(did, p)) for p in files]) if files else pd.DataFrame()
        vals = list(df["robot_settings"]) if "robot_settings" in df.columns else []
    else:
        rows = [json.loads(x) for x in fetch(did, "meta/episodes.jsonl").read_text().splitlines() if x.strip()]
        vals = [r["robot_settings"] for r in rows if "robot_settings" in r]
    out = []
    for v in vals:
        v = v.tolist() if hasattr(v, "tolist") else v
        try:
            v = json.loads(json.dumps(v))
        except (TypeError, ValueError):
            v = str(v)
        if v not in out:
            out.append(v)
    return out


def so101_gate(did, info):
    """SO-101 only: the name must say so101 / soarm101 and not so100; robot_type must not say so100_follower."""
    s = re.sub(r"[-_ ]", "", did.split("/")[1].lower())
    if "so100" in s:
        return "SO-100 in name"
    if "so101" not in s and "soarm101" not in s:
        return "SO-101 not in name (so_follower / model unknown or SO-100)"
    if info.get("robot_type") == "so100_follower":
        return "robot_type so100_follower contradicts SO-101 name"
    return None


# ------------------------------------------------------------------------------------------------- units
def near_grid(c, half):
    d = c - np.round(c)
    return bool(np.all(np.abs(np.abs(d) - 0.5) < GRID_TOL)) if half else bool(np.all(np.abs(d) < GRID_TOL))


def grid_units(state):
    """Units of the 5 arm joints from the encoder tick grid. Returns (units, per-joint info):
    ("degrees", [mid parity]), ("range_m100_100", [span]), ("old_4096", ...) or (None, reason)."""
    v = np.asarray(state, float)[:, :5]
    for name, k in (("degrees", 4095 / 360), ("old_4096", 4096 / 360)):
        par = []
        for j in range(5):
            c = v[:, j] * k
            par.append("int" if near_grid(c, False) else "half" if near_grid(c, True) else None)
        if all(p is not None for p in par):
            return name, par
    spans, s_grid = [], np.arange(256, 4096)
    for j in range(5):
        u = np.unique(v[:, j])
        if len(u) < 20:
            return None, f"joint {j}: {len(u)} distinct values"
        u = u[np.linspace(0, len(u) - 1, min(len(u), 400)).astype(int)]
        x = (u[:, None] + 100) * s_grid[None, :] / 200
        ok = np.all(np.abs(x - np.round(x)) < GRID_TOL, axis=0)
        if not ok.any():
            return None, f"joint {j}: no tick grid"
        spans.append(int(s_grid[np.argmax(ok)]))
    return "range_m100_100", spans


def to_lerobot_deg(x, units, info, is_action):
    """Arm joints (n, 5) in LeRobot degrees (0 at the calibration range midpoint)."""
    x = np.asarray(x, float)[:, :5]
    if units == "degrees":
        return x
    span = np.asarray(info, float)
    if is_action:
        x = np.clip(x, -100, 100)  # the follower bounds the goal to its range
    return x * TICK_DEG * span / 200
