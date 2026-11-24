"""Replication kit, passive mode: does a per-arm fit capture the arm, or only the dataset it was fitted on?

The user gives two or more LeRobot datasets recorded on their own SO-101 follower (different days and/or tasks).
Each dataset is selected with the same episode rules and split as `fit`, fitted on its first minute of moving data
(by default), and every fit is scored on every dataset's held-out episodes next to stock Menagerie and the generic
set (pid5). Same scorer as the report: moving-row tip RMS by encoder forward kinematics, ratios with an episode
bootstrap (seed 0). Nothing here talks to a servo or moves an arm: it reads logged joint data only.

Outputs: <out>/result.json and <out>/summary.md (labels A, B, ... instead of dataset names or paths unless the user
opts in), and <out>/work/<label>/ with the usual selection, fit, model and score files (these hold dataset ids and
stay on the user's machine)."""
import getpass
import json
import platform
import re
from pathlib import Path

import mujoco
import numpy as np

from . import __version__, hub, menagerie, pipeline, rules, scoring

SCHEMA = 1
KIND = "so101-arm-twin replication result"
GENERIC_WORDS = {"home", "cache", ".cache", "huggingface", "lerobot", "data", "datasets", "hub", "tmp", "users",
                 "user", "documents", "desktop", "downloads"}


class PrivateDataError(RuntimeError):
    """A string that could identify the user was about to be written to a shareable file."""


# ------------------------------------------------------------------------------------------------- sources
def labels(n):
    return [chr(ord("A") + i) for i in range(n)]


def resolve(source, label):
    """(dataset key, kind) for one command-line source: a LeRobot dataset folder on disk, or a Hub id."""
    folder = Path(source).expanduser()
    if (folder / "meta" / "info.json").exists():
        key = f"local/{label}"  # the key seeds the split; it carries no path or name
        hub.register_local(key, folder)
        return key, "local"
    if re.fullmatch(r"[\w.-]+/[\w.-]+", source):
        return source, "hub"
    raise ValueError(f"{source}: not a LeRobot dataset folder (no meta/info.json) and not a Hub id namespace/name")


def parse_tags(items, valid):
    """['A=1', 'B=2'] -> {'A': '1', 'B': '2'}; labels must be in `valid`."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"{it!r}: expected LABEL=VALUE, e.g. A=1")
        k, v = it.split("=", 1)
        k = k.strip().upper()
        if k not in valid:
            raise ValueError(f"{it!r}: label {k} is not one of {', '.join(valid)}")
        out[k] = v.strip()
    return out


# ------------------------------------------------------------------------------------------------- privacy
def private_strings(sources, share_names):
    """Strings that must not appear in the shareable files: the home folder, the user name, every local source path
    and its non-generic folder names, and (unless share_names) Hub namespaces and dataset names."""
    full, words, shared = {str(Path.home())}, set(), set()
    try:
        words.add(getpass.getuser())
    except (KeyError, OSError):
        pass
    for src, kind in sources:
        if kind == "local":
            p = Path(src).expanduser().resolve()
            full.update({src, str(p)})
            # whole folder names, and their pieces in cache layouts that join owner and dataset name
            # (this kit's cache: owner__name; the Hugging Face hub cache: datasets--owner--name)
            parts = list(p.parts[1:])
            parts += [y for x in p.parts[1:] for y in re.split(r"__|--", x) if y != x]
            words.update(x for x in parts if len(x) >= 4 and x.lower() not in GENERIC_WORDS)
        elif share_names:
            shared.update(src.split("/"))
        else:
            full.add(src)
            words.update(src.split("/"))
    return sorted(full), sorted(w for w in words - shared if len(w) >= 3)


def check_private(text, full, words):
    """Raise PrivateDataError if any of `full` appears in text, or any of `words` as a whole word."""
    hits = [s for s in full if s and s in text]
    hits += [w for w in words if re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", text)]
    if hits:
        raise PrivateDataError(
            f"the result would contain {hits}: a path, user name or dataset name. Nothing was written to result.json "
            "or summary.md. If it comes from --task, reword it; pass --share-names only to publish Hub dataset ids.")


# ------------------------------------------------------------------------------------------------- run
def describe(arm, label, kind, share_names, tags):
    sp = arm["split"]
    d = {"label": label, "source": kind, "codebase_version": arm["codebase_version"], "robot_type": arm["robot_type"],
         "fps": arm["fps"], "units": arm["units"], "total_episodes": arm["total_episodes"],
         "episodes_by_rule": arm["episode_rules"], "held_out_episodes": len(sp["held_out"]),
         "fit_split_moving_s": round(sp["fit_moving_s"], 1), "wrist_camera": bool(arm["wrist_camera"]),
         "in_range_frac": round(arm["in_range_frac"], 3),
         "robot_settings": arm.get("robot_settings") or "not in the data",
         "day": tags["day"].get(label), "payload_g": tags["payload"].get(label), "task": tags["task"].get(label)}
    if share_names and kind == "hub":
        d["hub_id"] = arm["id"]
    return d


def _ci(num, den):
    return [float(v) for v in scoring.boot_ratio([{"n": num, "d": den}], "n", "d")]


def outcome(ci):
    """Fit vs generic on another dataset: 'helps' if the 95 % interval is below 1, 'hurts' if above, else 'unclear'."""
    return "helps" if ci[2] < 1 else "hurts" if ci[1] > 1 else "unclear"


def run(sources, out, amount="60", share_names=False, tags=None, voltage=None, max_iter=pipeline.MAX_ITER,
        log=print):
    """sources: dataset folders or Hub ids (two or more). Returns the result dict (also written to out)."""
    if len(sources) < 2:
        raise ValueError("give at least two datasets from the same arm")
    if amount not in rules.AMOUNTS:
        raise ValueError(f"unknown amount {amount}; choose from {', '.join(rules.AMOUNTS)}")
    out = Path(out)
    L = labels(len(sources))
    tags = {k: dict((tags or {}).get(k) or {}) for k in ("day", "payload", "task")}
    resolved = [resolve(s, lab) for s, lab in zip(sources, L)]
    full, words = private_strings([(s, k) for s, (_, k) in zip(sources, resolved)], share_names)

    arms, fits = {}, {}
    for lab, (key, kind) in zip(L, resolved):
        work = out / "work" / lab
        try:
            arm = pipeline.select(key, work, own=True, min_fit_s=rules.AMOUNTS[amount] if amount != "primary"
                                  else rules.AMOUNTS["60"])
        except pipeline.Rejected as e:
            raise pipeline.Rejected(e.args[0], f"dataset {lab}: {e.args[1]}") from e
        if arm["split"]["n_clean"] < rules.HELD_MIN + 1:
            raise pipeline.Rejected("arm_level", f"dataset {lab}: {arm['split']['n_clean']} clean episodes, needs "
                                                 f"{rules.HELD_MIN + 1} (held-out {rules.HELD_MIN} + 1 to fit)")
        sp = arm["split"]
        log(f"{lab}: {arm['total_episodes']} episodes, by rule {arm['episode_rules']}; held-out {len(sp['held_out'])}, "
            f"fit split {sp['fit_moving_s']:.0f} s moving")
        arms[lab] = (arm, kind)
    for lab, (arm, _) in arms.items():
        fits[lab] = pipeline.fit(arm, amount, out / "work" / lab, max_iter=max_iter)
        f = fits[lab]
        log(f"fit on {lab}: {f['moving_s']:.0f} s moving, cost {f['cost_start']:.3e} -> {f['cost_end']:.3e}, "
            f"{f['wall_s']:.0f} s, at bound: {f['at_bound'] or 'none'}")

    scores, pairs = {}, []
    for lab, (arm, _) in arms.items():
        extra = {f"fit_on_{o}": fits[o]["per_joint"] for o in L if o != lab}
        S = pipeline.score(arm, out / "work" / lab, extra)
        h = S["held_out"]
        own_key = f"fit_{amount}"
        name = {"stock": "stock", "generic": "generic", own_key: f"fit_on_{lab}", **{k: k for k in extra}}
        sq = {name[m]: [r[m]["moving"]["sum_tip2"] for r in h["per_episode"]] for m in name}
        n = [r["stock"]["moving"]["n"] for r in h["per_episode"]]
        models = {}
        for m, nm in name.items():
            models[nm] = {"tip_mm": S["moving_tip_mm"][m], "lag_ms_median": S["time_lag_ms_median"][m],
                          "per_episode_sum_tip2": sq[nm]}
            if nm.startswith("fit_on_"):
                models[nm]["over_generic"] = _ci(sq[nm], sq["generic"])
                models[nm]["over_stock"] = _ci(sq[nm], sq["stock"])
                models[nm]["beats_generic_episodes"] = h["beats_generic_episodes"][m]
        models["generic"]["over_stock"] = _ci(sq["generic"], sq["stock"])
        scores[lab] = {"held_out_episodes": h["episodes"], "per_episode_moving_rows": n, "moving_rows": h["moving_rows"],
                       "n_compared": h["n_compared"], "valid": S["valid"],
                       "real_lag_ms_median": S["time_lag_ms_median"]["real"], "models": models}
        own = models[f"fit_on_{lab}"]
        for o in L:
            if o == lab:
                continue
            c = models[f"fit_on_{o}"]
            g, gain = models["generic"]["tip_mm"], models["generic"]["tip_mm"] - own["tip_mm"]
            pairs.append({"fit_on": o, "scored_on": lab, "valid": S["valid"],
                          "tip_mm": {"generic": g, "own_fit": own["tip_mm"], "cross_fit": c["tip_mm"]},
                          "cross_over_generic": c["over_generic"], "own_over_generic": own["over_generic"],
                          "cross_over_own": _ci(sq[f"fit_on_{o}"], sq[f"fit_on_{lab}"]),
                          "retained_gain": (g - c["tip_mm"]) / gain if gain > 0 else None,
                          "outcome": outcome(c["over_generic"])})

    R = {"kind": KIND, "schema": SCHEMA, "kit_version": __version__, "mujoco": mujoco.__version__,
         "numpy": np.__version__, "python": platform.python_version(), "menagerie_commit": menagerie.COMMIT,
         "settings": {"fit_amount": amount, "fit_moving_s_target": rules.AMOUNTS[amount], "max_iter": max_iter,
                      "ridge": pipeline.RIDGE, "split_seed": rules.SPLIT_SEED, "held_out_frac": rules.HELD_FRAC,
                      "bootstrap": {"unit": "held-out episode", "seed": scoring.BOOT_SEED, "n": scoring.BOOT_N,
                                    "interval": 0.95},
                      "moving_tip_mm_s": scoring.MOVING_MM_S, "warmup_s": scoring.WARMUP_S,
                      "names_shared": bool(share_names)},
         "arm": {"model": "SO-101 follower (stated by the user)", "supply_voltage_v": voltage},
         "datasets": {lab: describe(a, lab, k, share_names, tags) for lab, (a, k) in arms.items()},
         "fits": {lab: {"moving_s": f["moving_s"], "episodes": len(f["episodes"]), "x_log_factors": f["x"],
                        "names": f["names"], "per_joint": f["per_joint"], "cost_start": f["cost_start"],
                        "cost_end": f["cost_end"], "at_bound": f["at_bound"]} for lab, f in fits.items()},
         "scores": scores, "pairs": pairs}
    write(R, out, full, words)
    return R


def write(R, out, full, words):
    """Check both files for private strings, then write them (nothing is written if the check fails)."""
    js, md = json.dumps(R, indent=1), summary(R)
    check_private(js + "\n" + md, full, words)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(js + "\n")
    (out / "summary.md").write_text(md)


# ------------------------------------------------------------------------------------------------- summary
def _r(ci):
    return f"{ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]"


def summary(R):
    s = R["settings"]
    method = (f"Fit on {s['fit_moving_s_target']:.0f} s of moving data per dataset ('{s['fit_amount']}'). Score: tip "
              "RMS on moving rows of each dataset's held-out episodes, by forward kinematics of the logged encoder "
              f"angles. Ratios with a 95 % episode bootstrap, seed {s['bootstrap']['seed']}.")
    lines = [f"# SO-101 replication result (so101-arm-twin {R['kit_version']}, MuJoCo {R['mujoco']})", "", method,
             f"Supply voltage: {R['arm']['supply_voltage_v'] or 'not given'}.", "",
             "| dataset | day | payload g | task | episodes by rule | held-out | fit split moving s | registers |",
             "|---|---|---|---|---|---|---|---|"]
    for lab, d in R["datasets"].items():
        name = f"{lab} (`{d['hub_id']}`)" if d.get("hub_id") else lab
        reg = "logged" if isinstance(d["robot_settings"], list) else "not logged"
        rules_ = ", ".join(f"{k} {v}" for k, v in d["episodes_by_rule"].items())
        lines.append(f"| {name} | {d['day'] or '-'} | {d['payload_g'] or '-'} | {d['task'] or '-'} | {rules_} | "
                     f"{d['held_out_episodes']} | {d['fit_split_moving_s']:.0f} | {reg} |")
    for lab, sc in R["scores"].items():
        bad = "" if sc["valid"] else " (NOT VALID: too little held-out data or a non-finite replay)"
        head = f"## Held-out episodes of {lab}: {len(sc['held_out_episodes'])} episodes, {sc['moving_rows']} moving rows"
        lines += ["", head + bad, "",
                  "| model | tip mm | x generic [95 % CI] | episodes better than generic |", "|---|---|---|---|"]
        for m, v in sc["models"].items():
            ratio = _r(v["over_generic"]) if "over_generic" in v else "1" if m == "generic" else "-"
            better = f"{v['beats_generic_episodes']}/{sc['n_compared']}" if "beats_generic_episodes" in v else "-"
            label = {"stock": "stock Menagerie", "generic": "generic (pid5)"}.get(m, m.replace("fit_on_", "fit on "))
            lines.append(f"| {label} | {v['tip_mm']:.2f} | {ratio} | {better} |")
    lines += ["", "## Does a fit carry to another dataset?", "",
              ("| fit on | scored on | fit / generic [95 % CI] | own fit / generic | fit / own fit "
               "| share of own gain kept | reading |"),
              "|---|---|---|---|---|---|---|"]
    for p in R["pairs"]:
        kept = "-" if p["retained_gain"] is None else f"{p['retained_gain']:.2f}"
        note = "" if p["valid"] else ", not valid"
        lines.append(f"| {p['fit_on']} | {p['scored_on']} | {_r(p['cross_over_generic'])} | "
                     f"{p['own_over_generic'][0]:.3f} | {p['cross_over_own'][0]:.3f} | {kept} | {p['outcome']}{note} |")
    reading = ("Reading: 'helps' means the whole interval is below 1 (the fit from the other dataset beats the generic "
               "set), 'hurts' means it is above 1, 'unclear' means it spans 1. One arm cannot settle whether a fit "
               "captures the arm or the dataset; results from many arms can.")
    lines += ["", reading, ""]
    return "\n".join(lines)
