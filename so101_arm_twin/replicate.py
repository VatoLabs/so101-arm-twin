"""Replication kit, passive mode: does a per-arm fit capture the arm, or only the dataset it was fitted on?

The user gives two or more LeRobot datasets recorded on their own SO-101 follower (different days and/or tasks).
Each dataset is selected with the same episode rules as `fit`, split into held-out and fit episodes several times
(seeded from the data content, not its name), fitted on the first minute of moving data of each split (by default),
and every fit is scored on every dataset's held-out episodes of the same split next to stock Menagerie and the generic
set (pid5). Same scorer as the report: moving-row tip RMS by encoder forward kinematics. Each ratio is reported as the
median over splits, the range over splits and a combined interval (episode bootstrap within each split, pooled over
splits). Nothing here talks to a servo or moves an arm: it reads logged joint data only.

Outputs: <out>/result.json and <out>/summary.md (labels A, B, ... instead of dataset names or paths unless the user
opts in), and <out>/work/<label>/ with the selection and, per split, split<i>/ with the fit, model and score files
(these hold dataset ids and stay on the user's machine)."""
import getpass
import json
import platform
import re
from pathlib import Path

import mujoco
import numpy as np

from . import __version__, hub, menagerie, pipeline, rules, scoring

SCHEMA = 2  # 2: several splits per dataset (median, range, combined interval)
KIND = "so101-arm-twin replication result"
SPLITS = 5  # held-out / fit splits per dataset
SPLIT_BASE_SEED = 0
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
        key = f"local/{label}"  # carries no path or name (seeds the split only with --split-seed-from-name)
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
def describe(arms, label, kind, share_names, tags):
    """One dataset for the result; `arms`: its arm record per split."""
    arm = arms[0]
    d = {"label": label, "source": kind, "codebase_version": arm["codebase_version"], "robot_type": arm["robot_type"],
         "fps": arm["fps"], "units": arm["units"], "total_episodes": arm["total_episodes"],
         "episodes_by_rule": arm["episode_rules"], "held_out_episodes": len(arm["split"]["held_out"]),
         "fit_split_moving_s": [round(a["split"]["fit_moving_s"], 1) for a in arms],
         "wrist_camera": bool(arm["wrist_camera"]), "in_range_frac": round(arm["in_range_frac"], 3),
         "robot_settings": arm.get("robot_settings") or "not in the data",
         "day": tags["day"].get(label), "payload_g": tags["payload"].get(label), "task": tags["task"].get(label)}
    if share_names and kind == "hub":
        d["hub_id"] = arm["id"]
    return d


def boot_seed(i):
    """Bootstrap seed of split i: scoring.BOOT_SEED for split 0 (as the single-split kit), [BOOT_SEED, i] after."""
    return scoring.BOOT_SEED if i == 0 else [scoring.BOOT_SEED, i]


def _ci(num, den, seed=scoring.BOOT_SEED):
    """([point, lo, hi] at 95 %, the bootstrap ratios) of the pooled RMS ratio sqrt(sum num / sum den)."""
    point, r = scoring.boot_draws([{"n": num, "d": den}], "n", "d", seed)
    return [float(point), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))], r


def combine(per_split):
    """[(ci, bootstrap ratios)] per split -> median and range of the split points, the combined 95 % interval
    (2.5 and 97.5 percentiles of all splits' bootstrap ratios pooled, the same number from each split), and the
    per-split [point, lo, hi]."""
    pts = [ci[0] for ci, _ in per_split]
    pooled = np.concatenate([r for _, r in per_split])
    return {"median": float(np.median(pts)), "range": [float(min(pts)), float(max(pts))],
            "combined": [float(np.percentile(pooled, 2.5)), float(np.percentile(pooled, 97.5))],
            "per_split": [ci for ci, _ in per_split]}


def spread(values):
    """Median and range over splits of a per-split number (None left out), and the per-split values."""
    v = [x for x in values if x is not None]
    return {"median": float(np.median(v)) if v else None, "range": [float(min(v)), float(max(v))] if v else None,
            "per_split": list(values)}


def outcome(ci):
    """Fit vs generic on another dataset: 'helps' if the 95 % interval is below 1, 'hurts' if above, else 'unclear'."""
    return "helps" if ci[2] < 1 else "hurts" if ci[1] > 1 else "unclear"


def score_split(arms, fits, amount, out, i):
    """Every fit of split i on every dataset's held-out episodes of split i. Returns (scores, pairs, ratios) where
    ratios[(scored on, model, name)] holds the bootstrap ratios, kept for the combined interval."""
    L, seed = list(arms), boot_seed(i)
    scores, pairs, draws = {}, [], {}
    for lab in L:
        extra = {f"fit_on_{o}": fits[o][i]["per_joint"] for o in L if o != lab}
        S = pipeline.score(arms[lab][i], out / "work" / lab / f"split{i}", extra)
        h = S["held_out"]
        name = {"stock": "stock", "generic": "generic", f"fit_{amount}": f"fit_on_{lab}", **{k: k for k in extra}}
        sq = {name[m]: [r[m]["moving"]["sum_tip2"] for r in h["per_episode"]] for m in name}
        models = {nm: {"tip_mm": S["moving_tip_mm"][m], "lag_ms_median": S["time_lag_ms_median"][m],
                       "per_episode_sum_tip2": sq[nm]} for m, nm in name.items()}
        for m, nm in name.items():
            refs = ("generic", "stock") if nm.startswith("fit_on_") else ("stock",) if nm == "generic" else ()
            for ref in refs:
                models[nm][f"over_{ref}"], draws[(lab, nm, f"over_{ref}")] = _ci(sq[nm], sq[ref], seed)
            if nm.startswith("fit_on_"):
                models[nm]["beats_generic_episodes"] = h["beats_generic_episodes"][m]
        scores[lab] = {"held_out_episodes": h["episodes"],
                       "per_episode_moving_rows": [r["stock"]["moving"]["n"] for r in h["per_episode"]],
                       "moving_rows": h["moving_rows"], "n_compared": h["n_compared"], "valid": S["valid"],
                       "real_lag_ms_median": S["time_lag_ms_median"]["real"], "models": models}
        own = models[f"fit_on_{lab}"]
        for o in L:
            if o == lab:
                continue
            c = models[f"fit_on_{o}"]
            over_own, draws[(lab, f"fit_on_{o}", "over_own")] = _ci(sq[f"fit_on_{o}"], sq[f"fit_on_{lab}"], seed)
            g, gain = models["generic"]["tip_mm"], models["generic"]["tip_mm"] - own["tip_mm"]
            pairs.append({"fit_on": o, "scored_on": lab, "valid": S["valid"],
                          "tip_mm": {"generic": g, "own_fit": own["tip_mm"], "cross_fit": c["tip_mm"]},
                          "cross_over_generic": c["over_generic"], "own_over_generic": own["over_generic"],
                          "cross_over_own": over_own,
                          "retained_gain": (g - c["tip_mm"]) / gain if gain > 0 else None,
                          "outcome": outcome(c["over_generic"])})
    return scores, pairs, draws


def aggregate(splits, draws):
    """Per-dataset scores and per-pair results over splits: median, range and combined interval of every ratio."""
    scores = {}
    for lab, s0 in splits[0]["scores"].items():
        per = [s["scores"][lab] for s in splits]
        models = {}
        for nm, m0 in s0["models"].items():
            v = [p["models"][nm] for p in per]
            models[nm] = {"tip_mm": spread([x["tip_mm"] for x in v])}
            for key in ("over_generic", "over_stock"):
                if key in m0:
                    models[nm][key] = combine([(x[key], draws[i][(lab, nm, key)]) for i, x in enumerate(v)])
            if "beats_generic_episodes" in m0:
                models[nm]["beats_generic_episodes"] = spread([x["beats_generic_episodes"] for x in v])
        scores[lab] = {"held_out_episodes": len(s0["held_out_episodes"]),
                       "moving_rows": spread([p["moving_rows"] for p in per]),
                       "n_compared": spread([p["n_compared"] for p in per]),
                       "valid": all(p["valid"] for p in per), "valid_splits": sum(p["valid"] for p in per),
                       "models": models}
    pairs = []
    for k, p0 in enumerate(splits[0]["pairs"]):
        per = [s["pairs"][k] for s in splits]
        o, lab = p0["fit_on"], p0["scored_on"]

        def comb(key, model, name, per=per, lab=lab):
            return combine([(p[key], draws[i][(lab, model, name)]) for i, p in enumerate(per)])

        cross = comb("cross_over_generic", f"fit_on_{o}", "over_generic")
        pairs.append({"fit_on": o, "scored_on": lab, "valid": all(p["valid"] for p in per),
                      "valid_splits": sum(p["valid"] for p in per),
                      "tip_mm": {m: spread([p["tip_mm"][m] for p in per]) for m in p0["tip_mm"]},
                      "cross_over_generic": cross,
                      "own_over_generic": comb("own_over_generic", f"fit_on_{lab}", "over_generic"),
                      "cross_over_own": comb("cross_over_own", f"fit_on_{o}", "over_own"),
                      "retained_gain": spread([p["retained_gain"] for p in per]),
                      "outcome": outcome([cross["median"], *cross["combined"]]),
                      "outcome_per_split": [p["outcome"] for p in per]})
    return scores, pairs


def run(sources, out, amount="60", share_names=False, tags=None, voltage=None, max_iter=pipeline.MAX_ITER,
        splits=SPLITS, split_seed_from_name=False, log=print):
    """sources: dataset folders or Hub ids (two or more). splits: held-out / fit splits per dataset, seeded from the
    data content (split_seed_from_name: from the dataset key, as the single-split kit did). Returns the result dict
    (also written to out)."""
    if len(sources) < 2:
        raise ValueError("give at least two datasets from the same arm")
    if amount not in rules.AMOUNTS:
        raise ValueError(f"unknown amount {amount}; choose from {', '.join(rules.AMOUNTS)}")
    if int(splits) < 1:
        raise ValueError("--splits must be at least 1")
    splits = int(splits)
    out = Path(out)
    L = labels(len(sources))
    tags = {k: dict((tags or {}).get(k) or {}) for k in ("day", "payload", "task")}
    resolved = [resolve(s, lab) for s, lab in zip(sources, L)]
    full, words = private_strings([(s, k) for s, (_, k) in zip(sources, resolved)], share_names)
    min_fit_s = rules.AMOUNTS[amount] if amount != "primary" else rules.AMOUNTS["60"]

    def seed(key, arm, i):
        return rules.split_entropy(key, None if split_seed_from_name else arm["content_key"], i, SPLIT_BASE_SEED)

    arms, kinds, fits = {}, {}, {}
    for lab, (key, kind) in zip(L, resolved):
        try:
            arm = pipeline.select(key, out / "work" / lab, own=True, min_fit_s=min_fit_s,
                                  split_seed=lambda a, key=key: seed(key, a, 0))
        except pipeline.Rejected as e:
            raise pipeline.Rejected(e.args[0], f"dataset {lab}: {e.args[1]}") from e
        if arm["split"]["n_clean"] < rules.HELD_MIN + 1:
            raise pipeline.Rejected("arm_level", f"dataset {lab}: {arm['split']['n_clean']} clean episodes, needs "
                                                 f"{rules.HELD_MIN + 1} (held-out {rules.HELD_MIN} + 1 to fit)")
        rec = {int(e): v for e, v in arm["episodes"].items()}
        per = [arm]
        for i in range(1, splits):
            sp = rules.split(key, rec, seed(key, arm, i))
            if sp["fit_moving_s"] < min_fit_s:
                raise pipeline.Rejected("arm_level", f"dataset {lab}, split {i}: fit split has {sp['fit_moving_s']:.0f}"
                                                     f" s of moving data, needs {min_fit_s:.0f} s")
            per.append({**arm, "split": sp})
        arms[lab], kinds[lab] = per, kind
        fs = [a["split"]["fit_moving_s"] for a in per]
        log(f"{lab}: {arm['total_episodes']} episodes, by rule {arm['episode_rules']}; {splits} splits, held-out "
            f"{len(arm['split']['held_out'])}, fit split {min(fs):.0f} to {max(fs):.0f} s moving")

    for lab, per in arms.items():
        fits[lab] = []
        for i, arm in enumerate(per):
            folder = out / "work" / lab / f"split{i}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "split.json").write_text(json.dumps({"index": i, "seed": seed(arm["id"], arm, i),
                                                           "split": arm["split"]}, indent=1))
            f = pipeline.fit(arm, amount, folder, max_iter=max_iter)
            fits[lab].append(f)
            log(f"fit on {lab}, split {i}: {f['moving_s']:.0f} s moving, cost {f['cost_start']:.3e} -> "
                f"{f['cost_end']:.3e}, {f['wall_s']:.0f} s, at bound: {f['at_bound'] or 'none'}")

    per_split, draws = [], []
    for i in range(splits):
        sc, pr, dr = score_split(arms, fits, amount, out, i)
        per_split.append({"index": i, "fits": {lab: {
            "moving_s": f[i]["moving_s"], "episodes": len(f[i]["episodes"]), "x_log_factors": f[i]["x"],
            "names": f[i]["names"], "per_joint": f[i]["per_joint"], "cost_start": f[i]["cost_start"],
            "cost_end": f[i]["cost_end"], "at_bound": f[i]["at_bound"]} for lab, f in fits.items()},
            "scores": sc, "pairs": pr})
        draws.append(dr)
    scores, pairs = aggregate(per_split, draws)

    R = {"kind": KIND, "schema": SCHEMA, "kit_version": __version__, "mujoco": mujoco.__version__,
         "numpy": np.__version__, "python": platform.python_version(), "menagerie_commit": menagerie.COMMIT,
         "settings": {"fit_amount": amount, "fit_moving_s_target": rules.AMOUNTS[amount], "max_iter": max_iter,
                      "ridge": pipeline.RIDGE,
                      "split": {"n": splits, "seed_from": "name" if split_seed_from_name else "content",
                                "base_seed": SPLIT_BASE_SEED, "split_seed": rules.SPLIT_SEED,
                                "held_out_frac": rules.HELD_FRAC},
                      "bootstrap": {"unit": "held-out episode", "seed": scoring.BOOT_SEED,
                                    "seed_per_split": "seed for split 0, [seed, i] for split i",
                                    "n_per_split": scoring.BOOT_N, "interval": 0.95,
                                    "combined": "percentiles of all splits' bootstrap ratios pooled"},
                      "moving_tip_mm_s": scoring.MOVING_MM_S, "warmup_s": scoring.WARMUP_S,
                      "names_shared": bool(share_names)},
         "arm": {"model": "SO-101 follower (stated by the user)", "supply_voltage_v": voltage},
         "datasets": {lab: describe(per, lab, kinds[lab], share_names, tags) for lab, per in arms.items()},
         "scores": scores, "pairs": pairs, "splits": per_split}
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


def _c(st):
    """Median over splits [combined 95 % interval]."""
    return f"{st['median']:.3f} [{st['combined'][0]:.3f}, {st['combined'][1]:.3f}]"


def _rg(st, f=".3f"):
    lo, hi = st["range"]
    return f"{lo:{f}}" if f"{lo:{f}}" == f"{hi:{f}}" else f"{lo:{f}} to {hi:{f}}"


def summary(R):
    s = R["settings"]
    n = s["split"]["n"]
    seeded = "the data content" if s["split"]["seed_from"] == "content" else "the dataset key (--split-seed-from-name)"
    method = (f"Fit on {s['fit_moving_s_target']:.0f} s of moving data per dataset ('{s['fit_amount']}'). Score: tip "
              "RMS on moving rows of each dataset's held-out episodes, by forward kinematics of the logged encoder "
              f"angles. {n} held-out / fit split{'s' if n > 1 else ''} per dataset, seeded from {seeded}; the fits "
              f"and scores are repeated on each split. Ratios: median over splits, range of the split values, and a "
              f"combined 95 % interval (episode bootstrap within each split, {s['bootstrap']['n_per_split']} draws "
              "per split, all draws pooled).")
    lines = [f"# SO-101 replication result (so101-arm-twin {R['kit_version']}, MuJoCo {R['mujoco']})", "", method,
             f"Supply voltage: {R['arm']['supply_voltage_v'] or 'not given'}.", "",
             "| dataset | day | payload g | task | episodes by rule | held-out | fit split moving s | registers |",
             "|---|---|---|---|---|---|---|---|"]
    for lab, d in R["datasets"].items():
        name = f"{lab} (`{d['hub_id']}`)" if d.get("hub_id") else lab
        reg = "logged" if isinstance(d["robot_settings"], list) else "not logged"
        rules_ = ", ".join(f"{k} {v}" for k, v in d["episodes_by_rule"].items())
        fs = d["fit_split_moving_s"]
        fs = f"{min(fs):.0f}" if round(min(fs)) == round(max(fs)) else f"{min(fs):.0f} to {max(fs):.0f}"
        lines.append(f"| {name} | {d['day'] or '-'} | {d['payload_g'] or '-'} | {d['task'] or '-'} | {rules_} | "
                     f"{d['held_out_episodes']} | {fs} | {reg} |")
    for lab, sc in R["scores"].items():
        bad = "" if sc["valid"] else (f" (NOT VALID on {n - sc['valid_splits']} of {n} splits: too little held-out "
                                      "data or a non-finite replay)")
        head = (f"## Held-out episodes of {lab}: {sc['held_out_episodes']} episodes per split, "
                f"{_rg(sc['moving_rows'], '.0f')} moving rows")
        lines += ["", head + bad, "",
                  ("| model | tip mm, median (range) | x generic, median [combined 95 %] | x generic, range over splits "
                   "| episodes better than generic, median |"), "|---|---|---|---|---|"]
        for m, v in sc["models"].items():
            og = v.get("over_generic")
            ratio, rng = (_c(og), _rg(og)) if og else ("1", "-") if m == "generic" else ("-", "-")
            better = (f"{v['beats_generic_episodes']['median']:g}/{sc['n_compared']['median']:g}"
                      if "beats_generic_episodes" in v else "-")
            label = {"stock": "stock Menagerie", "generic": "generic (pid5)"}.get(m, m.replace("fit_on_", "fit on "))
            lines.append(f"| {label} | {v['tip_mm']['median']:.2f} ({_rg(v['tip_mm'], '.2f')}) | {ratio} | {rng} | "
                         f"{better} |")
    lines += ["", "## Does a fit carry to another dataset?", "",
              ("| fit on | scored on | fit / generic, median [combined 95 %] | range over splits | own fit / generic "
               "| fit / own fit | share of own gain kept | reading | readings per split |"),
              "|---|---|---|---|---|---|---|---|---|"]
    for p in R["pairs"]:
        rg = p["retained_gain"]
        kept = "-" if rg["median"] is None else f"{rg['median']:.2f}"
        note = "" if p["valid"] else f", not valid on {n - p['valid_splits']} of {n} splits"
        counts = {o: p["outcome_per_split"].count(o) for o in ("helps", "unclear", "hurts")}
        per = ", ".join(f"{o} {c}" for o, c in counts.items() if c)
        lines.append(f"| {p['fit_on']} | {p['scored_on']} | {_c(p['cross_over_generic'])} | "
                     f"{_rg(p['cross_over_generic'])} | {p['own_over_generic']['median']:.3f} | "
                     f"{p['cross_over_own']['median']:.3f} | {kept} | {p['outcome']}{note} | {per} |")
    lines += ["", "## Fit / generic on each split", "",
              "| split | " + " | ".join(f"fit {p['fit_on']} on {p['scored_on']}" for p in R["pairs"]) + " |",
              "|---|" + "---|" * len(R["pairs"])]
    for i in range(n):
        lines.append(f"| {i} | " + " | ".join(_r(p["cross_over_generic"]["per_split"][i]) for p in R["pairs"]) + " |")
    reading = ("Reading: 'helps' means the whole combined interval is below 1 (the fit from the other dataset beats the "
               "generic set), 'hurts' means it is above 1, 'unclear' means it spans 1. One arm cannot settle whether "
               "a fit captures the arm or the dataset; results from many arms can.")
    lines += ["", reading, ""]
    return "\n".join(lines)
