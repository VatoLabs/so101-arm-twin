# The replication kit (passive mode). Synthetic LeRobot datasets written to a temporary folder; no network.
# The end-to-end test needs Menagerie's robotstudio_so101 on disk (SO101_MENAGERIE, or the tool's cache) and is
# skipped without it.
import getpass
import json
import os
from pathlib import Path

import numpy as np
import pytest
import synth

from so101_arm_twin import cli, config, hub, menagerie, pipeline, replicate


def _menagerie_folder():
    for p in (os.environ.get("SO101_MENAGERIE"), config.DEFAULT_CACHE.expanduser() / "_menagerie" / "robotstudio_so101"):
        if p and (Path(p) / "so101.xml").exists():
            return Path(p)
    return None


MEN = _menagerie_folder()
needs_menagerie = pytest.mark.skipif(MEN is None, reason="Menagerie robotstudio_so101 not on disk (set SO101_MENAGERIE)")


def _info(**kw):
    feat = {"names": hub.NAMES}
    info = {"codebase_version": "v3.0", "robot_type": "so101_follower", "fps": 30,
            "features": {"observation.state": feat, "action": feat}}
    info.update(kw)
    return info


# ------------------------------------------------------------------------------------------------- no physics
def test_own_gate():
    assert hub.own_gate(_info()) is None
    assert hub.own_gate(_info(robot_type="so_follower")) is None  # current LeRobot's name for SO-100 and SO-101
    assert hub.own_gate(_info(robot_type="so100_follower")).startswith("robot_type")
    assert hub.own_gate(_info(fps=15)) == "fps 15"
    bad = _info()
    bad["features"]["action"] = {"names": hub.NAMES[:5]}
    assert hub.own_gate(bad).startswith("action names")


def test_labels_and_tags():
    assert replicate.labels(3) == ["A", "B", "C"]
    assert replicate.parse_tags(["a=1", "B = 3 "], ["A", "B"]) == {"A": "1", "B": "3"}
    assert replicate.parse_tags(None, ["A"]) == {}
    with pytest.raises(ValueError):
        replicate.parse_tags(["C=1"], ["A", "B"])
    with pytest.raises(ValueError):
        replicate.parse_tags(["A1"], ["A", "B"])


def test_resolve_local_and_hub(tmp_path):
    folder = tmp_path / "my_pick_day1"
    (folder / "meta").mkdir(parents=True)
    (folder / "meta" / "info.json").write_text("{}")
    try:
        assert replicate.resolve(str(folder), "A") == ("local/A", "local")
        assert hub.local_dir("local/A") == folder
        assert hub.fetch("local/A", "meta/info.json") == folder / "meta" / "info.json"  # no Hub call
        assert hub.data_files_and_sizes("local/A", {0: "data/x.parquet"}) == (["data/x.parquet"], 0)
    finally:
        hub.LOCAL.pop("local/A", None)
    assert replicate.resolve("someone/so101_pick", "B") == ("someone/so101_pick", "hub")
    with pytest.raises(ValueError):
        replicate.resolve(str(tmp_path / "missing"), "A")


def test_private_strings_and_check(tmp_path):
    src = str(tmp_path / "alice_robot" / "pick_day1")
    full, words = replicate.private_strings([(src, "local"), ("bobns/so101_cups", "hub")], share_names=False)
    assert src in full and "bobns/so101_cups" in full and str(Path.home()) in full
    assert {"alice_robot", "pick_day1", "bobns", "so101_cups"} <= set(words)
    replicate.check_private('{"label": "A", "task": "pick"}', full, words)
    for text in ('{"task": "alice_robot pick"}', f'{{"p": "{src}"}}', '{"id": "bobns/so101_cups"}'):
        with pytest.raises(replicate.PrivateDataError):
            replicate.check_private(text, full, words)
    replicate.check_private('{"task": "alice_robots"}', full, words)  # whole words only
    _, words = replicate.private_strings([("bobns/so101_cups", "hub")], share_names=True)
    assert "bobns" not in words and "so101_cups" not in words


def test_private_owner_inside_cache_folder_name(tmp_path):
    # Real cache folders join owner and dataset: <owner>__<name> (this kit's cache, found on the public pair) and
    # datasets--<owner>--<name> (the Hugging Face hub cache). The owner alone must be blocked too.
    for folder in ("carolns__so101_mugs", "datasets--carolns--so101_mugs"):
        full, words = replicate.private_strings([(str(tmp_path / folder), "local")], share_names=False)
        assert {"carolns", "so101_mugs"} <= set(words)
        with pytest.raises(replicate.PrivateDataError):
            replicate.check_private('{"task": "carolns arm"}', full, words)
        assert "datasets" not in words


def test_outcome():
    assert replicate.outcome([0.8, 0.7, 0.9]) == "helps"
    assert replicate.outcome([1.3, 1.1, 1.5]) == "hurts"
    assert replicate.outcome([0.95, 0.8, 1.1]) == "unclear"


def test_bootstrap_seed_fixed():
    num, den = [1.0, 2.0, 0.5, 3.0], [2.0, 2.5, 1.5, 2.0]
    assert replicate._ci(num, den) == replicate._ci(num, den)


def test_cli_parses_and_calls_run(tmp_path, monkeypatch):
    seen = {}

    def fake_run(sources, out, **kw):
        seen.update(sources=sources, out=out, **kw)
        return {"stop": True}

    monkeypatch.setattr(replicate, "run", fake_run)
    monkeypatch.setattr(replicate, "summary", lambda R: "summary")
    monkeypatch.setattr(menagerie, "use", lambda p=None: None)
    cli.main(["replicate", "x/so101_a", "x/so101_b", "--out", str(tmp_path), "--day", "A=1", "--day", "B=4",
              "--payload-g", "B=200", "--task", "A=teleop pick", "--voltage", "12", "--cache", str(tmp_path)])
    assert seen["sources"] == ["x/so101_a", "x/so101_b"] and seen["amount"] == "60" and not seen["share_names"]
    assert seen["tags"] == {"day": {"A": "1", "B": "4"}, "payload": {"B": "200"}, "task": {"A": "teleop pick"}}
    assert seen["voltage"] == "12"
    with pytest.raises(SystemExit):
        cli.main(["replicate", "x/so101_a", "x/so101_b", "--out", str(tmp_path), "--day", "C=1"])


def test_no_motion_code():
    """The kit reads logs only: no serial port, no LeRobot robot classes, no motor bus."""
    src = Path(replicate.__file__).read_text() + Path(hub.__file__).read_text()
    for word in ("serial", "make_robot", "FeetechMotorsBus", "send_action", "/dev/"):
        assert word not in src


# ------------------------------------------------------------------------------------------------- physics
@pytest.fixture(scope="module")
def kit_run(tmp_path_factory):
    if MEN is None:
        pytest.skip("Menagerie not on disk")
    W = tmp_path_factory.mktemp("kit")
    old = (config.cache, config.threads, config.offline, config.menagerie)
    config.cache, config.threads, config.offline = W / "cache", 4, False
    menagerie.use(str(MEN))
    arm = synth.real_arm(W / "arm", {"damping": 3.0, "frictionloss": 2.0})
    srcs = [synth.write_dataset(W / "alice_robot" / "day1_pick", arm, seed=1),
            synth.write_dataset(W / "alice_robot" / "day2_pour", arm, seed=2)]
    # a logged register column on B (as a recorder that saves servo settings would write it)
    import pandas as pd
    ep = srcs[1] / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    df = pd.read_parquet(ep)
    df["robot_settings"] = json.dumps({"P_Coefficient": 16, "D_Coefficient": 32})
    df.to_parquet(ep)
    try:
        R = replicate.run([str(s) for s in srcs], W / "out", tags={"day": {"A": "1", "B": "2"}, "task": {"B": "pour"}},
                          voltage="12", max_iter=2, log=lambda s: None)
        yield R, W, srcs
    finally:
        config.cache, config.threads, config.offline, config.menagerie = old
        hub.LOCAL.clear()


@needs_menagerie
def test_end_to_end_files_and_privacy(kit_run):
    R, W, _ = kit_run
    js = (W / "out" / "result.json").read_text()
    md = (W / "out" / "summary.md").read_text()
    assert json.loads(js) == json.loads(json.dumps(R))
    for s in (str(W), "alice_robot", "day1_pick", "day2_pour", str(Path.home()), getpass.getuser()):
        assert s not in js and s not in md
    assert R["datasets"]["A"]["source"] == "local" and "hub_id" not in R["datasets"]["A"]
    assert R["datasets"]["A"]["robot_settings"] == "not in the data"
    assert R["datasets"]["B"]["robot_settings"] == ['{"P_Coefficient": 16, "D_Coefficient": 32}']
    assert R["datasets"]["B"]["task"] == "pour" and R["arm"]["supply_voltage_v"] == "12"
    assert R["settings"]["bootstrap"]["seed"] == 0 and R["settings"]["fit_amount"] == "60"
    assert (W / "out" / "work" / "A" / "fit_60.json").exists()


@needs_menagerie
def test_end_to_end_numbers(kit_run):
    R, _, _ = kit_run
    assert {(p["fit_on"], p["scored_on"]) for p in R["pairs"]} == {("A", "B"), ("B", "A")}
    for sc in R["scores"].values():
        assert sc["valid"] and sc["n_compared"] == len(sc["held_out_episodes"]) >= 3
        m = sc["models"]
        assert set(m) == {"stock", "generic", "fit_on_A", "fit_on_B"}
        assert all(np.isfinite(v["tip_mm"]) for v in m.values())
        assert m["generic"]["tip_mm"] < m["stock"]["tip_mm"]
        for k in ("fit_on_A", "fit_on_B"):
            pt, lo, hi = m[k]["over_generic"]
            assert lo <= pt <= hi
            # one simulated arm behind both datasets: every fit beats the generic set on every dataset
            assert hi < 1
        assert len(m["generic"]["per_episode_sum_tip2"]) == len(sc["held_out_episodes"])
    for p in R["pairs"]:
        assert p["outcome"] == "helps" and p["retained_gain"] > 0.5
    assert len(R["fits"]["A"]["x_log_factors"]) == 30


@needs_menagerie
def test_private_data_blocks_writing(kit_run, tmp_path):
    R, _, _ = kit_run
    bad = json.loads(json.dumps(R))
    bad["datasets"]["A"]["task"] = "alice_robot at home"
    with pytest.raises(replicate.PrivateDataError):
        replicate.write(bad, tmp_path / "o", [], ["alice_robot"])
    assert not (tmp_path / "o").exists()


def test_rejects_short_own_dataset(tmp_path, monkeypatch):
    if MEN is None:
        pytest.skip("Menagerie not on disk")
    monkeypatch.setattr(config, "cache", tmp_path / "cache")
    menagerie.use(str(MEN))
    arm = synth.real_arm(tmp_path / "arm", {})
    a = synth.write_dataset(tmp_path / "a", arm, seed=1, n_episodes=4, seconds=8.0)
    try:
        with pytest.raises(pipeline.Rejected, match="dataset A: fit split"):
            replicate.run([str(a), str(a)], tmp_path / "out", log=lambda s: None)
        assert not (tmp_path / "out" / "result.json").exists()
    finally:
        hub.LOCAL.clear()
