# The episode rules, the SO-101-only gate, the split and the bootstrap. Synthetic arrays only: no network, no physics.
import numpy as np

from so101_arm_twin import episodes, hub, rules, scoring

FPS = 30.0


def _t(n):
    return np.arange(n) / FPS


def test_runs():
    assert rules.runs([0, 1, 1, 1, 0, 1, 1], 2) == [(1, 4), (5, 7)]
    assert rules.runs([0, 1, 1, 1, 0, 1, 1], 3) == [(1, 4)]
    assert rules.runs([0, 0], 1) == []


def test_frame_jump():
    s = np.zeros((10, 5))
    assert not rules.frame_jump(s, FPS)
    s[5:, 2] = 14.0  # 420 deg/s at 30 fps: below 450
    assert not rules.frame_jump(s, FPS)
    s[5:, 2] = 16.0
    assert rules.frame_jump(s, FPS)


def test_torque_off_t1_t2_and_normal_settle():
    n = 90
    g = np.zeros((n, 5))
    s = np.zeros((n, 5))
    s[:, 1] = np.linspace(0, 20, n)  # goal still 3 s, follower drifts 20 deg: passive motion
    assert rules.torque_off(s, g, FPS) == "T1"
    s = np.zeros((n, 5))
    s[:10, 1] = np.linspace(-15, 0, 10)  # settles within 0.33 s after the goal stops: normal
    assert rules.torque_off(s, g, FPS) is None
    g = np.zeros((n, 5))
    g[:, 0] = np.linspace(0, 30, n)  # goal moves 30 deg, all joints frozen
    s = np.zeros((n, 5))
    assert rules.torque_off(s, g, FPS) == "T2"


def test_limits():
    g = np.zeros((100, 5))
    assert not rules.past_menagerie(g)
    g[:5, 1] = 105.0  # lift range +-100 deg + 1 deg margin; 5 % of frames
    assert rules.past_menagerie(g)
    g[:5, 1] = 100.5
    assert not rules.past_menagerie(g)
    env = (np.full(5, -50.0), np.full(5, 50.0))
    g = np.zeros((100, 5))
    g[:2, 3] = 53.0  # 2 % of frames past the envelope + 2 deg
    assert rules.past_envelope(g, env)
    g[:2, 3] = 51.5
    assert not rules.past_envelope(g, env)


def test_stall():
    n = 60
    t = _t(n)
    g = np.zeros((n, 5))
    s = np.zeros((n, 5))
    g[:, 2] = 12.0  # elbow 12 deg from the goal, not moving, 2 s
    assert rules.stall(s, g, t) == [2]
    s[:, 2] = np.linspace(0, 12, n)  # moving towards it at 6 deg/s: not a stall
    assert rules.stall(s, g, t) == []


def test_so101_gate():
    assert hub.so101_gate("a/so101_pick", {"robot_type": "so101_follower"}) is None
    assert hub.so101_gate("a/SO-101-pick", {"robot_type": "so_follower"}) is None
    assert hub.so101_gate("a/so101_pick", {"robot_type": "so100_follower"}).startswith("robot_type")
    assert hub.so101_gate("a/so100_so101_mix", {"robot_type": "so101_follower"}) == "SO-100 in name"
    assert hub.so101_gate("a/pick_place", {"robot_type": "so101_follower"}).startswith("SO-101 not in name")


def test_split_disjoint_and_amounts():
    rec = {e: {"rule": None, "stall_joints": [], "moving_s": 40.0} for e in range(40)}
    rec[3]["stall_joints"] = [1]
    rec[4]["rule"] = "no_motion"
    sp = rules.split("ns/data", rec)
    assert sp["n_clean"] == 38 and sp["n_stall"] == 1 and sp["stall_scored"] == [3]
    assert len(sp["held_out"]) == 11  # round(0.3 * 38)
    assert not set(sp["held_out"]) & set(sp["fit_order"])
    assert 3 not in sp["fit_order"] and 4 not in sp["fit_order"]
    assert sp["amounts"]["60"]["episodes"] == sp["fit_order"][:2]
    assert sp["amounts"]["primary"]["episodes"] == sp["fit_order"][:15]  # 15 x 40 s = 600 s
    assert sp == rules.split("ns/data", rec)  # fixed seed


def test_boot_ratio_identity_and_order():
    g = [{"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]}, {"a": [4.0, 4.0], "b": [4.0, 4.0]}]
    pt, lo, hi = scoring.boot_ratio(g, "a", "b", n=200)
    assert pt == 1.0 and lo == 1.0 and hi == 1.0
    g = [{"a": [0.25, 0.5], "b": [1.0, 2.0]}]
    pt, lo, hi = scoring.boot_ratio(g, "a", "b", n=200)
    assert abs(pt - 0.5) < 1e-12 and hi < 1


def test_lead_trim():
    s = np.zeros((60, 5))
    assert rules.lead_trim(s, FPS) == 0
    s[0, 1] = -100.0  # stale first reading, jump into frame 1
    s[2:, 3] = 30.0  # and a second one (frame 1 -> 2) inside 0.5 s: the episode starts at frame 2
    assert rules.lead_trim(s, FPS) == 2
    assert not rules.frame_jump(s[2:], FPS)
    s[40:, 2] = 50.0  # a jump after the window is kept for rule 4
    assert rules.lead_trim(s, FPS) == 2 and rules.frame_jump(s[2:], FPS)
    fr = (np.arange(60.0), s, s, np.arange(60))
    assert all(len(x) == 58 for x in episodes.trimmed(fr, 2))
