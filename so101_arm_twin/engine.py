"""Replays: a model follows the logged goal stream from rest at the logged start pose.

Convention: goal row k drives the simulation over (t_{k-1}, t_k]. Each replay starts at rest at pose q0 with the
gripper at 0, runs at the model's own timestep, and returns the joint angles interpolated at the row times."""
import mujoco
import numpy as np
from mujoco import rollout

from . import config, model

JOINTS = model.JOINTS


def goal_index(t_rel, times):
    """The row whose goal drives a step that starts at each of `times`."""
    return np.minimum(np.searchsorted(t_rel, np.asarray(times) + 1e-9, side="right"), len(t_rel) - 1)


def replay_rows(m, t_rel, goal, q0):
    """One replay with mj_step. Angles (rows, 5) at the row times t_rel (from 0), goals (rows, 5), start pose (5,)."""
    d = mujoco.MjData(m)
    qadr = [m.joint(j).qposadr[0] for j in JOINTS]
    act = [m.actuator(j).id for j in JOINTS]
    d.qpos[qadr] = np.r_[q0, 0.0]
    d.ctrl[act] = np.r_[goal[0], 0.0]
    for k, a in enumerate(act[:5]):  # pid actuators: the slewed goal state starts at the start pose
        if m.actuator_actnum[a]:
            assert m.actuator_actnum[a] == 1
            d.act[m.actuator_actadr[a]] = q0[k]
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    n = int(np.ceil(t_rel[-1] / dt - 1e-9)) + 1
    ts, qs = np.empty(n + 1), np.empty((n + 1, 5))
    ts[0], qs[0] = d.time, d.qpos[qadr[:5]]
    for s in range(n):
        d.ctrl[act[:5]] = goal[goal_index(t_rel, d.time)]
        mujoco.mj_step(m, d)
        ts[s + 1], qs[s + 1] = d.time, d.qpos[qadr[:5]]
    if not np.all(np.isfinite(qs)):
        raise RuntimeError("non-finite state")
    return np.stack([np.interp(t_rel, ts, qs[:, k]) for k in range(5)], 1)


class Engine:
    """Many parameter sets on many segments with mujoco.rollout (threads), same convention as replay_rows.
    A segment is a dict with t, goal, q0, mass, com (see episodes.segment)."""

    def __init__(self, segs, folder, nthread=None):
        self.segs, self.nthread = segs, nthread or config.threads
        self.base = {}  # one compiled model per payload
        for s in segs:
            k = (s["mass"], tuple(s["com"]))
            if k not in self.base:
                self.base[k] = model.native_model(folder / "scene.xml", s["mass"], s["com"])
        m = next(iter(self.base.values()))
        self.dt = m.opt.timestep
        self.qadr = [m.joint(j).qposadr[0] for j in JOINTS]
        self.act = [m.actuator(j).id for j in JOINTS]
        self.spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.prep = []  # per segment: step count, time before each step, ctrl per step
        for s in segs:
            n = int(np.ceil(s["t"][-1] / self.dt - 1e-9)) + 1
            times = np.r_[0.0, np.cumsum(np.full(n, self.dt))]
            ctrl = np.zeros((n, m.nu))
            ctrl[:, self.act[:5]] = s["goal"][goal_index(s["t"], times[:n])]
            self.prep.append((n, times, ctrl))

    def _init(self, m, s):
        d = mujoco.MjData(m)
        d.qpos[self.qadr] = np.r_[s["q0"], 0.0]
        d.ctrl[self.act] = np.r_[s["goal"][0], 0.0]
        for k, a in enumerate(self.act[:5]):
            d.act[m.actuator_actadr[a]] = s["q0"][k]
        mujoco.mj_forward(m, d)
        state = np.empty(mujoco.mj_stateSize(m, self.spec))
        mujoco.mj_getState(m, d, state, self.spec)
        return state, d.qacc_warmstart.copy()

    def run(self, Ps, batch=96):
        """Ps: list of per-joint parameter dicts -> out[p][s] = angles (rows, 5)."""
        tasks = sorted([(pi, si) for pi in range(len(Ps)) for si in range(len(self.segs))],
                       key=lambda x: (self.segs[x[1]]["mass"], -self.prep[x[1]][0]))
        models = {(pi, k): model.apply(mb, P) for pi, P in enumerate(Ps) for k, mb in self.base.items()}
        out = [[None] * len(self.segs) for _ in Ps]
        groups = {}
        for pi, si in tasks:
            s = self.segs[si]
            groups.setdefault((s["mass"], tuple(s["com"])), []).append((pi, si))
        for k, group in groups.items():
            datas = [mujoco.MjData(self.base[k]) for _ in range(self.nthread)]
            for b0 in range(0, len(group), batch):
                bt = group[b0:b0 + batch]
                nmax = max(self.prep[si][0] for _, si in bt)
                ms, st0, ws, ctl = [], [], [], np.zeros((len(bt), nmax, self.base[k].nu))
                for r, (pi, si) in enumerate(bt):
                    m = models[(pi, k)]
                    state, warm = self._init(m, self.segs[si])
                    ms.append(m)
                    st0.append(state)
                    ws.append(warm)
                    n, _, ctrl = self.prep[si]
                    ctl[r, :n] = ctrl
                    ctl[r, n:] = ctrl[-1]
                state, _ = rollout.rollout(ms, datas, np.array(st0), ctl, initial_warmstart=np.array(ws), nstep=nmax)
                for r, (pi, si) in enumerate(bt):
                    n, times, _ = self.prep[si]
                    s = self.segs[si]
                    qs = np.vstack([np.asarray(s["q0"])[None], state[r, :n][:, [1 + a for a in self.qadr[:5]]]])
                    if not np.all(np.isfinite(qs)):
                        out[pi][si] = np.full((len(s["t"]), 5), np.nan)
                    else:
                        out[pi][si] = np.stack([np.interp(s["t"], times, qs[:, j]) for j in range(5)], 1)
                del state
        return out


def residual(segs, sims):
    """Fit objective: (sim - logged) joint angles [rad] on moving rows / sqrt(count), then on still rows /
    sqrt(count). Non-finite entries count as 1 rad."""
    em = np.concatenate([(q - s["target"])[s["moving"]].ravel() for s, q in zip(segs, sims)])
    es = np.concatenate([(q - s["target"])[s["still"]].ravel() for s, q in zip(segs, sims)])
    r = np.r_[em / np.sqrt(em.size), es / np.sqrt(es.size)]
    return np.where(np.isfinite(r), r, 1.0)
