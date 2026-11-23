"""The arm models: the fit's parameters, the MJCF written from them, stock Menagerie, and tip kinematics.

Per arm joint the fitted model is a MuJoCo `pid` actuator plus joint terms:
    torque = clip(kp * (goal_slewed - q), +-forcerange) - damping * qdot, with joint frictionloss and armature;
goal_slewed is the goal rate-limited at slewmax (kept in data.act)."""
import copy
import json
import re
import shutil
from importlib import resources
from pathlib import Path

import mujoco
import numpy as np

from . import menagerie

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM = JOINTS[:5]
FREE = ("kp", "slewmax", "forcerange", "damping", "frictionloss", "armature")
LOG_LO, LOG_HI = np.log(0.1), np.log(10.0)  # fit bounds: generic / 10 .. 10 x generic
SCENE_HEAD = '<mujoco model="so101_twin scene">\n  <include file="so101_twin.xml"/>\n'


# ------------------------------------------------------------------------------------------------ parameters
def generic():
    """The generic set (pid5): one value per parameter for all five arm joints, plus timestep and noslip."""
    return json.loads(resources.files("so101_arm_twin").joinpath("data/pid5.json").read_text())


def generic_loao():
    """The exploratory leave-one-arm-out generic sets, keyed by the arm that was left out."""
    return json.loads(resources.files("so101_arm_twin").joinpath("data/generic_loao.json").read_text())


def names():
    return [f"{j}.{k}" for j in ARM for k in FREE]


def per_joint(x):
    """x (30 log factors on the generic values, joint-major) -> {joint: {parameter: value}}."""
    base = generic()["values"]
    x = np.asarray(x, float).ravel()
    return {j: {k: float(base[k] * np.exp(x[i * len(FREE) + n])) for n, k in enumerate(FREE)} for i, j in enumerate(ARM)}


def bounds():
    n = len(FREE) * len(ARM)
    return np.full(n, LOG_LO), np.full(n, LOG_HI)


def apply(m, P):
    """A copy of compiled model `m` (built by `build`) with the per-joint values P written in, and the derived
    constants recomputed (armature enters dof_invweight0, which scales the friction constraint)."""
    m = copy.copy(m)
    for j in ARM:
        a, dof = m.actuator(j).id, m.joint(j).dofadr[0]
        p = P[j]
        m.actuator_biasprm[a, 1] = -p["kp"]
        m.actuator_dynprm[a, 1] = p["slewmax"]
        m.actuator_forcerange[a] = (-p["forcerange"], p["forcerange"])
        m.dof_damping[dof] = p["damping"]
        m.dof_frictionloss[dof] = p["frictionloss"]
        m.dof_armature[dof] = p["armature"]
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


# ------------------------------------------------------------------------------------------------ MJCF
def f(x):
    return f"{x:.15g}"


def to_mjcf(P, menagerie_xml):
    """Menagerie's so101.xml text with one default class per arm joint holding its values. Every edit is asserted
    to hit exactly once."""
    g = generic()
    s = menagerie_xml

    def sub(pattern, replacement):
        nonlocal s
        s, n = re.subn(pattern, replacement, s)
        assert n == 1, (pattern, n)

    head = ("<!-- SO-101 with STS3215 servo values per arm joint (needs MuJoCo's pid actuator; written and checked "
            f"with 3.17.0). Modified from MuJoCo Menagerie robotstudio_so101/so101.xml (commit {menagerie.COMMIT[:7]}, Apache-2.0, "
            "see LICENSE): wrist-camera mount removed, noslip_iterations added to the option line, one default class "
            "per arm joint (joint + pid) and the five arm actuators changed; bodies, meshes and inertias unchanged. "
            "Written by so101-arm-twin. Values: README.md. -->\n")
    sub(r'<mujoco model="so101">', head + '<mujoco model="so101_twin">')
    sub(r'(?s)\n *<!-- Camera mount -->\n *<body name="camera_mount">.*?</body>', "")
    sub(rf'\n *<mesh file="{re.escape(menagerie.CAMERA_MESH)}"/>', "")
    sub(r'timestep="0\.005"', f'timestep="{f(g["timestep"])}" noslip_iterations="{g["noslip_iterations"]}"')
    classes = ""
    for j in ARM:
        p = P[j]
        classes += (f'\n    <default class="sts3215_fit_{j}">\n      <joint damping="{f(p["damping"])}" '
                    f'frictionloss="{f(p["frictionloss"])}" armature="{f(p["armature"])}"/>\n      <pid input="pos" '
                    f'kp="{f(p["kp"])}" slewmax="{f(p["slewmax"])}" forcerange="{f(-p["forcerange"])} '
                    f'{f(p["forcerange"])}"/>\n    </default>')
    sub(r'(\n    <default class="backlash">)', classes + r"\1")
    for j in ARM:
        sub(rf'(name="{j}" type="hinge" range="[^"]+") class="sts3215"', rf'\1 class="sts3215_fit_{j}"')
        sub(rf'<position class="sts3215" name="{j}" joint="{j}" (ctrlrange="[^"]+")/>',
            rf'<pid class="sts3215_fit_{j}" name="{j}" joint="{j}" \1/>')
    return s


def build(P, out, source=None):
    """Write a ready-to-load model folder: so101_twin.xml, scene.xml (arm + floor), assets/, values.json, README.md
    and Menagerie's LICENSE. `out` is replaced if it exists."""
    src, out = menagerie.folder(), Path(out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src / "assets", out / "assets", ignore=shutil.ignore_patterns(menagerie.CAMERA_MESH))
    shutil.copy(src / "LICENSE", out / "LICENSE")
    (out / "so101_twin.xml").write_text(to_mjcf(P, (src / "so101.xml").read_text()))
    scene = (src / "scene.xml").read_text()
    assert scene.startswith('<mujoco model="scene">\n  <include file="so101.xml"/>\n')
    (out / "scene.xml").write_text(SCENE_HEAD + scene.split("\n", 2)[2])
    rows = "\n".join(f"| {j} | " + " | ".join(f(P[j][k]) for k in FREE) + " |" for j in ARM)
    (out / "README.md").write_text(
        "# SO-101 model with per-joint servo values\n\n"
        "Open `scene.xml` or `so101_twin.xml` in MuJoCo (written and checked with 3.17.0). Drive it with "
        "`ctrl` = joint goal [rad].\n\n"
        "Per arm joint: `torque = clip(kp * (ctrl_slewed - q), +-forcerange) - damping * qdot`, plus joint "
        "frictionloss and armature. `ctrl_slewed` is the goal rate-limited at slewmax. It lives in `data.act` and "
        "starts at 0 after a reset: set it to `qpos` when you start away from 0.\n\n"
        f"| joint | {' | '.join(FREE)} |\n|---|{'---|' * len(FREE)}\n{rows}\n\n"
        "Bodies and meshes: MuJoCo Menagerie robotstudio_so101 (Apache-2.0, LICENSE copied unchanged). Changes: "
        "wrist-camera mount removed, servo model as above.\n")
    (out / "values.json").write_text(json.dumps({"per_joint": P, "source": source}, indent=1))
    return out


# ------------------------------------------------------------------------------------------------ models
def scene_spec():
    """Menagerie's scene (arm + floor) as an MjSpec, without the wrist-camera mount, floor contacts off.
    Table height is unknown for public data and real arms often rest below Menagerie's floor plane, so no replay
    uses floor contacts."""
    spec = mujoco.MjSpec.from_file(str(menagerie.folder() / "scene.xml"))
    spec.delete(spec.body("camera_mount"))
    _floor_off(spec)
    return spec


def _floor_off(spec):
    floor = spec.geom("floor")
    floor.contype, floor.conaffinity = 0, 0


def _add_payload(spec, mass, com):
    """A point payload (small sphere) in the gripper body."""
    body = spec.body("gripper").add_body(name="payload", pos=list(com))
    if mass > 0:
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], mass=mass, contype=0, conaffinity=0)


_STOCK = {}


def stock_model(mass, com):
    """Stock Menagerie as shipped (position actuators, its own timestep and solver) plus the payload."""
    key = (mass, tuple(com))
    if key not in _STOCK:
        spec = scene_spec()
        _add_payload(spec, mass, com)
        _STOCK[key] = spec.compile()
    return _STOCK[key]


def native_model(xml, mass, com):
    """The scene file at `xml` (written by `build`) plus the payload, floor contacts off."""
    spec = mujoco.MjSpec.from_file(str(xml))
    _add_payload(spec, mass, com)
    _floor_off(spec)
    return spec.compile()


# ------------------------------------------------------------------------------------------------ kinematics
_FK = {}


def tip(q):
    """Gripper tip position [m] per row of arm angles q (n, 5): Menagerie's `gripperframe` site."""
    if "m" not in _FK:
        m = scene_spec().compile()
        _FK["m"], _FK["d"] = m, mujoco.MjData(m)
        _FK["qadr"] = [m.joint(j).qposadr[0] for j in ARM]
        _FK["site"] = m.site("gripperframe").id
    m, d = _FK["m"], _FK["d"]
    out = np.empty((len(q), 3))
    for k, row in enumerate(q):
        d.qpos[_FK["qadr"]] = row
        mujoco.mj_kinematics(m, d)
        out[k] = d.site_xpos[_FK["site"]]
    return out
