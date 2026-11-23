"""The MuJoCo Menagerie SO-101 model (robotstudio_so101, Apache-2.0). It is not shipped with this package:
`use()` points at a local copy or downloads the pinned commit into the cache."""
import re
import urllib.request
from pathlib import Path

from . import config

COMMIT = "f3b6013629c7b94f8ee93fd977b161fa8350f9bc"  # the commit every published number was computed with
URL = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{commit}/robotstudio_so101/{name}"
CAMERA_MESH = "wrist_roll_follower_so101_camera_mount.stl"


def _get(name, dest):
    target = dest / name
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    urllib.request.urlretrieve(URL.format(commit=COMMIT, name=name), tmp)
    tmp.replace(target)


def fetch(dest):
    """Download so101.xml, scene.xml, LICENSE and the meshes so101.xml names into `dest` (files present are kept)."""
    dest = Path(dest)
    for name in ("LICENSE", "so101.xml", "scene.xml"):
        _get(name, dest)
    for mesh in re.findall(r'<mesh[^>]*\bfile="([^"]+)"', (dest / "so101.xml").read_text()):
        _get(f"assets/{mesh}", dest)
    return dest


def use(path=None):
    """Set the model folder: `path` if given, else the cached copy (downloaded on first use)."""
    if path is not None:
        folder = Path(path).expanduser()
        if not (folder / "so101.xml").exists():
            raise FileNotFoundError(f"no so101.xml in {folder}")
    else:
        folder = config.cache / "_menagerie" / "robotstudio_so101"
        if config.offline and not (folder / "so101.xml").exists():
            raise FileNotFoundError(f"offline and no Menagerie model in {folder}; pass --menagerie")
        if not config.offline:
            fetch(folder)
    config.menagerie = folder
    return folder


def folder():
    if config.menagerie is None:
        use()
    return config.menagerie
