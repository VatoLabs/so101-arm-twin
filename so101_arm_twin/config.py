"""Run settings shared by the modules. The command line sets them once at start."""
from pathlib import Path

DEFAULT_CACHE = Path("~/.cache/so101-arm-twin")

cache = DEFAULT_CACHE.expanduser()  # downloaded datasets (<namespace>__<name>/) and the Menagerie model (_menagerie/)
menagerie = None  # folder holding Menagerie's so101.xml, scene.xml, LICENSE and assets/ (set by menagerie.use)
threads = 8  # rollout threads and worker processes
offline = False  # True: read only files already in the cache, never call the Hub
