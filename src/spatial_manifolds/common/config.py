"""Load file templates and command definitions without accessing recordings."""
from functools import lru_cache
import tomllib
from pathlib import Path

CONFIG_ROOT = Path(__file__).resolve().parents[3] / "configs"


@lru_cache(maxsize=None)
def configuration(filename):
    """Read a named configuration file from configs/."""
    with (CONFIG_ROOT / filename).open("rb") as stream:
        return tomllib.load(stream)


def file_path(name, **values):
    """Read a filename/template without accessing recordings."""
    template = configuration("files.toml")["files"][name]
    return template.format(**values) if values else template
