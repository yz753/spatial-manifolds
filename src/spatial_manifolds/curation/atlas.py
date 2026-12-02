"""Point a brainrender subprocess at one existing, explicitly selected atlas."""
from configparser import ConfigParser
from contextlib import contextmanager
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory


@contextmanager
def brainrender_atlas(atlas_path):
    """Yield (atlas name, subprocess environment) without changing user settings.

    brainrender 2.1.17 accepts an atlas name but no directory. BrainGlobe 2.2.1
    supports BRAINGLOBE_CONFIG_DIR. A temporary link makes only the selected
    version visible, even when other versions exist beside it. No data is copied.
    Keep the standard <atlas_name>_v<major>.<minor> folder name.
    """
    atlas_path = Path(atlas_path).expanduser().resolve(strict=True)
    if not atlas_path.is_dir():
        raise NotADirectoryError(atlas_path)
    match = re.fullmatch(r"(.+)_v\d+\.\d+", atlas_path.name)
    if match is None:
        raise ValueError(
            f"Keep the atlas's versioned folder name, e.g. allen_mouse_10um_v1.2: {atlas_path}"
        )
    with TemporaryDirectory(prefix="spatial-brainrender-") as folder:
        root = Path(folder)
        (root / atlas_path.name).symlink_to(atlas_path, target_is_directory=True)
        config = ConfigParser()
        config["default_dirs"] = {
            "brainglobe_dir": str(root),
            "interm_download_dir": str(root),
        }
        # This filename and environment variable are BrainGlobe's public API.
        with (root / "bg_config.conf").open("w") as stream:
            config.write(stream)
        yield match[1], dict(os.environ, BRAINGLOBE_CONFIG_DIR=str(root))
