"""Stage authored illustrations and manuscript text, never analysis results."""
import shutil
from spatial_manifolds.common import paths
from spatial_manifolds.common.config import file_path


def stage_assets():
    paths.WORK_ROOT.mkdir(parents=True, exist_ok=True)
    for source in (paths.REPO_ROOT / "paper/assets").iterdir():
        if source.is_file():
            shutil.copy2(source, paths.WORK_ROOT / source.name)


def stage_manuscript_sources():
    stage_assets()
    for source, destination in (
        (file_path("main_md"), file_path("manuscript_md_2")),
        (file_path("methods_md"), file_path("paper_md_2")),
        (file_path("supplement_md"), file_path("extra_md")),
    ):
        shutil.copy2(paths.REPO_ROOT / "paper/manuscript" / source, paths.WORK_ROOT / destination)
