"""Load archived inputs from a recorded upstream revision and stage figure assets."""

from pathlib import Path, PurePosixPath
import shutil
import tarfile
from urllib.request import urlopen

from spatial_manifolds.common import paths

UPSTREAM = "https://github.com/yz753/spatial-manifolds"
REVISION = "7dac0e2807cd44f126b13fb272136fce5516e4c6"
PAPER_FOLDER = PurePosixPath("scripts/figures/AnchorDynamics2026")
DATA_SUFFIXES = {".csv", ".npz", ".npy", ".parquet", ".pkl", ".json", ".png"}
FIGURE_SUFFIXES = {".pdf", ".png", ".svg", ".csv", ".npz", ".npy"}


def reference_destination(relative):
    """Map upstream data/figure files to the local archive; ignore source code."""
    relative = PurePosixPath(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid archive path: {relative}")
    if relative.parts and relative.parts[0] == "data" and relative.suffix in DATA_SUFFIXES:
        return Path("analysis", *relative.parts[1:])
    if relative.is_relative_to(PAPER_FOLDER) and relative.suffix in FIGURE_SUFFIXES:
        suffix = relative.relative_to(PAPER_FOLDER)
        folder = "figures" if suffix.suffix == ".pdf" else "figure_inputs"
        return Path(folder, *suffix.parts)
    return None


def import_reference(source=None):
    """Copy a local checkout, or download the recorded revision; never execute it."""

    def copy(relative, stream):
        destination = reference_destination(relative)
        if destination is None:
            return
        target = paths.REFERENCE_ROOT / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".partial")
        try:
            with temporary.open("wb") as out:
                shutil.copyfileobj(stream, out)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

    if source is not None:
        source = Path(source).resolve()
        for folder in (source / "data", source / str(PAPER_FOLDER)):
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing upstream input folder: {folder}")
        for folder in (source / "data", source / str(PAPER_FOLDER)):
            for file in folder.rglob("*"):
                if (
                    file.is_file()
                    and not file.is_symlink()
                    and reference_destination(file.relative_to(source))
                ):
                    with file.open("rb") as stream:
                        copy(file.relative_to(source), stream)
        origin = f"Local copy: {source} (contents used as supplied)"
    else:
        url = f"https://codeload.github.com/yz753/spatial-manifolds/tar.gz/{REVISION}"
        with urlopen(url, timeout=120) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                relative = PurePosixPath(*PurePosixPath(member.name).parts[1:])
                if member.isfile() and reference_destination(relative):
                    with archive.extractfile(member) as stream:
                        copy(relative, stream)
        origin = f"{UPSTREAM}/tree/{REVISION}"
    paths.REFERENCE_ROOT.mkdir(parents=True, exist_ok=True)
    (paths.REFERENCE_ROOT / "source.txt").write_text(origin + "\n")


def stage_assets():
    """Supply archived drawing inputs without overwriting newly generated ones."""
    paths.WORK_ROOT.mkdir(parents=True, exist_ok=True)
    for folder in ("figure_inputs", "figures"):
        root = paths.REFERENCE_ROOT / folder
        for source in root.rglob("*"):
            if source.is_file():
                destination = paths.WORK_ROOT / source.relative_to(root)
                if not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
    for source in (paths.REPO_ROOT / "paper/assets").iterdir():
        if source.is_file():
            shutil.copy2(source, paths.WORK_ROOT / source.name)


def prepare():
    """Copy archived analyses into an empty working directory, explicitly once."""
    source = paths.REFERENCE_ROOT / "analysis"
    if not source.is_dir():
        raise FileNotFoundError(
            "No archived analysis inputs. Use prepare_data.py --source PATH or --download."
        )
    if paths.DATA_ROOT.exists() and any(paths.DATA_ROOT.iterdir()):
        raise RuntimeError(
            "Analysis directory is not empty. It is ready to use; choose another --run to prepare a new copy."
        )
    shutil.copytree(source, paths.DATA_ROOT, dirs_exist_ok=True)
    stage_assets()
    origin = paths.REFERENCE_ROOT / "source.txt"
    description = origin.read_text() if origin.exists() else f"{UPSTREAM}/tree/{REVISION}\n"
    (paths.RUN_ROOT / "input_source.txt").write_text("reference\n" + description)


def figure_reference(spec):
    """Use an archived PDF, or wrap the PNG-only E1 source in a PDF."""
    source = paths.REFERENCE_ROOT / spec.get("reference_file", "figures/" + spec["output"])
    if not source.is_file():
        raise FileNotFoundError(f"Missing archived figure: {source}")
    if source.suffix.lower() == ".pdf":
        return source
    import pymupdf

    target = paths.WORK_ROOT / "reference_pdf" / Path(spec["output"]).name
    target.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as document:
        width, height = spec["reference_page_size_points"]
        page = document.new_page(width=width, height=height)
        page.insert_image(page.rect, filename=str(source))
        document.save(target, deflate=True)
    return target


def stage_manuscript_sources():
    stage_assets()
    for source, destination in (
        ("main.md", "MANUSCRIPT.md"),
        ("methods.md", "PAPER.md"),
        ("supplement.md", "EXTRA.md"),
    ):
        shutil.copy2(paths.REPO_ROOT / "paper/manuscript" / source, paths.WORK_ROOT / destination)
