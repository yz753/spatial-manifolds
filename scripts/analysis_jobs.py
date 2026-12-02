"""Study cohorts and workload definitions, independent of the cluster scheduler."""

from dataclasses import dataclass
from pathlib import Path
import pandas as pd
from spatial_manifolds.common.config import file_path

ALL_SESSIONS = {
    20: [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
    21: [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
    22: [33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46],
    25: [16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
    26: [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
    27: [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
    28: [16, 17, 18, 19, 20, 21, 22, 23, 24],
    29: [16, 17, 18, 19, 20, 21, 22, 23, 25],
}

MULTISHANK_SESSIONS = {
    20: [14, 15, 16, 17, 18, 19],
    21: [15, 16, 17, 18, 22, 25, 26],
    22: [37, 38, 39, 40, 41, 42, 43, 44],
    25: [16, 17, 18, 25, 26],
    26: [13, 15, 16, 19, 20, 21, 22],
    27: [16, 17, 18, 19, 23, 24, 26],
    28: [16, 17, 18, 23],
    29: [16, 17, 18, 20, 23, 25],
}

BORDER_SESSIONS = {
    20: [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
    21: [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
    22: [33, 34, 35, 36, 37, 38, 39, 40, 41],
    25: [16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
    26: [11, 12, 13, 14, 15, 16, 17, 18, 19],
    27: [16, 17, 18, 19, 20, 21, 22, 23, 24, 26],
    28: [16, 17, 18, 19, 20, 21, 22, 23, 25],
    29: [16, 17, 18, 19, 20, 21, 22, 23, 25],
}

# Original master-launcher settings, distinct from the broader validation sweep.
HISTORY_MS = 100
N_FILTERS = 5
MAX_CELLS = 10

# assay: (program, cohort, batch size, session argument)
ASSAYS = {
    "encoding_cell_number_vr": ("cell_number_vr", ALL_SESSIONS, 50, None),
    "encoding_cell_number_open_field": ("cell_number_open_field", ALL_SESSIONS, 50, None),
    "encoding_medial_lateral_non_grid_vr": ("medial_lateral_non_grid_vr", MULTISHANK_SESSIONS, 30, None),
    "encoding_medial_lateral_non_grid_open_field": (
        "medial_lateral_non_grid_open_field",
        MULTISHANK_SESSIONS,
        30,
        None,
    ),
    "encoding_pairwise_vr": ("pairwise", ALL_SESSIONS, 5, "VR"),
    "encoding_pairwise_open_field": ("pairwise", ALL_SESSIONS, 5, "OF1"),
}
ANALYSES = (
    "classify_encoding_cells",
    "encoding_all_assays",
    "shifted_border_scores",
    "encoding_parameter_validation",
    *ASSAYS,
)


@dataclass(frozen=True)
class Job:
    assay: str
    name: str
    module: str | None
    args: tuple[str, ...]
    memory_gb: int = 19  # per slot, not total job memory
    wall_time: str = "47:59:59"
    cores: int = 16

    @property
    def directory(self):
        topic, assay = (
            ("classification", "encoding")
            if self.assay == "classify_encoding_cells"
            else (("grid", "border") if self.assay == "shifted_border_scores" else ("encoding", self.assay))
        )
        return Path(file_path("batch_directory", topic=topic, assay=assay, job_name=self.name))


def sessions(cohort, mouse=None, day=None):
    return [
        (m, d)
        for m, days in cohort.items()
        for d in days
        if (mouse is None or m == mouse) and (day is None or d == day)
    ]


def classification_directory(root, mouse, day):
    return (
        root / Job("classify_encoding_cells", f"classify_encoding_cells_M{mouse}D{day}", None, ()).directory
    )


def make_jobs(analysis, persistent, scratch, mouse=None, day=None):
    """Expand the original cohorts; require newly computed classifications for batching."""
    jobs = []
    if analysis == "classify_encoding_cells":
        cohort = {m: sorted(set(ALL_SESSIONS[m]) | set(MULTISHANK_SESSIONS[m])) for m in ALL_SESSIONS}
        for m, d in sessions(cohort, mouse, day):
            jobs.append(
                Job(
                    "classify_encoding_cells",
                    f"classify_encoding_cells_M{m}D{d}",
                    "scripts.encoding.classify_cells",
                    ("--mouse", str(m), "--day", str(d)),
                )
            )
        return jobs

    selected = (
        ASSAYS
        if analysis in ("encoding_all_assays",)
        else {analysis: ASSAYS[analysis]}
        if analysis in ASSAYS
        else {}
    )
    for assay, (program, cohort, batch_size, session) in selected.items():
        for m, d in sessions(cohort, mouse, day):
            tables = [
                Path(
                    file_path(
                        "encoding_classification", root=classification_directory(root, m, d), mouse=m, day=d
                    )
                )
                for root in (persistent, scratch)
            ]
            table = next(
                (p for p in tables if p.exists() and (p.parent / file_path("batch_complete")).exists()), None
            )
            if table is None:
                raise FileNotFoundError(
                    f"Missing completed classification for M{m} D{d}. Run and collect --analysis classify_encoding_cells first."
                )
            ids = pd.read_csv(table).cluster_id
            if ids.empty or ids.duplicated().any():
                raise ValueError(f"Invalid target cell ordering: {table}")
            for start in range(0, len(ids), batch_size):
                end = min(start + batch_size, len(ids))
                args = (
                    "--mouse",
                    str(m),
                    "--day",
                    str(d),
                    "--cell_start",
                    str(start),
                    "--cell_end",
                    str(end),
                    "--history_length",
                    str(HISTORY_MS),
                    "--nfilters",
                    str(N_FILTERS),
                )
                args += ("--session_type", session) if session else ("--max_cells", str(MAX_CELLS))
                jobs.append(
                    Job(assay, f"{assay}_M{m}D{d}_{start}_{end}", "scripts.encoding." + program, args)
                )
    if (
        analysis in ("encoding_all_assays", "encoding_parameter_validation")
        and (mouse in (None, 29))
        and (day in (None, 23))
    ):
        for session in ("VR", "OF1"):
            jobs.append(
                Job(
                    "encoding_parameter_validation",
                    f"encoding_parameter_validation_M29D23_{session}",
                    "scripts.encoding.parameter_validation",
                    ("--mouse", "29", "--day", "23", "--session_type", session),
                )
            )
    if analysis in ("shifted_border_scores",):
        for m, d in sessions(BORDER_SESSIONS, mouse, day):
            for session in ("OF1", "OF2"):
                jobs.append(
                    Job(
                        "shifted_border_scores",
                        f"shifted_border_scores_M{m}D{d}_{session}",
                        "scripts.grid.compute_shifted_border_scores",
                        (
                            "--mouse",
                            str(m),
                            "--day",
                            str(d),
                            "--session",
                            session,
                        ),
                        16,
                        "23:59:59",
                    )
                )
    return jobs


from spatial_manifolds.common.config import configuration

CATALOGUE = configuration("analysis_steps.toml")
PAPER_STEPS = [(step["name"], step["script"], step["args"]) for step in CATALOGUE["steps"]]
ADDITIONAL_STEPS = [(step["name"], step["script"], step["args"]) for step in CATALOGUE["additional_steps"]]
STEPS = PAPER_STEPS + ADDITIONAL_STEPS


# These programs explicitly support disjoint workers. Others remain single jobs.
WORKER_STEPS = {
    "classify_cell_types",
    "anchoring_labels",
    "extract_waveforms",
    "monosynaptic_connections",
    "encoding_open_field_tuning",
    "neighbour_trial_labels",
}


def step_arguments(name, worker=0, workers=1):
    if workers < 1 or not 0 <= worker < workers:
        raise ValueError("Require 0 <= worker < workers.")
    defaults = {n: args for n, _, args in STEPS}
    if name == "classify_cell_types":
        return ["--worker", str(worker), "--workers", str(workers)]
    if name == "merge_anchoring_labels":
        return ["--workers", str(workers)]
    if name in WORKER_STEPS:
        return (["batch"] if name == "monosynaptic_connections" else []) + [str(worker), str(workers)]
    if worker != 0 or workers != 1:
        raise ValueError(f"{name} does not implement worker splitting.")
    return defaults[name]


def single_batch(
    analysis,
    mouse,
    day,
    cell_start=None,
    cell_end=None,
    session=None,
    history=HISTORY_MS,
    nfilters=N_FILTERS,
    max_cells=MAX_CELLS,
):
    """An explicit workload usable on any machine, without the paper cohort restriction."""
    if mouse is None or day is None:
        raise ValueError("This analysis requires --mouse and --day.")
    common = ("--mouse", str(mouse), "--day", str(day))
    if analysis in ASSAYS:
        program, _, _, environment = ASSAYS[analysis]
        if cell_start is None or cell_end is None or not 0 <= cell_start < cell_end:
            raise ValueError("Supply a nonempty --cell-start / --cell-end range.")
        args = common + (
            "--cell_start",
            str(cell_start),
            "--cell_end",
            str(cell_end),
            "--history_length",
            str(history),
            "--nfilters",
            str(nfilters),
        )
        args += ("--session_type", environment) if environment else ("--max_cells", str(max_cells))
        return Job(
            analysis,
            f"{analysis}_M{mouse}D{day}_{cell_start}_{cell_end}",
            "scripts.encoding." + program,
            args,
        )
    if analysis == "classify_encoding_cells":
        return Job(
            analysis, f"classify_encoding_cells_M{mouse}D{day}", "scripts.encoding.classify_cells", common
        )
    if session not in (("OF1", "OF2") if analysis == "shifted_border_scores" else ("VR", "OF1")):
        raise ValueError("Supply --session (OF1/OF2 for border; VR/OF1 for validation).")
    if analysis == "shifted_border_scores":
        return Job(
            analysis,
            f"shifted_border_scores_M{mouse}D{day}_{session}",
            "scripts.grid.compute_shifted_border_scores",
            common + ("--session", session),
            16,
            "23:59:59",
        )
    if analysis == "encoding_parameter_validation":
        return Job(
            analysis,
            f"encoding_parameter_validation_M{mouse}D{day}_{session}",
            "scripts.encoding.parameter_validation",
            common + ("--session_type", session),
        )
    raise ValueError(f"Unknown batch analysis: {analysis}")


def command_arguments(job):
    """The scheduler invokes the same public command used outside Edinburgh."""
    args = ["--analysis", job.assay]
    for arg in job.args:
        args.append(arg.replace("_", "-") if arg.startswith("--") else arg)
    return args
