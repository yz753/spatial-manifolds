#!/usr/bin/env python3
"""Calculate saved comparisons before drawing figures."""

import argparse
import json
from _bootstrap import add_options, configure
from _execution import execute_script
from generate_figures import select_figures
from spatial_manifolds.common.config import file_path

# name: (program, arguments, numerical output files under results/stats/)
JOBS = {
    "figure1_panels": (
        "scripts/stats/behaviour.py",
        ["--analysis", "figure1_panels"],
        ["figure1_panels.json"],
    ),
    "fig1_supp_neighbour_bars": (
        "scripts/stats/behaviour.py",
        ["--analysis", "fig1_supp_neighbour_bars"],
        ["fig1_supp_neighbour_bars.json"],
    ),
    "fig1_supp_neighbour_test": (
        "scripts/stats/behaviour.py",
        ["--analysis", "fig1_supp_neighbour_test"],
        ["fig1_supp_neighbour_test.json"],
    ),
    "fig1_supp_population_state": (
        "scripts/stats/behaviour.py",
        ["--analysis", "fig1_supp_population_state"],
        ["fig1_supp_population_state.json"],
    ),
    "fig1_supp_regions": (
        "scripts/stats/behaviour.py",
        ["--analysis", "fig1_supp_regions"],
        ["fig1_supp_regions.json"],
    ),
    "fig1_supp_nonmec": (
        "scripts/stats/behaviour.py",
        ["--analysis", "fig1_supp_nonmec"],
        ["fig1_supp_nonmec.json"],
    ),
    "regional_dimensionality": (
        "scripts/stats/behaviour.py",
        ["--analysis", "regional_dimensionality"],
        ["regional_dimensionality.json"],
    ),
    "fig1_supp_classifier": (
        "scripts/stats/behaviour.py",
        ["--analysis", "fig1_supp_classifier"],
        ["fig1_supp_classifier.json"],
    ),
    "graphical_abstract": (
        "scripts/stats/behaviour.py",
        ["--analysis", "graphical_abstract"],
        ["graphical_abstract.json"],
    ),
    "fig6_cross_region": (
        "scripts/stats/behaviour.py",
        ["--analysis", "fig6_cross_region"],
        ["fig6_cross_region.json"],
    ),
    "fig2_single_units": (
        "scripts/stats/cells.py",
        ["--analysis", "fig2_single_units"],
        ["fig2_single_units.json"],
    ),
    "fig2_supp_nonanchored": (
        "scripts/stats/cells.py",
        ["--analysis", "fig2_supp_nonanchored"],
        ["fig2_supp_nonanchored.json"],
    ),
    "fig2_supp_rate": ("scripts/stats/cells.py", ["--analysis", "fig2_supp_rate"], ["fig2_supp_rate.json"]),
    "fig1_supp_of_decomp": (
        "scripts/stats/cells.py",
        ["--analysis", "fig1_supp_of_decomp"],
        ["fig1_supp_of_decomp.json"],
    ),
    "fig2_supp_vis_anchored": (
        "scripts/stats/cells.py",
        ["--analysis", "fig2_supp_vis_anchored"],
        ["fig2_supp_vis_anchored.json"],
    ),
    "fig3_anatomy": ("scripts/stats/anatomy.py", ["--analysis", "fig3_anatomy"], ["fig3_anatomy.json"]),
    "fig3_supp_laminar": (
        "scripts/stats/anatomy.py",
        ["--analysis", "fig3_supp_laminar"],
        ["fig3_supp_laminar.json"],
    ),
    "fig2_supp_anatomy": (
        "scripts/stats/anatomy.py",
        ["--analysis", "fig2_supp_anatomy"],
        ["fig2_supp_anatomy.json"],
    ),
    "fig7_supp_vis_examples": (
        "scripts/stats/anatomy.py",
        ["--analysis", "fig7_supp_vis_examples"],
        ["fig7_supp_vis_examples.json"],
    ),
    "fig4_monosynaptic": (
        "scripts/stats/connectivity.py",
        ["--analysis", "fig4_monosynaptic"],
        ["fig4_monosynaptic.json"],
    ),
    "fig5_supp_subnetwork": (
        "scripts/stats/connectivity.py",
        ["--analysis", "fig5_supp_subnetwork"],
        ["fig5_supp_subnetwork.json"],
    ),
    "fig5_supp_narrow_continuum": (
        "scripts/stats/connectivity.py",
        ["--analysis", "fig5_supp_narrow_continuum"],
        ["fig5_supp_narrow_continuum.json"],
    ),
    "fig7_theta_gamma": (
        "scripts/stats/lfp.py",
        ["--analysis", "fig7_theta_gamma"],
        ["fig7_theta_gamma.json"],
    ),
    "fig7_spectrum_pac": (
        "scripts/stats/lfp.py",
        ["--analysis", "fig7_spectrum_pac"],
        ["fig7_spectrum_pac.json"],
    ),
    "fig7_supp_comodulogram": (
        "scripts/stats/lfp.py",
        ["--analysis", "fig7_supp_comodulogram"],
        ["fig7_supp_comodulogram.json"],
    ),
    "fig7_supp_gamma_locking": (
        "scripts/stats/lfp.py",
        ["--analysis", "fig7_supp_gamma_locking"],
        ["fig7_supp_gamma_locking.json"],
    ),
    "fig7_supp_gamma_envelope": (
        "scripts/stats/lfp.py",
        ["--analysis", "fig7_supp_gamma_envelope"],
        ["fig7_supp_gamma_envelope.json"],
    ),
    "phase_locking_fig": (
        "scripts/stats/lfp.py",
        ["--analysis", "phase_locking_fig"],
        ["phase_locking_fig.json"],
    ),
    "fig6_theta_panel": (
        "scripts/stats/lfp.py",
        ["--analysis", "fig6_theta_panel"],
        ["fig6_theta_panel.json"],
    ),
    "fig6_layouts": ("scripts/stats/lfp.py", ["--analysis", "fig6_layouts"], ["fig6_layouts.json"]),
    "fig8_supp_tsc": ("scripts/stats/lfp.py", ["--analysis", "fig8_supp_tsc"], ["fig8_supp_tsc.json"]),
    "fig8_supp_attractor_more": (
        "scripts/stats/attractor.py",
        ["--analysis", "fig8_supp_attractor_more"],
        ["fig8_supp_attractor_more.json"],
    ),
    "fig8_supp_attractor_state": (
        "scripts/stats/attractor.py",
        ["--analysis", "fig8_supp_attractor_state"],
        ["fig8_supp_attractor_state.json"],
    ),
    "fig8_supp_can_model": (
        "scripts/stats/attractor.py",
        ["--analysis", "fig8_supp_can_model"],
        ["fig8_supp_can_model.json"],
    ),
    "fig8_supp_can_model_2d": (
        "scripts/stats/attractor.py",
        ["--analysis", "fig8_supp_can_model_2d"],
        ["fig8_supp_can_model_2d.json"],
    ),
    "fig_supp_attractor_population": (
        "scripts/stats/attractor.py",
        ["--analysis", "fig_supp_attractor_population"],
        ["fig_supp_attractor_population.json"],
    ),
    "fig_supp_manifold": (
        "scripts/stats/attractor.py",
        ["--analysis", "fig_supp_manifold"],
        ["fig_supp_manifold.json"],
    ),
    "pupil_state": (
        "scripts/stats/pupil.py",
        ["--analysis", "state"],
        ["pupil_state.csv", "pupil_position.csv"],
    ),
    "pupil_disengagement": (
        "scripts/stats/pupil.py",
        ["--analysis", "disengagement"],
        ["pupil_disengagement.csv", "pupil_nohit_fraction.csv"],
    ),
    "pupil_transitions": ("scripts/stats/pupil.py", ["--analysis", "transitions"], ["pupil_transitions.csv"]),
    "speed_tuning": ("scripts/stats/speed.py", [], ["speed_tuning.json"]),
    "anatomical_gradient_controls": (
        "scripts/stats/anatomical_gradient_controls.py",
        [],
        [file_path("fig4_controls_summary_json", root="").lstrip("/")],
    ),
    "population_agreement_predictors": (
        "scripts/stats/population_agreement_predictors.py",
        [],
        [file_path("fig4_factors_json", root="").lstrip("/")],
    ),
    "gamma_event_statistics": (
        "scripts/stats/gamma_event_models.py",
        [],
        ["gamma_event_models.csv", "gamma_event_position_profiles.csv", "gamma_event_peaks.csv"],
    ),
    "adi_by_identity": (
        "scripts/stats/behaviour.py",
        ["--analysis", "adi_by_identity"],
        ["adi_by_identity.json"],
    ),
    "coherence_summary": (
        "scripts/stats/attractor.py",
        ["--analysis", "coherence_summary"],
        ["coherence_summary.json"],
    ),
    "coherence_sigma_1bin": (
        "scripts/stats/attractor.py",
        ["--analysis", "coherence_sigma_1bin"],
        ["coherence_sigma_1bin.json"],
    ),
    "coherence_sigma_0p01bin": (
        "scripts/stats/attractor.py",
        ["--analysis", "coherence_sigma_0p01bin"],
        ["coherence_sigma_0p01bin.json"],
    ),
    "speed_gain_summary": (
        "scripts/stats/speed.py",
        ["--analysis", "speed_gain_summary"],
        ["speed_gain_summary.json"],
    ),
    "speed_theta_controls": (
        "scripts/stats/speed.py",
        ["--analysis", "speed_theta_controls"],
        ["speed_theta_controls.json"],
    ),
    "speed_theta_windows": (
        "scripts/stats/speed.py",
        ["--analysis", "speed_theta_windows"],
        ["speed_theta_windows.json"],
    ),
    "regional_speed_theta": (
        "scripts/stats/speed.py",
        ["--analysis", "regional_speed_theta"],
        ["regional_speed_theta.json"],
    ),
    "gamma_decoding": ("scripts/stats/lfp.py", ["--analysis", "gamma_decoding"], ["gamma_decoding.json"]),
    "speed_theta_coupling": (
        "scripts/stats/speed.py",
        ["--analysis", "speed_theta_coupling"],
        ["speed_theta_coupling.json"],
    ),
    "population_size_confound": (
        "scripts/stats/behaviour.py",
        ["--analysis", "population_size_confound"],
        ["population_size_confound.json"],
    ),
}

# These comparisons support manuscript text or its diagnostic figures.
PAPER_REPORTS = [
    "fig2_supp_rate",
    "pupil_transitions",
    "gamma_event_statistics",
    "graphical_abstract",
    "phase_locking_fig",
    "adi_by_identity",
    "coherence_summary",
    "coherence_sigma_1bin",
    "coherence_sigma_0p01bin",
    "speed_gain_summary",
    "speed_theta_controls",
    "speed_theta_windows",
    "regional_speed_theta",
    "gamma_decoding",
    "speed_theta_coupling",
    "population_size_confound",
]


def selected_jobs(registry, selection):
    selection = selection.lower()
    names = [
        name
        for ident in select_figures(registry, selection)
        for name in registry[ident].get("statistics", [])
    ]
    if selection in ("paper", "all"):
        names += PAPER_REPORTS
    return list(dict.fromkeys(names))


def check_statistics(registry, figures):
    """Fail before drawing if a required numerical report is missing."""
    from spatial_manifolds.common import paths

    missing = []
    for ident in figures:
        for name in registry[ident].get("statistics", []):
            for filename in JOBS[name][2]:
                if not (paths.STATS_ROOT / filename).is_file():
                    missing.append(f"{ident}: {paths.STATS_ROOT / filename}")
    if missing:
        raise FileNotFoundError(
            "Missing saved statistics:\n"
            + "\n".join(missing)
            + "\nRun python scripts/run_statistics.py --figure <ID|paper|extra> first."
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--figure", help="Figure ID, paper, extra or all")
    select.add_argument("--analysis", choices=sorted(JOBS), help="One retained comparison program")
    select.add_argument("--list", action="store_true", help="List available comparison programs")
    args = parser.parse_args(argv)
    configure(args)
    from spatial_manifolds.common import paths

    if args.list:
        for name, (program, _, _) in JOBS.items():
            print(f"{name}: {program}")
        return
    registry = json.loads((paths.REPO_ROOT / file_path("configs_figures_json")).read_text())
    names = [args.analysis] if args.analysis else selected_jobs(registry, args.figure)
    for name in names:
        program, arguments, outputs = JOBS[name]
        report_paths = {paths.STATS_ROOT / output for output in outputs}
        report_paths |= {p.with_suffix(".csv") for p in report_paths if p.suffix == ".json"}
        for report in report_paths:
            report.unlink(missing_ok=True)
        try:
            execute_script(paths.REPO_ROOT / program, arguments, log_name=name)
            missing = [
                str(paths.STATS_ROOT / output)
                for output in outputs
                if not (paths.STATS_ROOT / output).is_file()
            ]
            if missing:
                raise RuntimeError(f"{name} did not produce: " + ", ".join(missing))
        except BaseException:
            for report in report_paths:
                report.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
