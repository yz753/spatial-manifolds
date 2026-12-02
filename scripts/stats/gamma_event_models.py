"""Gamma-event cue and reward-zone models; reconstructed and awaiting validation.

New analysis explicitly authorised during the refactor, not recovered original
fitting code. The measurements come from the original gamma_events.py.

For EACH band, use one complete-case trial cohort for three ML fits:
  events/theta cycle ~ uncued + anchored
  events/theta cycle ~ uncued + anchored + speed + theta_hz
  events/theta cycle ~ uncued + anchored + speed + theta_hz + band_amplitude
All models have a session random intercept, with session identified by mouse/day.

Position rows are session x 5 cm bin x cue x state. Fit separately for each band:
  events/s ~ reward_zone * (uncued + anchored) + speed + band_amplitude
Reward zone here is 80-110 cm, matching the reported event analysis. Cued,
non-anchored, outside-zone is the reference. The reward_zone coefficient is
therefore the zone contrast in that reference condition, not an overall mean.
Also fit the additive model to report a common adjusted zone contrast.

Position-model rows have equal weight: statsmodels MixedLM does not support
exposure weights. Event rates already divide counts by occupancy; unequal
precision and spatial/trial autocorrelation remain validation considerations.
Descriptive position profiles use occupancy weights within session, then give
each session equal weight. No mouse random effect or random slope is added.
The producer's 'power' columns are mean z-scored Hilbert amplitudes, not squared
amplitudes or spectral power. No event detector, cohort threshold or source
measurement is changed here. Models do not establish causation or equivalence.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from spatial_manifolds.common import paths
from spatial_manifolds.common.config import file_path

BANDS = ("slow_gamma", "fast_gamma")
REWARD_ZONE = (80.0, 110.0)


def prepare_table(data, *, position=False):
    """Check IDs and labels; report exclusion rather than silently recoding them."""
    keys = ["mouse", "day", "band", "pos", "ttype", "anch"] if position else ["mouse", "day", "trial"]
    needed = set(keys) | {"ttype", "anch", "speed"}
    needed |= (
        {"power", "ev_rate", "n"}
        if position
        else {"theta_hz", *(f"{b}_{s}" for b in BANDS for s in ("ev", "pow"))}
    )
    missing = needed - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = data.copy()
    for col in ("mouse", "day") + (() if position else ("trial",)):
        values = pd.to_numeric(data[col], errors="raise")
        if not np.isfinite(values).all() or (values != np.floor(values)).any():
            raise ValueError(f"Invalid identifiers in {col}")
        data[col] = values.astype(int)
    labels = data.anch.astype(str).str.lower()
    mapping = {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
    if not labels.isin(mapping).all():
        raise ValueError("anch must contain only explicit true/false or 0/1 labels")
    data["anch"] = labels.map(mapping).astype(int)
    if data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate row keys: {keys}")
    keep = data.ttype.isin(["b", "nb"])
    print(
        f"{'Position' if position else 'Trial'} rows: {len(data)}; excluded unknown cue labels: {(~keep).sum()}"
    )
    data = data.loc[keep].copy()
    data["uncued"] = (data.ttype == "nb").astype(int)
    data["anchored"] = data.anch
    data["session"] = data.mouse.astype(str) + "D" + data.day.astype(str)
    if position:
        if not data.band.isin(BANDS).all():
            raise ValueError("Unexpected gamma band in position table")
        data["reward_zone"] = data.pos.between(*REWARD_ZONE).astype(int)
    return data


def complete_cases(data, columns, label):
    values = data[columns].apply(pd.to_numeric, errors="raise")
    keep = np.isfinite(values).all(axis=1)
    print(f"{label}: excluded {int((~keep).sum())} non-finite rows; retained {int(keep.sum())}")
    out = data.loc[keep].copy()
    out[columns] = values.loc[keep]
    if out.empty or out.session.nunique() < 3:
        raise ValueError(f"{label}: need data from at least three sessions")
    return out


def fit_model(data, formula, band, model_name):
    """Same model and rows on both optimizers; reject unusable fits."""
    model = smf.mixedlm(formula, data, groups=data.session, re_formula="1", missing="raise")
    if np.linalg.matrix_rank(model.exog) < model.exog.shape[1]:
        raise ValueError(f"{band}/{model_name}: fixed effects are not identifiable")
    attempts = []
    for method in ("lbfgs", "powell"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                fitted = model.fit(reml=False, method=method, maxiter=2000, disp=False)
                valid = (
                    fitted.converged
                    and np.isfinite(fitted.fe_params).all()
                    and np.isfinite(fitted.bse_fe).all()
                    and (fitted.bse_fe > 0).all()
                )
            except (np.linalg.LinAlgError, ValueError) as exc:
                attempts.append(f"{method}: {exc}")
                valid = False
        messages = [str(w.message) for w in caught]
        if valid:
            break
        attempts.append(f"{method}: unusable fit; {'; '.join(messages)}")
    else:
        raise RuntimeError(f"{band}/{model_name}: " + " | ".join(attempts))
    print(f"\n{band}/{model_name}: {formula}; ML; {method}; session random intercept")
    print(fitted.summary())
    diagnostics = " | ".join(attempts + messages)
    if diagnostics:
        print("Fit diagnostics:", diagnostics)
    variance = float(fitted.cov_re.iloc[0, 0])
    intervals = fitted.conf_int()
    rows = []
    for term in fitted.fe_params.index:
        rows.append(
            dict(
                band=band,
                model=model_name,
                formula=formula,
                term=term,
                estimate=float(fitted.fe_params[term]),
                se=float(fitted.bse_fe[term]),
                ci_low=float(intervals.loc[term, 0]),
                ci_high=float(intervals.loc[term, 1]),
                p=float(fitted.pvalues[term]),
                n_rows=len(data),
                n_sessions=data.session.nunique(),
                n_mice=data.mouse.nunique(),
                session_variance=variance,
                residual_variance=float(fitted.scale),
                optimizer=method,
                converged=bool(fitted.converged),
                near_zero_session_variance=variance <= 1e-6 * fitted.scale,
                diagnostics=diagnostics,
                status="reconstructed; validation pending",
            )
        )
    return rows


def fit_all(trials, positions):
    trials = prepare_table(trials)
    positions = prepare_table(positions, position=True)
    coefficients, profiles, peaks = [], [], []
    for band in BANDS:
        trial = trials.rename(columns={f"{band}_ev": "events", f"{band}_pow": "band_amplitude"})
        trial = complete_cases(trial, ["events", "speed", "theta_hz", "band_amplitude"], f"{band} trials")
        if (trial.events < 0).any() or (trial.theta_hz <= 0).any():
            raise ValueError("Event counts must be non-negative and theta frequency positive")
        for name, terms in (
            ("cue", "uncued + anchored"),
            ("cue_speed_theta", "uncued + anchored + speed + theta_hz"),
            ("cue_speed_theta_amplitude", "uncued + anchored + speed + theta_hz + band_amplitude"),
        ):
            coefficients.extend(fit_model(trial, "events ~ " + terms, band, name))
        pos = positions.loc[positions.band == band].rename(columns={"power": "band_amplitude"})
        pos = complete_cases(pos, ["pos", "ev_rate", "speed", "band_amplitude", "n"], f"{band} positions")
        if (pos.n <= 0).any() or (pos.ev_rate < 0).any():
            raise ValueError("Position exposure must be positive and event rate non-negative")
        for name, terms in (
            ("reward_zone", "reward_zone + uncued + anchored + speed + band_amplitude"),
            ("reward_zone_interactions", "reward_zone * (uncued + anchored) + speed + band_amplitude"),
        ):
            coefficients.extend(fit_model(pos, "ev_rate ~ " + terms, band, name))
        pos = pos.assign(weighted_rate=pos.ev_rate * pos.n)
        profile = pos.groupby(["mouse", "day", "session", "pos"], as_index=False).agg(
            weighted_rate=("weighted_rate", "sum"), exposure=("n", "sum")
        )
        profile["ev_rate"] = profile.weighted_rate / profile.exposure
        profile["band"] = band
        profiles.append(profile[["band", "mouse", "day", "session", "pos", "ev_rate", "exposure"]])
        for session, group in profile.groupby("session"):
            maximum = group.ev_rate.max()
            tied = group.loc[group.ev_rate == maximum]
            # Flat/multi-peak profiles do not identify a unique peak location.
            peaks.append(
                dict(
                    band=band,
                    session=session,
                    mouse=int(group.mouse.iloc[0]),
                    day=int(group.day.iloc[0]),
                    peak_cm=float(tied.pos.iloc[0]) if len(tied) == 1 else np.nan,
                    n_tied_peaks=len(tied),
                    peak_hz=maximum,
                    n_position_bins=len(group),
                )
            )
        pooled = profile.groupby("pos").ev_rate.mean()
        print(
            f"{band}: equal-session mean profile maximum at {pooled.index[pooled == pooled.max()].tolist()} cm"
        )
    return pd.DataFrame(coefficients), pd.concat(profiles, ignore_index=True), pd.DataFrame(peaks)


def main():
    trials = pd.read_csv(file_path("gamma_events_sfx_csv", root=paths.DATA_ROOT / "lfp", sfx=""))
    positions = pd.read_csv(file_path("gamma_by_position_sfx_csv", root=paths.DATA_ROOT / "lfp", sfx=""))
    outputs = fit_all(trials, positions)
    paths.STATS_ROOT.mkdir(parents=True, exist_ok=True)
    for key, table in zip(
        ("gamma_event_models_csv", "gamma_event_position_profiles_csv", "gamma_event_peaks_csv"), outputs
    ):
        destination = Path(file_path(key, root=paths.STATS_ROOT))
        table.to_csv(destination, index=False)
        print("Wrote", destination)
    for band, group in outputs[2].groupby("band"):
        print(
            f"{band}: {group.peak_cm.between(70, 130).sum()} / {len(group)} sessions have a unique peak at 70-130 cm"
        )
    print("VALIDATION PENDING: reconstructed models; do not treat manuscript coefficients as verified.")


if __name__ == "__main__":
    main()
