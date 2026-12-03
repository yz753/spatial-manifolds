"""Save numerical comparisons and read them without fitting models."""

from collections import namedtuple
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
from spatial_manifolds.common import paths


class ModelEstimates(SimpleNamespace):
    """Saved coefficients and uncertainty needed for figure annotations and lines."""

    def conf_int(self):
        return self.interval

    def cov_params(self):
        return self.covariance


def _encode(value):
    if hasattr(value, "params") and hasattr(value, "pvalues") and hasattr(value, "conf_int"):
        fields = {
            name: getattr(value, name)
            for name in ("params", "pvalues", "bse", "fe_params", "converged", "resid", "rsquared", "nobs")
            if hasattr(value, name)
        }
        fields.update(interval=value.conf_int(), covariance=value.cov_params())
        return {"type": "model", "values": _encode(fields)}
    if isinstance(value, pd.Series):
        return {
            "type": "series",
            "index": _encode(value.index.tolist()),
            "values": _encode(value.tolist()),
            "name": value.name,
        }
    if isinstance(value, pd.DataFrame):
        return {
            "type": "frame",
            "index": _encode(value.index.tolist()),
            "columns": _encode(value.columns.tolist()),
            "values": _encode(value.to_numpy()),
        }
    if isinstance(value, np.ndarray):
        return {"type": "array", "values": _encode(value.tolist()), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return _encode(value.item())
    if isinstance(value, tuple):
        fields = getattr(value, "_fields", None)
        # scipy PearsonRResult uses attributes rather than namedtuple fields.
        if fields is None and hasattr(value, "statistic") and hasattr(value, "pvalue"):
            fields = ("statistic", "pvalue")
        return {"type": "tuple", "fields": fields, "values": [_encode(v) for v in value]}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        return {k: _encode(v) for k, v in value.items()}
    return value


def _decode(value):
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("type")
    if kind == "model":
        return ModelEstimates(**_decode(value["values"]))
    if kind == "array":
        return np.array(_decode(value["values"]), dtype=value["dtype"])
    if kind == "series":
        return pd.Series(_decode(value["values"]), index=_decode(value["index"]), name=value["name"])
    if kind == "frame":
        return pd.DataFrame(
            _decode(value["values"]), index=_decode(value["index"]), columns=_decode(value["columns"])
        )
    if kind == "tuple":
        values = [_decode(v) for v in value["values"]]
        return namedtuple("TestResult", value["fields"])(*values) if value["fields"] else tuple(values)
    return {k: _decode(v) for k, v in value.items()}


def save_result(results, comparison, value):
    """Name a comparison explicitly; repeated names must give identical results."""
    encoded = _encode(value)
    if comparison in results and json.dumps(_encode(results[comparison]), sort_keys=True) != json.dumps(
        encoded, sort_keys=True
    ):
        raise ValueError(f"Different results share the comparison name {comparison!r}")
    results[comparison] = _decode(encoded)
    return value


def read_values(name):
    file = paths.STATS_ROOT / (name + ".json")
    if not file.is_file():
        raise FileNotFoundError(
            f"Missing statistics: {file}. Run the statistical step in the workflow guide first."
        )
    return _decode(json.loads(file.read_text()))


def write_values(name, values):
    paths.STATS_ROOT.mkdir(parents=True, exist_ok=True)
    file = paths.STATS_ROOT / (name + ".json")
    file.write_text(json.dumps(_encode(values), indent=2) + "\n")
    # Each comparison remains named in a small, tabular report as well.
    rows = []
    for comparison, value in values.items():
        if hasattr(value, "params") and hasattr(value, "pvalues"):
            for term in value.params.index:
                ci = value.conf_int().loc[term]
                rows.append(
                    dict(
                        comparison=comparison,
                        term=term,
                        estimate=value.params[term],
                        se=value.bse[term],
                        pvalue=value.pvalues[term],
                        ci_low=ci.iloc[0],
                        ci_high=ci.iloc[1],
                    )
                )
        elif hasattr(value, "statistic") and hasattr(value, "pvalue"):
            rows.append(dict(comparison=comparison, statistic=value.statistic, pvalue=value.pvalue))
        elif np.isscalar(value):
            rows.append(dict(comparison=comparison, value=value))
    if rows:
        write_table(name, rows)
    print(f"Saved {file}")


def read_table(name):
    file = paths.STATS_ROOT / (name + ".csv")
    if not file.is_file():
        raise FileNotFoundError(
            f"Missing statistics: {file}. Run the statistical step in the workflow guide first."
        )
    return pd.read_csv(file)


def write_table(name, rows):
    table = pd.DataFrame(rows)
    paths.STATS_ROOT.mkdir(parents=True, exist_ok=True)
    file = paths.STATS_ROOT / (name + ".csv")
    table.to_csv(file, index=False)
    print(table.to_string(index=False))
    print(f"Saved {file}")
    return table


def read_value(name, comparison):
    """Load a named result; importing a drawing helper never runs statistics."""
    return read_values(name)[comparison]
