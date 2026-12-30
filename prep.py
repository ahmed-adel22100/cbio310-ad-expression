"""Data preparation helpers (original code)."""
import re
import numpy as np
import pandas as pd

SEVERITY_ORDER = {"Control": 0, "Incipient": 1, "Moderate": 2, "Severe": 3}


def classify_sample(text: str) -> str:
    """Assign a coarse group from free text (title + source + characteristics)."""
    t = text.lower()
    if re.search(r"(?<![a-z])controls?(?![a-z])|non-?demented|(?<![a-z])normal(?![a-z])", t):
        return "Control"
    for label in ("incipient", "moderate", "severe"):
        if label in t:
            return label.capitalize()
    if re.search(r"(?<![a-z])ad(?![a-z])|alzheimer", t):
        return "AD"
    return "Unclassified"


def looks_log2(expr: pd.DataFrame) -> bool:
    """GEO2R-style heuristic: True if values already look log2-transformed."""
    v = expr.values[np.isfinite(expr.values)]
    q = np.quantile(v, [0, 0.25, 0.5, 0.75, 0.99, 1.0])
    linear = (q[4] > 100) or (q[5] - q[0] > 50 and q[2] > 0)
    return not linear


def log2_transform(expr: pd.DataFrame) -> pd.DataFrame:
    """log2(x + 1) after clipping negatives to 0 (documented in the notebook)."""
    return np.log2(expr.clip(lower=0) + 1.0)


def quantile_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Quantile normalisation across columns (samples). Requires no missing values."""
    if df.isna().any().any():
        raise ValueError("quantile_normalize needs a complete matrix.")
    arr = df.values
    mean_sorted = np.sort(arr, axis=0).mean(axis=1)
    ranks = df.rank(method="first").astype(int).values - 1
    return pd.DataFrame(mean_sorted[ranks], index=df.index, columns=df.columns)


def collapse_probes(expr: pd.DataFrame, mapping: pd.Series) -> pd.DataFrame:
    """One row per gene: keep the probe with the highest mean expression."""
    common = expr.index.intersection(mapping.index)
    e = expr.loc[common].copy()
    e["gene"] = mapping.loc[common].values
    e["_mean"] = e.drop(columns="gene").mean(axis=1)
    best = e.sort_values("_mean", ascending=False).drop_duplicates("gene")
    out = best.drop(columns=["gene", "_mean"])
    out.index = pd.Index([str(g) for g in best["gene"]], name="gene")
    return out.sort_index()


def filter_low_expression(expr: pd.DataFrame, quantile: float = 0.2) -> pd.DataFrame:
    """Drop genes whose overall mean (not group-specific) is in the lowest quantile."""
    m = expr.mean(axis=1)
    return expr.loc[m > m.quantile(quantile)]


def flag_outlier_samples(expr: pd.DataFrame, k: float = 3.0) -> pd.Series:
    """Flag samples whose mean correlation with the others is far below the median (MAD rule)."""
    c = np.corrcoef(expr.values.T)
    np.fill_diagonal(c, np.nan)
    mean_c = pd.Series(np.nanmean(c, axis=1), index=expr.columns)
    med = mean_c.median()
    mad = 1.4826 * (mean_c - med).abs().median()
    if mad == 0:
        return pd.Series(False, index=expr.columns)
    return (mean_c - med) < -k * mad


def numeric_columns(meta: pd.DataFrame, min_fraction: float = 0.8, min_unique: int = 5) -> list:
    """Metadata columns that are mostly numeric with enough distinct values."""
    keep = []
    for c in meta.columns:
        x = pd.to_numeric(meta[c], errors="coerce")
        if x.notna().mean() >= min_fraction and x.nunique() >= min_unique:
            keep.append(c)
    return keep
