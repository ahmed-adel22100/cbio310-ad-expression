"""Statistics helpers (original code), vectorised across genes."""
import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.decomposition import PCA


def bh_fdr(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; NaNs stay NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = len(pv)
    order = np.argsort(pv)
    adj = pv[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(n); res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def welch_by_gene(expr: pd.DataFrame, ctrl_cols, case_cols, alpha: float = 0.05) -> pd.DataFrame:
    """Welch t-test per gene (case minus control, on log2 scale) with CI and Hedges g."""
    a = expr[list(ctrl_cols)].values; b = expr[list(case_cols)].values
    n1, n2 = a.shape[1], b.shape[1]
    m1, m2 = a.mean(1), b.mean(1)
    v1, v2 = a.var(1, ddof=1), b.var(1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        se2 = v1 / n1 + v2 / n2
        diff = m2 - m1
        t = diff / np.sqrt(se2)
        df = se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        p = 2 * sps.t.sf(np.abs(t), df)
        half = sps.t.ppf(1 - alpha / 2, df) * np.sqrt(se2)
        sp = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
        J = 1 - 3 / (4 * (n1 + n2) - 9)
        g = J * diff / sp
    res = pd.DataFrame({"mean_ctrl": m1, "mean_case": m2, "log2FC": diff, "ci_low": diff - half,
                        "ci_high": diff + half, "t": t, "df": df, "pval": p, "hedges_g": g},
                       index=expr.index)
    res["fdr"] = bh_fdr(res["pval"].values)
    return res


def mannwhitney_by_gene(expr: pd.DataFrame, ctrl_cols, case_cols) -> pd.Series:
    """Rank-based sensitivity analysis (p-values only)."""
    a = expr[list(ctrl_cols)].values; b = expr[list(case_cols)].values
    p = sps.mannwhitneyu(a, b, axis=1, alternative="two-sided").pvalue
    return pd.Series(p, index=expr.index)


def bootstrap_ci_hedges(x1, x2, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI for Hedges g of one gene (resample within groups)."""
    rng = np.random.default_rng(seed)
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    def g(a, b):
        n1, n2 = len(a), len(b)
        sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
        return (1 - 3 / (4 * (n1 + n2) - 9)) * (b.mean() - a.mean()) / sp
    vals = []
    for _ in range(n_boot):
        s = g(rng.choice(x1, len(x1)), rng.choice(x2, len(x2)))
        if np.isfinite(s):
            vals.append(s)
    return tuple(np.quantile(vals, [alpha / 2, 1 - alpha / 2]))


def spearman_by_gene(expr: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Spearman correlation of every gene with a numeric variable y (samples with NaN y dropped)."""
    y = pd.to_numeric(y, errors="coerce").dropna()
    cols = [c for c in expr.columns if c in y.index]
    x = expr[cols].values
    n = len(cols)
    rx = sps.rankdata(x, axis=1)
    ry = sps.rankdata(y.loc[cols].values)
    rx = rx - rx.mean(1, keepdims=True); ry = ry - ry.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (rx * ry).sum(1) / np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum())
        t = r * np.sqrt((n - 2) / (1 - r ** 2))
        p = 2 * sps.t.sf(np.abs(t), n - 2)
    out = pd.DataFrame({"rho": r, "pval": p, "n": n}, index=expr.index)
    out["fdr"] = bh_fdr(out["pval"].values)
    return out


def pca_scores(expr: pd.DataFrame, n_genes: int = 5000, n_comp: int = 5, seed: int = 0):
    """PCA on the most variable genes, each gene centred and scaled across samples."""
    top = expr.var(axis=1).sort_values(ascending=False).index[:n_genes]
    x = expr.loc[top].T.values
    x = (x - x.mean(0)) / x.std(0, ddof=1)
    k = min(n_comp, x.shape[0] - 1)
    pca = PCA(n_components=k, random_state=seed).fit(x)
    scores = pd.DataFrame(pca.transform(x), index=expr.columns,
                          columns=[f"PC{i+1}" for i in range(k)])
    return scores, pca.explained_variance_ratio_


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else float("nan")
