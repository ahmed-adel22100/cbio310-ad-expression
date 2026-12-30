"""Tests use SYNTHETIC data with known ground truth (see make_synthetic.py)."""
import os, sys
import numpy as np, pandas as pd, pytest
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(__file__))
from make_synthetic import make
from adexpr import geo, prep, stats as st

@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("syn"))
    truth = make(d)
    expr, meta, info = geo.parse_series_matrix(f"{d}/SYN_series_matrix.txt.gz")
    annot = geo.parse_platform_table(f"{d}/SYN_annot.txt.gz")
    return truth, expr, meta, info, annot

# ---- GEO helpers
def test_stub():
    assert geo.geo_stub("GSE1297") == "GSE1nnn" and geo.geo_stub("GPL96") == "GPLnnn"
    assert geo.geo_stub("GSE48350") == "GSE48nnn"
    assert geo.series_matrix_url("GSE1297").endswith("GSE1nnn/GSE1297/matrix/GSE1297_series_matrix.txt.gz")

def test_parse_series_matrix(syn):
    truth, expr, meta, info, _ = syn
    assert expr.shape[1] == truth["n_samples"] == len(meta)
    assert list(expr.columns) == list(meta.index)
    assert {"age", "mmse", "group", "title"} <= set(meta.columns)
    assert info["Series_platform_id"] == ["GPL_SYN"]
    assert expr.notna().all().all()

def test_probe_mapping(syn):
    _, expr, _, _, annot = syn
    mapping, stats = geo.probe_to_gene(annot)
    assert stats["unmapped"] == 40 and stats["ambiguous_multi_gene"] == 20
    assert not mapping.str.contains("///").any() and "---" not in set(mapping)

# ---- prep
def test_log_detection_and_transform(syn):
    _, expr, *_ = syn
    assert not prep.looks_log2(expr)
    assert prep.looks_log2(prep.log2_transform(expr))

def test_quantile_normalize_equalises_distributions():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(500, 4)) * [1, 2, 3, 4] + [0, 1, 2, 3])
    q = prep.quantile_normalize(df)
    sorted_cols = np.sort(q.values, axis=0)
    assert np.allclose(sorted_cols, sorted_cols[:, [0]])
    # rank order inside each sample is preserved
    assert (df[0].rank() == q[0].rank()).all()

def test_collapse_keeps_highest_mean_probe():
    e = pd.DataFrame([[1, 1], [9, 9], [5, 5]], index=["p1", "p2", "p3"], columns=["a", "b"], dtype=float)
    m = pd.Series({"p1": "G", "p2": "G", "p3": "H"})
    out = prep.collapse_probes(e, m)
    assert out.loc["G"].tolist() == [9, 9] and out.loc["H"].tolist() == [5, 5]

def test_classify_sample():
    assert prep.classify_sample("Control_3 hippocampus") == "Control"
    assert prep.classify_sample("Severe_1") == "Severe"
    assert prep.classify_sample("incipient AD") == "Incipient"
    assert prep.classify_sample("Alzheimer's disease case") == "AD"
    assert prep.classify_sample("xyz") == "Unclassified"

def test_outlier_flag_finds_planted_outlier():
    rng = np.random.default_rng(1)
    e = pd.DataFrame(rng.normal(size=(800, 12)) + rng.normal(size=(800, 1)) * 2)
    e[5] = rng.normal(size=800) * 3
    assert prep.flag_outlier_samples(e)[5]

def test_numeric_columns(syn):
    _, _, meta, _, _ = syn
    nc = prep.numeric_columns(meta)
    assert "age" in nc and "mmse" in nc and "group" not in nc

# ---- statistics
def test_bh_matches_statsmodels():
    rng = np.random.default_rng(2); p = rng.uniform(size=300) ** 3
    assert np.allclose(st.bh_fdr(p), multipletests(p, method="fdr_bh")[1])

def test_welch_matches_scipy():
    rng = np.random.default_rng(3)
    e = pd.DataFrame(rng.normal(size=(50, 14)), columns=[f"s{i}" for i in range(14)])
    c, k = list(e.columns[:6]), list(e.columns[6:])
    res = st.welch_by_gene(e, c, k)
    ref = sps.ttest_ind(e[k].values, e[c].values, axis=1, equal_var=False)
    assert np.allclose(res["t"], ref.statistic) and np.allclose(res["pval"], ref.pvalue)
    ci = ref.confidence_interval(0.95)
    assert np.allclose(res["ci_low"], ci.low) and np.allclose(res["ci_high"], ci.high)

def test_spearman_matches_scipy():
    rng = np.random.default_rng(4)
    e = pd.DataFrame(rng.normal(size=(30, 20)), columns=[f"s{i}" for i in range(20)])
    y = pd.Series(rng.normal(size=20), index=e.columns)
    res = st.spearman_by_gene(e, y)
    for g in (0, 7, 29):
        r, p = sps.spearmanr(e.iloc[g].values, y.values)
        assert np.isclose(res["rho"].iloc[g], r) and np.isclose(res["pval"].iloc[g], p)

def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(5); a, b = rng.normal(0, 1, 12), rng.normal(1.5, 1, 20)
    lo, hi = st.bootstrap_ci_hedges(a, b, n_boot=500)
    assert lo < hi and lo > 0

def test_end_to_end_recovers_planted_genes(syn):
    truth, expr, meta, _, annot = syn
    mapping, _ = geo.probe_to_gene(annot)
    logged = prep.log2_transform(expr)
    genes = prep.filter_low_expression(prep.collapse_probes(logged, mapping), 0.2)
    grp = meta["title"].map(prep.classify_sample)
    ctrl = grp.index[grp == "Control"]; case = grp.index[grp != "Control"]
    res = st.welch_by_gene(genes, ctrl, case)
    hits = set(res.index[res["fdr"] < 0.05])
    planted = set(truth["de_genes"]) & set(res.index)
    recall = len(hits & planted) / len(planted)
    false_pos = len(hits - set(truth["de_genes"])) / max(len(hits), 1)
    assert recall > 0.8 and false_pos < 0.15
    # severity: planted genes should correlate with MMSE, nulls should not
    sp = st.spearman_by_gene(genes, pd.to_numeric(meta["mmse"]))
    null = sp.index.difference(list(planted))
    assert sp.loc[list(planted), "rho"].abs().median() > 3 * sp.loc[null, "rho"].abs().median()
    assert (sp.loc[null, "pval"] < 0.05).mean() < 0.08          # null false-positive rate near 5%

def test_pca_separates_groups(syn):
    truth, expr, meta, _, annot = syn
    mapping, _ = geo.probe_to_gene(annot)
    genes = prep.collapse_probes(prep.log2_transform(expr), mapping)
    scores, ev = st.pca_scores(genes, n_genes=1000)
    grp = (meta["title"].map(prep.classify_sample) == "Control")
    p = sps.mannwhitneyu(scores.loc[grp[grp].index, "PC1"], scores.loc[grp[~grp].index, "PC1"]).pvalue
    assert p < 0.01 and ev[0] > ev[1]

def test_plot_enrichment_runs():
    import matplotlib; matplotlib.use("Agg")
    from adexpr import plots
    d = pd.DataFrame({"Term": ["a very long synthetic term " * 3, "b"], "Adjusted P-value": [0.001, 0.2]})
    fig = plots.plot_enrichment(d, None)
    assert len(fig.axes) == 2
