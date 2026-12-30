# Hippocampal gene expression in Alzheimer's disease (GEO GSE1297)

CBIO310 Data Analysis and Visualization, capstone (Track A: neurodegenerative disease analytics).

**Questions**
- **H1** Which genes differ between control and AD hippocampus, and are the lower-in-AD genes enriched for neuronal/synaptic functions?
- **H2** Do the strongest differentially expressed genes correlate with disease severity?
- **H3** Do samples separate by disease status in PCA, or do other variables shape the main axes?

**Data.** NCBI GEO series GSE1297 (human hippocampus, Affymetrix HG-U133A, GPL96), Blalock et al. 2004.
The notebook downloads the public series-matrix and platform annotation files itself (no data are stored in this repo).
Dataset citation: Blalock EM, et al. PNAS 2004;101:2173-2178; GEO accession GSE1297. Retrieval date: _fill in when you run it_.

## Run on Google Colab (easiest)
1. The repo is at https://github.com/moshebl03/cbio310-ad-expression (`REPO_URL` in the first code cell already points to it).
2. Open `notebooks/CBIO310_AD_GSE1297_analysis.ipynb` in Colab (File > Open notebook > GitHub).
3. Keep `MODE = "download"` and choose Runtime > Run all (internet needed; about a few minutes, well under 8 GB RAM).

## Run locally
    python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements-dev.txt
    jupyter notebook notebooks/CBIO310_AD_GSE1297_analysis.ipynb

If you already downloaded the files, put `GSE1297_series_matrix.txt.gz` and the platform annotation (`GPL96.annot.gz`) in `data/` and set `MODE = "local"`.

## Tests
    pytest -q
The tests use **synthetic** data with known ground truth (planted differential genes) to check the GEO parser, probe mapping,
normalisation, Welch/BH/Spearman statistics (cross-checked against SciPy/statsmodels) and PCA.
`MODE = "demo"` runs the whole notebook on that synthetic data; its figures carry a "SYNTHETIC DEMO" watermark and are saved to `figures/demo/`.

## Layout
    notebooks/   analysis notebook (all steps, decisions and figures)
    src/adexpr/  geo.py (download/parse), prep.py (QC, normalisation), stats.py, plots.py
    tests/       pytest suite + synthetic data generator
    figures/     figures from the real run     results/   tables from the real run

## Main analytical decisions (details in the notebook)
log2 transform only if needed; quantile normalisation only if sample medians differ by >1 log2 unit; probes with no or ambiguous gene symbol dropped;
highest-mean probe per gene; lowest-expression 20% of genes removed before testing; Welch t-test + Benjamini-Hochberg FDR with effect sizes and CIs;
sensitivity analyses (rank test, outlier removal); H2 repeated within AD cases because top genes were chosen on the group difference.

## Limitations
Small sample; post-mortem bulk tissue (cell-type composition); unmeasured confounders; one brain region; association is not causation.

## AI assistance
The code structure and documentation were drafted with help from Claude (Anthropic) and must be reviewed, run and understood by the author. Edit or remove this section according to your course's disclosure policy.
