"""SYNTHETIC demo data (NOT real biology). Mimics the layout of a GEO series-matrix file and a
GEO platform annotation file so the parsers, statistics and notebook can be tested offline.
Planted truth: the first N_DE genes are shifted in AD samples; severity covariate is simulated."""
import gzip, os, sys
import numpy as np

N_GENES, N_DE = 2000, 120

def make(outdir, seed=11):
    rng = np.random.default_rng(seed)
    os.makedirs(outdir, exist_ok=True)
    groups = ["Control"] * 9 + ["Incipient"] * 7 + ["Moderate"] * 8 + ["Severe"] * 7
    n = len(groups)
    sids = [f"GSM{9000000 + i}" for i in range(n)]
    sev = np.array([{"Control": 0, "Incipient": 1, "Moderate": 2, "Severe": 3}[g] for g in groups])
    mmse = np.clip(29 - 4 * sev + rng.normal(0, 2, n), 0, 30).round().astype(int)
    age = rng.integers(65, 95, n)
    genes = [f"GENE{i}" for i in range(N_GENES)]
    base = rng.normal(8, 1.5, N_GENES)
    lfc = np.zeros(N_GENES)
    lfc[:N_DE] = rng.choice([-1, 1], N_DE) * rng.uniform(0.6, 1.2, N_DE)
    logexpr = base[:, None] + rng.normal(0, 0.45, (N_GENES, n)) + np.outer(lfc, (sev > 0).astype(float))
    # probes: 1-2 probes per gene, plus unmapped and ambiguous probes
    probes, pgene, rows = [], [], []
    for g_i, g in enumerate(genes):
        for k in range(1 if g_i % 5 else 2):
            probes.append(f"{g_i}_{k}_at"); pgene.append(g)
            rows.append(logexpr[g_i] + rng.normal(0, 0.1, n) + (0.3 if k else 0))
    for j in range(40):
        probes.append(f"U{j}_at"); pgene.append("---"); rows.append(rng.normal(7, 1, n))
    for j in range(20):
        probes.append(f"M{j}_at"); pgene.append(f"{genes[j]} /// {genes[j+1]}"); rows.append(rng.normal(7, 1, n))
    lin = 2 ** np.array(rows)               # series matrix stored on LINEAR scale (tests log-detection)
    with gzip.open(os.path.join(outdir, "SYN_series_matrix.txt.gz"), "wt") as f:
        f.write('!Series_title\t"SYNTHETIC demo series"\n!Series_geo_accession\t"GSE_SYN"\n')
        f.write('!Series_platform_id\t"GPL_SYN"\n')
        f.write("!Sample_title\t" + "\t".join(f'"{g}_{i}"' for i, g in enumerate(groups)) + "\n")
        f.write("!Sample_geo_accession\t" + "\t".join(f'"{s}"' for s in sids) + "\n")
        f.write("!Sample_source_name_ch1\t" + "\t".join('"hippocampus"' for _ in sids) + "\n")
        f.write("!Sample_characteristics_ch1\t" + "\t".join(f'"age: {a}"' for a in age) + "\n")
        f.write("!Sample_characteristics_ch1\t" + "\t".join(f'"mmse: {m}"' for m in mmse) + "\n")
        f.write("!Sample_characteristics_ch1\t" + "\t".join(f'"group: {g}"' for g in groups) + "\n")
        f.write("!series_matrix_table_begin\n")
        f.write("ID_REF\t" + "\t".join(f'"{s}"' for s in sids) + "\n")
        for p, r in zip(probes, lin):
            f.write(f'"{p}"\t' + "\t".join(f"{v:.3f}" for v in r) + "\n")
        f.write("!series_matrix_table_end\n")
    with gzip.open(os.path.join(outdir, "SYN_annot.txt.gz"), "wt") as f:
        f.write("^DATABASE = GeoMiame\n!Platform_title = SYNTHETIC platform\n#ID = probe id\n")
        f.write("!platform_table_begin\nID\tGene title\tGene symbol\tGene ID\n")
        for p, g in zip(probes, pgene):
            f.write(f"{p}\tsynthetic title\t{g}\t0\n")
        f.write("!platform_table_end\n")
    truth = {"de_genes": genes[:N_DE], "n_samples": n, "groups": groups}
    return truth

if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic")
