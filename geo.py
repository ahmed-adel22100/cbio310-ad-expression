"""Download and parse NCBI GEO files (original code, no GEOparse dependency)."""
import csv, gzip, io, os, re, urllib.request
import pandas as pd


def geo_stub(acc: str) -> str:
    """GSE1297 -> GSE1nnn ; GPL96 -> GPLnnn (GEO's FTP folder naming)."""
    prefix, digits = acc[:3], acc[3:]
    return f"{prefix}{digits[:-3]}nnn"


def series_matrix_url(gse: str) -> str:
    return (f"https://ftp.ncbi.nlm.nih.gov/geo/series/{geo_stub(gse)}/{gse}/matrix/"
            f"{gse}_series_matrix.txt.gz")


def platform_urls(gpl: str) -> list:
    base = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{geo_stub(gpl)}/{gpl}"
    return [f"{base}/annot/{gpl}.annot.gz", f"{base}/soft/{gpl}_family.soft.gz"]


def download(url: str, dest: str, timeout: int = 180) -> str:
    """Download once; reuse the local copy afterwards."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (student project)"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _clean(s: str) -> str:
    return s.strip().strip('"').strip()


def parse_series_matrix(path: str):
    """Return (expr, meta, series_info).
    expr: probes x samples (float); meta: samples x fields (str);
    series_info: dict of Series_* fields (list of str)."""
    sample_rows, series_info, table = [], {}, []
    in_table = False
    with _open_text(path) as f:
        for line in f:
            line = line.rstrip("\n").rstrip("\r")
            if line.startswith("!series_matrix_table_begin"):
                in_table = True; continue
            if line.startswith("!series_matrix_table_end"):
                in_table = False; continue
            if in_table:
                table.append(line)
            elif line.startswith("!Sample_"):
                parts = line.split("\t")
                sample_rows.append((parts[0][1:], [_clean(p) for p in parts[1:]]))
            elif line.startswith("!Series_"):
                parts = line.split("\t")
                series_info.setdefault(parts[0][1:], []).extend(_clean(p) for p in parts[1:])
    if not table:
        raise ValueError("No expression table found (series_matrix_table_begin missing).")
    expr = pd.read_csv(io.StringIO("\n".join(table)), sep="\t", index_col=0,
                       na_values=["null", "NA", "NaN", ""])
    expr.columns = [_clean(str(c)) for c in expr.columns]
    expr.index = [_clean(str(i)) for i in expr.index]
    expr.index.name = "probe"
    expr = expr.apply(pd.to_numeric, errors="coerce")
    meta = _build_meta(sample_rows, list(expr.columns))
    return expr, meta, series_info


def _build_meta(sample_rows, sample_ids):
    cols, seen_char = {}, 0
    for key, vals in sample_rows:
        if len(vals) != len(sample_ids):
            continue  # malformed row; skip rather than misalign samples
        if key == "Sample_characteristics_ch1":
            seen_char += 1
            # "field: value" style -> named column; otherwise generic name
            split = [v.split(":", 1) for v in vals]
            if all(len(s) == 2 for s in split) and len({s[0].strip().lower() for s in split}) == 1:
                name = split[0][0].strip().lower()
                vals = [s[1].strip() for s in split]
            else:
                name = f"characteristics_{seen_char}"
        else:
            name = key.replace("Sample_", "").lower()
        base, k = name, 2
        while name in cols:
            name = f"{base}_{k}"; k += 1
        cols[name] = vals
    meta = pd.DataFrame(cols, index=sample_ids)
    meta.index.name = "sample"
    return meta


def parse_platform_table(path: str) -> pd.DataFrame:
    """Read the annotation table of a GEO platform (.annot or family .soft)."""
    rows, inside = [], False
    with _open_text(path) as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                inside = True; continue
            if line.startswith("!platform_table_end"):
                break
            if inside:
                rows.append(line.rstrip("\n"))
    if not rows:
        raise ValueError("No platform table found in annotation file.")
    df = pd.read_csv(io.StringIO("\n".join(rows)), sep="\t", dtype=str,
                     quoting=csv.QUOTE_NONE, on_bad_lines="skip")
    return df


def find_symbol_column(df: pd.DataFrame) -> str:
    for c in df.columns:
        if re.fullmatch(r"gene[ _]?symbol", c.strip(), flags=re.I):
            return c
    raise KeyError(f"No gene-symbol column in annotation. Columns: {list(df.columns)}")


def probe_to_gene(annot: pd.DataFrame):
    """Map probe -> single gene symbol. Unmapped and ambiguous (multi-gene) probes are dropped.
    Returns (mapping Series, stats dict)."""
    sym_col = find_symbol_column(annot)
    id_col = annot.columns[0]
    s = annot.set_index(id_col)[sym_col].astype("string").str.strip()
    s.index = s.index.astype(str)
    n_total = len(s)
    empty = s.isna() | s.isin(["", "---", "NA"])
    multi = (~empty) & s.str.contains("///", regex=False)
    keep = s[~empty & ~multi]
    stats = {"probes_in_annotation": n_total, "unmapped": int(empty.sum()),
             "ambiguous_multi_gene": int(multi.sum()), "mapped": int(len(keep))}
    return pd.Series([str(v) for v in keep], index=[str(i) for i in keep.index]), stats
