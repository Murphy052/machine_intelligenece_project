"""Compare every result table of two copies of this repository (e.g. the original and a clean re-run).

Usage: python -I -X utf8 scripts/compare_runs.py REF_ROOT NEW_ROOT [--out FILE]

For each CSV under results/, results_v2/, results_v3/, report_assets/, reports/ and data/run_table.csv,
plus data/features.parquet: numeric columns -> max |difference|; text columns -> number of differing
cells. Wall-clock columns (training/search/inference time, step minutes) are machine-dependent; they
are reported separately as the median ratio NEW/REF and never counted as a mismatch.
Exit code 1 if any non-timing value differs by more than 1e-9.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TIMING = ("train_time_s", "search_time_s", "infer_ms_pipeline", "infer_ms_model_only", "minutes",
          "Training time (s)", "ms per single prediction (model)", "ms per single prediction (pipeline)",
          "train_s", "infer_ms_model", "infer_ms_pipeline")
SKIP_FILES = {"run_all_timing.csv"}
DIRS = ["results", "results_v2", "results_v3", "report_assets", "reports"]


def load(p):
    return pd.read_parquet(p).reset_index() if p.suffix == ".parquet" else pd.read_csv(p)


def main():
    ref, new = Path(sys.argv[1]), Path(sys.argv[2])
    files = [Path("data/run_table.csv"), Path("data/features.parquet")]
    for d in DIRS:
        files += sorted(p.relative_to(ref) for p in (ref / d).glob("*.csv") if p.name not in SKIP_FILES)
    rows, bad = [], 0
    for rel in files:
        a_p, b_p = ref / rel, new / rel
        if not b_p.exists():
            rows.append((str(rel), "MISSING in new", "", "")); bad += 1; continue
        a, b = load(a_p), load(b_p)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            rows.append((str(rel), f"SHAPE/COLUMNS differ {a.shape} vs {b.shape}", "", "")); bad += 1; continue
        num_diff, txt_diff, timing = 0.0, 0, []
        for c in a.columns:
            if c in TIMING:
                x, y = pd.to_numeric(a[c], errors="coerce"), pd.to_numeric(b[c], errors="coerce")
                ok = (x > 0) & y.notna()
                if ok.any():
                    timing.append(f"{c}: x{float(np.median(y[ok] / x[ok])):.2f}")
                continue
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                d = np.abs(a[c].to_numpy(float) - b[c].to_numpy(float))
                d = d[~(np.isnan(a[c].to_numpy(float)) & np.isnan(b[c].to_numpy(float)))]
                num_diff = max(num_diff, float(np.nanmax(d)) if len(d) else 0.0)
            else:
                both_missing = a[c].isna().to_numpy() & b[c].isna().to_numpy()  # NaN != NaN in pandas 3 str dtype
                same = (a[c].astype(object).to_numpy() == b[c].astype(object).to_numpy()) | both_missing
                txt_diff += int((~same).sum())
        status = "identical" if num_diff <= 1e-9 and txt_diff == 0 else "DIFFERS"
        bad += status == "DIFFERS"
        rows.append((str(rel), status, f"max|num diff|={num_diff:.3g}, text cells differing={txt_diff}",
                     "; ".join(timing)))
    out = pd.DataFrame(rows, columns=["file", "status", "detail", "timing (new/ref, median)"])
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120); pd.set_option("display.max_rows", 500)
    text = out.to_string(index=False) + f"\n\nfiles compared: {len(out)} | differing (excluding timing): {bad}\n"
    print(text)
    if "--out" in sys.argv:
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text(text, encoding="utf-8")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
