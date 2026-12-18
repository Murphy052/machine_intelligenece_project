"""Check that every number in the report text appears in a file produced by the code.

Usage: python -I -X utf8 scripts/check_report_numbers.py [report/report.html]

Corpus (machine-generated only): report_assets/*.csv, results*/*.csv (incl. results_timing/), reports/*.txt|*.csv|*.md,
data/run_table.csv. A report number matches if the same value appears in the corpus at the same
number of decimals (thousands separators and signs ignored). Numbers that are derived (ratios,
percentages) are recomputed below from the data, and design constants (grid values, thresholds,
counts fixed by the study design) are listed explicitly with a reason. The references section is
not checked. Exit code 1 if any number is unexplained.
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "report" / "report.html"
NUM = re.compile(r"(?<![\w.])[-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.])[-−]?\d+(?:\.\d+)?(?:e-?\d+)?(?![\w])")

# design constants / structure of the study (not results)
CONSTANTS = {
    "1": "section/figure/table numbering, counts", "2": "numbering", "3": "numbering, 3 classes",
    "4": "4 training servers, numbering", "5": "5 servers / folds / seeds", "6": "numbering",
    "7": "numbering, cpu-7 example", "8": "numbering, 8-core laptop", "9": "numbering", "10": "numbering, k=10, 10 draws",
    "13": "13 unit tests (reports/pytest_output.txt prints '13 passed')",
    "30": "30 runs per configuration / 30 features / k=30", "32": "MLP hidden layer size (grid)",
    "64": "MLP hidden layer size (grid)", "80": "80/20 split (design)", "20": "80/20 split; 20 CPU configs",
    "35": "35 configurations (dataset design)", "200": "trees in the forest (setting)",
    "2,000": "energy spike threshold (design)", "1,000": "1,000 single-row predict() calls (setting)",
    "2026": "year", "3.13": "Python version", "1.9.1": "scikit-learn version", "6210": "course number",
    "0.05": "significance level", "24": "hardware threads (dataset description)", "128": "hardware threads (dataset description)",
    "i7-4790": "CPU model",
    "4-thread": "hardware (dataset description)", "1e-9": "tolerance used by the sanity check",
    "5,250": "planned runs implied by the dataset description (5 x 35 x 30)",
    "512": "RAM in GiB (dataset description)", "4790": "CPU model of the machine used (Intel Core i7-4790)",
    "64 (threads)": "Infra-D thread count (dataset description); 64 also = MLP layer size",
}


def derived():
    rt = pd.read_csv(ROOT / "data/run_table.csv")
    lp = pd.read_csv(ROOT / "report_assets/table_loso_per_fold.csv").set_index("Held-out server")
    cmt = pd.read_csv(ROOT / "report_assets/table_confusion_loso.csv")
    f = cmt[(cmt.Model == "Random forest") & (cmt.Norm == "A") & (cmt["True class"] == "memory")].iloc[0]
    inspect = (ROOT / "reports/inspect_output.txt").read_text(encoding="utf-8")
    pad, tot = map(int, re.search(r"sum padded rows: (\d+)\s+of (\d+)", inspect).groups())
    return {
        "59%": round(100 * (rt["class"] == "cpu").mean()),                       # share of CPU runs
        "74%": round(100 * lp.loc["Infra-D", "majority acc."]),                 # Infra-D CPU share
        "39%": round(100 * f["pred cpu"] / (f["pred cpu"] + f["pred memory"] + f["pred disk"])),
        "7.8%": round(100 * pad / tot, 1),
        "16": 35 * 5 - rt.groupby(["infra", "config"]).ngroups,                  # absent combinations
        "12": 35 - rt[rt.infra == "Infra-D"].config.nunique(),
        "4 (Infra-E lacks)": 35 - rt[rt.infra == "Infra-E"].config.nunique(),
        "7": int(rt.n_garbled_rows_dropped.sum()),
        "205": int(rt.n_energy_spikes_fixed.sum()),
        "480": int(((rt.infra == "Infra-E") & (rt["class"] == "cpu")).sum()),
    }


def corpus():
    vals = set()
    files = list((ROOT / "report_assets").glob("*.csv")) + [ROOT / "data/run_table.csv"]
    for d in ("results", "results_v2", "results_v3", "results_timing"):
        files += [p for p in (ROOT / d).glob("*.csv") if p.name != "predictions.csv"]  # labels only
    files += [p for p in (ROOT / "reports").glob("*") if p.suffix in (".txt", ".csv", ".md")]
    for p in files:
        for tok in NUM.findall(p.read_text(encoding="utf-8", errors="ignore")):
            t = tok.replace(",", "").replace("−", "-").lstrip("-")
            vals.add(t)
            try:
                x = float(t)
            except ValueError:
                continue
            for nd in range(0, 4):  # a corpus value can be quoted rounded to fewer decimals
                vals.add(f"{x:.{nd}f}")
                vals.add(f"{x:.{nd}e}")  # scientific notation, e.g. 1.421085e-14 -> 1.4e-14
    return vals


def main():
    text = REPORT.read_text(encoding="utf-8")
    text = re.sub(r'<section id="refs-and-ai".*?</section>', "", text, flags=re.S)  # references excluded
    text = re.sub(r"<style.*?</style>|<head.*?</head>", "", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = (text.replace("&nbsp;", " ").replace("&ndash;", " – ").replace("&minus;", "-").replace("&rarr;", " → ")
            .replace("&plusmn;", " ± ").replace("&times;", " × "))
    nums = NUM.findall(text)
    pct = re.findall(r"(\d+(?:\.\d+)?)%", text)
    vals, der = corpus(), derived()
    der_vals = {str(v) for v in der.values()}
    ok, unexplained = 0, []
    for tok in nums:
        t = tok.replace(",", "").replace("−", "-").lstrip("-")
        if tok in CONSTANTS or t in CONSTANTS or t in vals or t in der_vals:
            ok += 1
        else:
            unexplained.append(tok)
    for p in pct:
        if p + "%" in der and str(der[p + "%"]) == p:
            continue
        if p not in vals and p not in der_vals:
            unexplained.append(p + "%")
    print(f"numbers in report text (sections 1-8): {len(nums)}; matched: {ok}")
    print("derived values recomputed from data:", der)
    if unexplained:
        print("UNEXPLAINED:", sorted(set(unexplained)))
        sys.exit(1)
    print("all numbers explained")


if __name__ == "__main__":
    main()
