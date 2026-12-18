"""Build the slides PDF: fill the two tables from report_assets/ CSVs and print slides_src.html to PDF with
headless Chromium (same route as report/build_report.py).

Usage: python -I -X utf8 slides/build_slides.py [--browser PATH]
Outputs: slides/slides.html, slides/slides.pdf
"""
import html
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "report"))
from build_report import pages, render  # noqa: E402

A = ROOT / "report_assets"


def table(df):
    h = ["<table><thead><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr></thead><tbody>"]
    h += ["<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False)]
    return "\n".join(h + ["</tbody></table>"])


def main():
    m = pd.read_csv(A / "table_main_results.csv")
    c = pd.read_csv(A / "table_normalization_C.csv")
    main_t = pd.DataFrame({"Model": m["Model"], "LOSO (A)": m["LOSO macro-F1"], "LOSO, C†": c["LOSO macro-F1, C"],
                           "Leave-config-out": m["LCO macro-F1"],
                           "Random split*": m["Random split macro-F1 (upper bound, not a result)"]})
    k = pd.read_csv(A / "table_cost.csv", dtype=str).fillna("")
    cost_t = pd.DataFrame({"Model": k["Model"], "Params": k["Parameters"], "Nodes": k["Tree nodes"],
                           "Size (KB)": k["Size on disk (KB)"], "Train (s)": k["Training time (s)"],
                           "ms/pred. (model only)": k["ms per single prediction (model)"],
                           "ms/pred. (with pipeline)": k["ms per single prediction (pipeline)"]})
    src = (HERE / "slides_src.html").read_text(encoding="utf-8")
    out = src.replace("{{T_MAIN}}", table(main_t)).replace("{{T_COST}}", table(cost_t))
    assert "{{" not in out
    page = HERE / "slides.html"
    page.write_text(out, encoding="utf-8")
    pdf = HERE / "slides.pdf"
    render(page, pdf)
    print(f"{pdf.name}: {pages(pdf)} slides")


if __name__ == "__main__":
    main()
