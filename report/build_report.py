"""Build the report PDF: fill tables from report_assets/ CSVs, render HTML -> PDF with headless Chromium
(Google Chrome, Chromium or Microsoft Edge), and check the rules: every CSS font size >= 11 pt and every character in the PDF printed at >= 11 pt, sections 1-8 fit in
5 pages (references and AI disclosure excluded).

Usage: python -I -X utf8 report/build_report.py [--browser PATH]
Inputs : report/report_src.html, report_assets/table_main_results.csv, table_normalization_C.csv, table_cost.csv,
         results_timing/end_to_end_latency.csv,
         report/figures/*.png (python report/make_report_figures.py)
Outputs: report/report.html, report/ECE6210_Final_Azammadova_Fataliyev_Guliyev.pdf
"""
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = ROOT / "report_assets"
PDF_NAME = "ECE6210_Final_Azammadova_Fataliyev_Guliyev.pdf"
MAX_PAGES = 5
CANDIDATES = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"]


def browser():
    if "--browser" in sys.argv:
        return sys.argv[sys.argv.index("--browser") + 1]
    for c in CANDIDATES:
        if Path(c).exists():
            return c
    for name in ("google-chrome", "chrome", "chromium", "chromium-browser", "msedge"):
        if shutil.which(name):
            return shutil.which(name)
    sys.exit("No Chromium browser found; pass --browser PATH")


def table(df):
    h = ["<table>", "<thead><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr></thead><tbody>"]
    h += ["<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False)]
    return "\n".join(h + ["</tbody></table>"])


def tables():
    m = pd.read_csv(ASSETS / "table_main_results.csv")
    c = pd.read_csv(ASSETS / "table_normalization_C.csv")
    main = pd.DataFrame({
        "Model": m["Model"],
        "LOSO": m["LOSO macro-F1"],
        "LOSO bal. acc.": m["LOSO bal. acc."],
        "LOSO, C\u2020": c["LOSO macro-F1, C"],
        "LCO": m["LCO macro-F1"],
        "Random split*": m["Random split macro-F1 (upper bound, not a result)"],
    })
    k = pd.read_csv(ASSETS / "table_cost.csv", dtype=str).fillna("")
    cost = pd.DataFrame({
        "Model": k["Model"], "Params": k["Parameters"], "Nodes": k["Tree nodes"],
        "Size (KB)": k["Size on disk (KB)"], "Train (s)": k["Training time (s)"],
        "ms/pred. (model)": k["ms per single prediction (model)"],
        "ms/pred. (pipeline)": k["ms per single prediction (pipeline)"],
    })
    lat = pd.read_csv(ROOT / "results_timing" / "end_to_end_latency.csv").set_index("model")
    rng = lambda v: f"{v.min():.1f}&ndash;{v.max():.1f}"
    fast = lat.loc[["logreg", "tree", "mlp"], "total_ms_median"]
    return {"{{TABLE_MAIN}}": table(main), "{{TABLE_COST}}": table(cost),
            "{{LAT_FEAT}}": rng(lat.features_ms_median), "{{LAT_FAST}}": rng(fast),
            "{{LAT_FOREST}}": f"{lat.loc['forest', 'total_ms_median']:.1f}"}


def check_fonts(src):
    sizes = [(float(v), u) for v, u in re.findall(r"font-size:\s*([\d.]+)\s*(pt|px|em|rem|%)", src)]
    bad = [f"{v}{u}" for v, u in sizes if u != "pt" or v < 11]
    if bad or re.search(r"<(small|sub|sup)\b", src):
        sys.exit(f"font rule violated (need >= 11pt, pt units only): {bad}")
    print(f"font check OK: {len(sizes)} font-size declarations, all >= 11pt")


def pages(pdf):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    n = len(doc)
    doc.close()
    return n


def effective_font_sizes(pdf):
    """Font size of every visible character as printed (font size x text/page transform), in pt."""
    import math
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw
    doc = pdfium.PdfDocument(str(pdf))
    sizes = {}
    m = raw.FS_MATRIX()
    for i in range(len(doc)):
        tp = doc[i].get_textpage()
        for k in range(raw.FPDFText_CountChars(tp.raw)):
            if raw.FPDFText_GetUnicode(tp.raw, k) <= 32:
                continue
            raw.FPDFText_GetMatrix(tp.raw, k, m)
            pt = round(raw.FPDFText_GetFontSize(tp.raw, k) * math.sqrt(abs(m.a * m.d - m.b * m.c)), 2)
            sizes[pt] = sizes.get(pt, 0) + 1
    doc.close()
    return dict(sorted(sizes.items()))


def render(html_path, pdf_path):
    exe = browser()
    with tempfile.TemporaryDirectory() as prof:
        cmd = [exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
               f"--user-data-dir={prof}", f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)
    if not Path(pdf_path).exists():
        sys.exit(f"browser did not write {pdf_path}")


def main():
    src = (HERE / "report_src.html").read_text(encoding="utf-8")
    check_fonts(src)
    out = src
    for k, v in tables().items():
        out = out.replace(k, v)
    assert "{{" not in out, "unfilled placeholder"
    full = HERE / "report.html"
    full.write_text(out, encoding="utf-8")
    pdf = HERE / PDF_NAME
    render(full, pdf)
    n_all = pages(pdf)
    eff = effective_font_sizes(pdf)
    print("effective font sizes in the PDF (pt: characters):", eff)
    if min(eff) < 10.95:
        sys.exit(f"text printed below 11 pt (smallest {min(eff)} pt): something is wider than the page")
    # content-only version: drop references + AI disclosure to count the graded pages
    body = re.sub(r'<section id="refs-and-ai".*?</section>', "", out, flags=re.S)
    tmp_html = HERE / "_content_only.html"
    tmp_pdf = HERE / "_content_only.pdf"
    tmp_html.write_text(body, encoding="utf-8")
    render(tmp_html, tmp_pdf)
    n_content = pages(tmp_pdf)
    tmp_html.unlink(); tmp_pdf.unlink()
    print(f"{pdf.name}: {n_all} pages in total; sections 1-8: {n_content} pages (limit {MAX_PAGES})")
    if n_content > MAX_PAGES:
        sys.exit("TOO LONG")


if __name__ == "__main__":
    main()
