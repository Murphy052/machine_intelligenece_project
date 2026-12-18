"""Single entry point: reproduce every number, table and figure in this repository.

    python run_all.py                      # everything (about 2.3 h on a 4-core / 8-thread desktop PC)
    python run_all.py --steps download     # only fetch + verify + extract the SWEAT dataset
    python run_all.py --steps v2,v3,assets # selected steps (earlier outputs must exist)
    python run_all.py --data-zip PATH      # use an already downloaded SWEAT.zip (md5 still checked)
    python run_all.py --list               # show steps and runtime estimates

Run it with the virtual-environment interpreter (Windows: .venv\\Scripts\\python run_all.py,
Linux/macOS: .venv/bin/python run_all.py). Every child script runs with this same interpreter,
in isolated mode (-I) and UTF-8 mode (-X utf8), with the repository root as working directory.
Console output of each step is saved to reports/ (file names below); timings to reports/run_all_timing.csv.
"""
import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = "https://zenodo.org/api/records/20181490/files/SWEAT.zip/content"
MD5 = "c8d3854ab7a8d9b03db5454607d21127"
RAW = ROOT / "data" / "raw"
PY = [sys.executable, "-I", "-X", "utf8"]

# name: (estimated minutes, [(command args, log file or None)], description)
# Estimates = minutes measured in a clean run (135.8 min in total for all steps except 'timing') on a desktop PC
# with an Intel Core i7-4790 (4 cores / 8 threads), rounded up.
STEPS = {
    "download": (6, [], "download SWEAT.zip from Zenodo record 20181490, verify md5, extract to data/raw/"),
    "inspect": (15, [(["scripts/inspect_data.py", "data/raw", "reports"], "reports/inspect_output.txt"),
                     (["scripts/inspect_followup.py", "data/raw", "reports"], "reports/followup_output.txt")],
                "dataset inspection behind DATA_REPORT.md"),
    "preprocess": (2, [(["src/preprocess.py", "data/raw/raw_data", "data/processed"], "reports/preprocess_output.txt")],
                   "unpadded 1 s series -> data/processed/, data/run_table.*"),
    "sanity": (1, [(["scripts/sanity_check_preprocess.py", "data/raw/preprocessed_data", "data/processed",
                     "data/run_table.parquet"], "reports/sanity_check_output.txt")],
               "compare with the authors' preprocessed_data"),
    "features": (1, [(["src/features.py", "data/processed", "data/run_table.parquet", "data/features.parquet"],
                      "reports/features_output.txt")], "30 per-run features -> data/features.parquet"),
    "test": (1, [(["-m", "pytest", "-q", "-p", "no:cacheprovider"], "reports/pytest_output.txt")], "split tests"),
    "pipeline": (1, [(["scripts/pipeline_report.py"], "reports/pipeline_output.txt")],
                 "durations, fold class counts, server dependence (PIPELINE_REPORT.md)"),
    "v1": (45, [(["scripts/run_baselines.py"], "reports/run_baselines_log.txt"),
                (["scripts/summarize_results.py"], None)], "baselines -> results/ (RESULTS_REPORT.md)"),
    "v2": (40, [(["scripts/run_v2.py"], "reports/run_v2_log.txt"),
                (["scripts/summarize_v2.py"], None)], "server-grouped inner CV, norm C, class weights -> results_v2/"),
    "v3": (30, [(["scripts/run_v3_calibration.py"], "reports/run_v3_calibration_log.txt"),
                (["scripts/run_v3_seeds.py"], "reports/run_v3_seeds_log.txt"),
                (["scripts/summarize_v3.py"], None)], "calibration size/mix, seeds, paired tests, figures/ -> results_v3/"),
    "assets": (1, [(["scripts/make_report_assets.py"], "reports/report_assets_output.txt")],
               "final tables and figures -> report_assets/"),
    "timing": (2, [(["scripts/time_end_to_end.py"], "results_timing/end_to_end_latency_log.txt")],
               "end-to-end latency: 30 features + prediction per run -> results_timing/"),
}


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(target, size=328762402, attempts=8):
    """Download URL to target; on a dropped connection, resume from the partial file (HTTP Range)."""
    tmp = target.with_suffix(".part")
    print(f"downloading {URL} ({size / 1e6:.0f} MB) ...", flush=True)
    for attempt in range(1, attempts + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        if have >= size:
            break
        req = urllib.request.Request(URL, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:  # server ignored the range: start over
                    have = 0
                with open(tmp, "ab" if have else "wb") as f:
                    last = have * 10 // size
                    while chunk := r.read(1 << 20):
                        f.write(chunk); have += len(chunk)
                        if have * 10 // size > last:
                            last = have * 10 // size; print(f"  {last * 10}%", flush=True)
        except (OSError, urllib.error.URLError) as e:  # includes ssl.SSLError and timeouts
            print(f"  attempt {attempt} interrupted at {have / 1e6:.0f} MB: {e}; retrying in 10 s", flush=True)
            time.sleep(10)
    if not tmp.exists() or tmp.stat().st_size != size:
        sys.exit("download failed after retries; download SWEAT.zip manually from "
                 "https://zenodo.org/records/20181490 and run: python run_all.py --data-zip PATH")
    tmp.replace(target)


def download(data_zip=None):
    RAW.mkdir(parents=True, exist_ok=True)
    target = RAW / "SWEAT.zip"
    if data_zip:
        src = Path(data_zip).resolve()
        if src != target.resolve():
            shutil.copyfile(src, target)
    elif not target.exists() or md5sum(target) != MD5:
        fetch(target)
    got = md5sum(target)
    if got != MD5:
        sys.exit(f"md5 mismatch for {target}: got {got}, expected {MD5}. Delete it and retry.")
    print("md5 OK:", got)
    if (RAW / "raw_data").is_dir() and (RAW / "preprocessed_data").is_dir():
        print("already extracted:", RAW)
        return
    with zipfile.ZipFile(target) as z:
        for m in z.infolist():  # refuse paths that would escape data/raw/
            dest = (RAW / m.filename).resolve()
            if RAW.resolve() not in dest.parents and dest != RAW.resolve():
                sys.exit(f"unsafe path in zip: {m.filename}")
        z.extractall(RAW)
    print("extracted to", RAW)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="all", help="comma-separated step names, or 'all'")
    ap.add_argument("--data-zip", help="path to an already downloaded SWEAT.zip")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    steps = list(STEPS) if a.steps == "all" else [s.strip() for s in a.steps.split(",")]
    bad = [s for s in steps if s not in STEPS]
    if bad or a.list:
        for k, (m, _, d) in STEPS.items():
            print(f"  {k:10s} ~{m:3d} min  {d}")
        print(f"  total      ~{sum(m for m, _, _ in STEPS.values())} min")
        sys.exit(f"unknown steps: {bad}" if bad else 0)
    est = sum(STEPS[s][0] for s in steps)
    print(f"steps: {', '.join(steps)} | estimated runtime ~{est} min ({est / 60:.1f} h) on a 4-core / 8-thread desktop PC (Intel i7-4790)", flush=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    timing = []
    t_all = time.time()
    for s in steps:
        t0 = time.time()
        print(f"\n=== {s}: {STEPS[s][2]} (estimate ~{STEPS[s][0]} min)", flush=True)
        if s == "download":
            download(a.data_zip)
        for args, log in STEPS[s][1]:
            print("   $ python", " ".join(args), f"> {log}" if log else "", flush=True)
            if log:
                (ROOT / log).parent.mkdir(parents=True, exist_ok=True)
            with (open(ROOT / log, "w", encoding="utf-8") if log else open(os.devnull, "w")) as out:
                r = subprocess.run(PY + args, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                if log:
                    print((ROOT / log).read_text(encoding="utf-8")[-3000:])
                sys.exit(f"step {s} failed: {' '.join(args)} (exit {r.returncode})")
        dt = (time.time() - t0) / 60
        timing.append({"step": s, "minutes": round(dt, 1), "estimate_min": STEPS[s][0]})
        print(f"    done in {dt:.1f} min", flush=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    with open(ROOT / "reports" / "run_all_timing.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "minutes", "estimate_min"]); w.writeheader(); w.writerows(timing)
    print(f"\nall done in {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
