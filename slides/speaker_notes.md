# Speaker notes — ECE 6210 Group 8 (10-minute limit)

Target: **9:40** total, leaving 20 s of slack. Three parts of about 3:15 each.
All three team members present, one part each.

| Part | Presenter | Slides | Time |
|---|---|---|---|
| 1 | Fagan Fataliyev | 1–4 (title, problem, data, methods) | 3:15 |
| 2 | Aysu Azammadova | 5–7 (validation, results, per server) | 3:15 |
| 3 | Ismayil Guliyev | 8–12 (normalization C, cost, limitations, contributions, AI disclosure) | 3:10 |

Every number below appears in `report_assets/` or in the result files; do not round them differently on camera.

---

## Part 1 — Fagan Fataliyev (3:15)

**Slide 1 · Title (0:15)**
- Introduce the team and the question in one sentence: can we tell whether a job is CPU-, memory- or disk-bound on a machine the model has never seen?

**Slide 2 · Problem (1:00)**
- Why it matters: schedulers place and size jobs by the resource they stress.
- Task: one benchmark run's per-second measurements in, one of three classes out.
- The catch: machines differ (4 to 128 hardware threads, 8 to 512 GiB RAM), so raw metrics shift with the machine.
- The question: train on 4 servers, test on the 5th.
- Change since the midterm: we planned 5,250 runs; the published data has 4,759 usable runs. The planned perf-counter backup runs were not needed, because SWEAT already provides labeled runs for all three classes, so they were not collected.

**Slide 3 · Data (1:05)**
- SWEAT, Zenodo record 20181490: 5 servers, 35 benchmark configurations (sysbench, stress-ng, fio and others).
- 4,759 runs: 2,790 CPU, 709 memory, 1,260 disk; 159 server × configuration combinations. Point at Infra-D on the plot: only 60 disk runs.
- Cleaning: the authors pad short runs with copies of the last value plus noise; 7.8% of their rows are synthetic and tied to a few configurations. We rebuilt the series from the raw files without padding. We also dropped 7 garbled rows and fixed 205 energy spikes.
- Features: mean, max and std of 10 per-second columns = 30 features.

**Slide 4 · Methods (0:55)**
- Baseline: always predict CPU.
- Four scikit-learn models: logistic regression (93 parameters), a decision tree, a random forest with 200 trees, and a small MLP. Small fixed grids, fixed seeds.
- Key observation: for 23 of 30 features the server explains more variance than the class.
- So: A = no normalization (main result). C = each server standardized with its own unlabeled data. C needs a batch from the new server, so we always report it separately.
- Hand over: "How we validate decides what these numbers mean."

## Part 2 — Aysu Azammadova (3:15)

**Slide 5 · Validation and leakage (1:15)**
- Same forest, three splits: 0.987 on a random split, 0.753 leave-config-out, 0.570 leave-one-server-out.
- Why the random split is so high: the 30 near-identical repeats of a configuration land on both sides, so the model recognizes them. It is an upper bound, not a result.
- Leave-one-server-out is primary. Hyperparameters are chosen by an inner loop over the 4 training servers only. Our first inner loop grouped by configuration and overstated accuracy (MLP 0.719 inner vs 0.415 test).
- 13 unit tests guarantee no run, server or configuration is on both sides. Macro-F1, because 59% of runs are CPU.

**Slide 6 · Results table (1:00)**
- Read the LOSO column: every model beats the 0.248 baseline on average.
- But the server-to-server spread (std 0.19–0.23) is larger than the gaps between models, so we do not rank models.
- With 5 servers, the smallest possible sign-flip p is 0.0625: everything is descriptive.

**Slide 7 · Per server (1:00)**
- Each dot is one held-out server.
- Infra-D: 74% CPU and only 60 disk runs. Logistic regression (0.124) and the MLP (0.148) fall below the baseline (0.283).
- Infra-E, the 4-thread machine: the forest gets none of its 480 CPU runs right.
- Memory is the weakest class for most models; the forest calls 39% of memory runs CPU.
- Hand over: "The obvious fix is to normalize per server."

## Part 3 — Ismayil Guliyev (3:10)

**Slide 8 · Normalization C (1:00)**
- With C, the MLP goes 0.458 → 0.667 and logistic regression 0.452 → 0.636; the tree and forest barely move.
- Honest caveats: averaged over seeds, the MLP improves on 4 of 5 servers, not all 5.
- C needs about 30 or more unlabeled runs (show the k axis) and a representative class mix. A disk-only batch of 30 drops the MLP to 0.425, below no normalization.

**Slide 9 · Cost (0:45)**
- Read both latency columns: model only, and with the pipeline.
- The forest: about 1.9 MB and 13.8 ms per prediction. The tree: 3.0 KB and 0.13 ms. The MLP: 90 KB and 0.27 ms.
- Everything trains in under 5 s. For a 5-minute run, prediction time does not matter. The forest's extra cost buys no reliable accuracy gain under leave-one-server-out.

**Slide 10 · Limitations and next steps (0:45)**
- Five servers, one atypical. Synthetic benchmarks. C needs data from the new server. Whole-run decisions only.
- Next: more servers, normalization by hardware specs, early classification, the perf-counter runs.

**Slide 11 · Contributions (0:15)**
- Read the three contribution sentences from the slide (one per team member).

**Slide 12 · AI use disclosure (0:25)**
- Name the tools and what they affected: Claude for planning, review and drafting; Claude Code for code, experiments and first drafts. No other AI tools were used.
- Close: "All numbers come from code in our repository, reproducible with `run_all.py`. Thank you."
