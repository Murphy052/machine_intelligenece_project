# Video script — ECE 6210 Group 8 (target 9:40, limit 10:00)

Spoken text, about 130 words per minute. Bracketed items are for the team to fill in. Numbers match `report_assets/`.

---

## Part 1 — Fagan Fataliyev (≈ 3:15)

**[Slide 1]** Hi, we are Aysu Azammadova, Fagan Fataliyev and Ismayil Guliyev, ECE 6210 Group 8. Our question: can a model tell whether a job is CPU-, memory- or disk-intensive on a server it has never seen?

**[Slide 2]** Schedulers place jobs by the resource they stress. Two CPU-bound jobs should not share a core, and a disk-bound job is limited by its storage. We take one benchmark run, look at its per-second system measurements, and predict one of three classes. The hard part is that machines differ, from 4 to 128 hardware threads and from 8 to 512 GiB of memory, so the raw numbers shift with the machine. So our real question is: if we train on four servers, how well do we do on the fifth? One change since the midterm: we planned for 5,250 runs, but the published data has 4,759 usable runs. We had also planned backup runs with performance counters, but SWEAT already provides labeled runs for all three classes, so they were not needed and we did not collect them.

**[Slide 3]** We use the public SWEAT dataset: five servers, 35 benchmark configurations from tools like sysbench, stress-ng and fio, and 4,759 runs: 2,790 CPU, 709 memory and 1,260 disk. Note Infra-D here: it has only 60 disk runs. The authors' preprocessing pads short runs with copies of the last value plus noise; 7.8 percent of their rows are synthetic, and they come from a few configurations, which could leak the label. So we rebuilt the one-second series from the raw files without padding. We also removed 7 garbled rows and fixed 205 energy spikes. From 10 per-second columns we take the mean, max and standard deviation: 30 features per run.

**[Slide 4]** Our baseline always predicts CPU. We compare four scikit-learn models: logistic regression with 93 parameters, a decision tree, a random forest with 200 trees, and a small neural network. One observation shaped everything: for 23 of the 30 features, the server explains more of the variance than the class does. So we report two settings. A, with no normalization, is our main result. C standardizes every server with its own unlabeled data. C needs a batch of runs from the new server, so we always keep it separate. How we validate decides what these numbers mean, and that is next.

## Part 2 — Aysu Azammadova (≈ 3:15)

**[Slide 5]** Here is the same random forest under three splits. On a random split it scores 0.987 macro-F1. Holding out whole configurations, 0.753. Holding out a whole server, 0.570. The random split is so high because each configuration is repeated 30 times, and those near-identical repeats land on both sides, so the model just recognizes them. We treat it as an upper bound, not a result. Leave-one-server-out is our primary test. Hyperparameters are chosen only inside the four training servers, using an inner leave-one-server-out loop. Our first version grouped the inner loop by configuration and was too optimistic: 0.719 inside versus 0.415 on the test server for the MLP. Thirteen unit tests check that no run, server or configuration appears on both sides. We use macro-F1 because 59 percent of runs are CPU.

**[Slide 6]** Under leave-one-server-out, every model beats the 0.248 baseline on average. But the spread from one server to the next, a standard deviation of 0.19 to 0.23, is bigger than the differences between models, so we do not claim a ranking. And with only five servers, the smallest possible p-value of an exact paired test is 0.0625, so every comparison here is descriptive.

**[Slide 7]** Each dot is one held-out server. Infra-D is 74 percent CPU with only 60 disk runs; logistic regression and the MLP drop to 0.124 and 0.148, below the baseline of 0.283. On Infra-E, a 4-thread machine, the forest gets none of its 480 CPU runs right. Across the board, memory is the weakest class for most models; the forest labels 39 percent of memory runs as CPU. The obvious fix is to normalize per server.

## Part 3 — Ismayil Guliyev (≈ 3:10)

**[Slide 8]** With normalization C, the MLP goes from 0.458 to 0.667 and logistic regression from 0.452 to 0.636; the tree and forest barely change. But there are conditions. Averaged over five seeds, the MLP improves on four of five servers, not all five. C needs about 30 or more unlabeled runs from the new server, and a realistic class mix: if the batch is only disk runs, the MLP drops to 0.425, worse than no normalization.

**[Slide 9]** On cost, the table shows latency for the model alone and with the full pipeline. The forest is about 1.9 megabytes and 13.8 milliseconds per prediction; the tree is 3 kilobytes and 0.13 milliseconds; the MLP 90 kilobytes and 0.27 milliseconds. Everything trains in under five seconds, and for a five-minute run prediction time does not matter. Under leave-one-server-out, the forest's extra cost buys no reliable accuracy gain.

**[Slide 10]** Limitations: only five servers, with one atypical server driving most large effects. Synthetic benchmarks, where real jobs are mixed. Normalization C needs data from the new machine. And we only classify whole runs. Next we would add servers, normalize by known hardware specs, try early classification, and collect the planned perf-counter runs.

**[Slide 11]** Fagan Fataliyev built the data pipeline (preprocessing without padding, features, splits and leakage tests) and set up the repository and README. Aysu Azammadova trained and evaluated the models (baselines, normalization experiments, seed and paired comparisons) and measured their cost. Ismayil Guliyev wrote the report, slides and video script, and analyzed the results and limitations.

**[Slide 12]** We used Claude for planning, reviewing our reports and drafting text, and Claude Code to write and run the code and draft the report and slides. No other AI tools were used. Every number we showed comes from code in our repository and can be reproduced with `run_all.py`. Thank you.
