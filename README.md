# Cross-datacenter pipeline compression

This repository contains the public reproducibility data and code.
The original submission files and legacy results are retained. Revision data
are stored separately under `revision_20261212` and the AWS December 6 session.

## Installation and launch

The original launcher, Dockerfile and compression patch are retained at the
root. `codec_revision/` contains the extended codec implementation (NVFP4
stochastic rounding on the backward path, U8H and tensorwise INT8), its license,
installer, container launcher, microbenchmark and CPU tensor-analysis code.
These are source files, not a claim that the original launcher can be run
unchanged for the new codec; configure datasets, device IDs, paths, network and
credentials on your own hosts. The original training environment is not bundled.
The container launcher expects this directory mounted at /pp in the extended
SDP4Bit environment. The scripts in codec_revision do not bundle model weights
or captured tensors.

## Reproduce revision results (CPU)

From the repository root:
```sh
python3 analysis/revision_tables.py
python3 analysis/wan_table.py
```
Both use Python standard-library statistics. The first creates
`results/tables/revision_{sweep,sweep_runs,eval,seed_gaps,shape}.csv`.
Use `--require-complete` for the final release; it rejects a missing latency
sweep rather than fabricating values. The historical `analysis/paired_eval.py`
and `analysis/sweep_tables.py --legacy` are retained for original submission
tables.

| Evidence | Source directory | Method |
|---|---|---|
| Revised DEV timing, S1/S2 | results/sweep/revision_20261212/cells/ | 20 logged 10-step windows per run; median of last 15; arithmetic mean of two session medians; within-session range = 100*(max-min)/median |
| Historical DEV timing | results/sweep/lat0_4070s, lat30_4070s, early_* | Original runs, retained separately; not pooled with revised S1/S2 |
| New delayed NVFP4-SR and controls | same revision cells directory | 14 measured additional runs; no synthetic data |
| Re-evaluation and three-seed gaps | results/reeval/revision_20261212/ | Final 640 logged evaluation iterations per split; paired differences by logged iteration; seed 2 FP8 rerun used for revised three-seed analysis |
| AWS timing | results/aws/session_20261206/ | Six runs, last 15 windows, with baseline repeat |
| Separate shape verification | results/shape_check/revision_20261212/ | Four asymmetric runs; forward/reverse iperf3 and ping measured separately from S1/S2; not concurrent with training |
| Codec and captured-tensor aggregate diagnostics | results/microbench/revision_20261212/ | RTX 4070 Super microbenchmark and aggregate per-tensor statistics; not raw activation dumps |

The DEV revision includes 106 completed cells: 92 S1/S2 runs and 14 delayed
new-image runs (10 NVFP4-SR and 4 NVFP4 controls). Netem delay 30 ms is egress delay on each host, not
30 ms end-to-end RTT. The old reference summary includes original timings and
two repeats; its three-run medians are not the revised mean of two repeats.
The separate shape check is asymmetric and must not be used as contemporaneous
iperf3 measurements of S1/S2.

New logs are publication-safe extracts: measured timing windows, skipped/NaN
counts, qdisc lines with hosts identified by rank, and exact EVAL_ITER values.
Source Git blob hashes identify the original private evidence. They are not
links to public raw logs. Evaluation rows are 640 recorded iterations per
split, not 640 proven independent observations: the test split may be cycled.
The iteration-based SE/CI columns are naive descriptive estimates; verify the
sampling protocol before interpreting them as independent-sample uncertainty.
Three-seed intervals use sample SD and Student t with two degrees of freedom.

## Not included

Preprocessed corpus, model checkpoints, raw activation/gradient dumps,
training-loss curves, or cloud credentials. The source corpus is OpenWebText.
A seed reproduces a run only on the same GPU model. Public release must follow
a final data/metadata review; the private source repository is not the public
release.
