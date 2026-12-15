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
| Historical DEV timing (superseded) | results/sweep/lat0_4070s, lat30_4070s, early_* | Original runs, retained separately for transparency; superseded by revised S1/S2, not pooled with them |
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

## Training curves and MA1000 (seed 1234)

All five complete 30,000-step DEV runs (BF16 baseline, FP8, INT8, NVFP4 and
NVFP4-SR with stochastic rounding on the backward path) are included as
measured scalar CSVs under `results/training/revision_20261212/`:

- `training_loss_step10.csv`: 3,000 logged ten-step mean losses per codec, at
  steps 10, 20, ..., 30,000 (15,000 measured values).
- `validation_loss_step500.csv`: 60 intermediate validation losses per codec
  at steps 500, ..., 30,000, each from the original 20-iteration evaluation
  (300 values). These are not the final 640-iteration re-evaluations.
- `training_loss_step1.csv`: all 30,000 original TensorBoard `lm loss` scalar
  values per codec (150,000 values, exact binary32 values written as decimals);
  no interpolation, reconstruction from step-10 averages, or synthetic data.
- `source_manifest.csv`: original run names and SHA-256 of the underlying
  stdout and TensorBoard files. Only scalar extracts, not the full raw event
  files, are distributed.

Reproduce the figures and the distinct trailing-MA1000 sensitivity check:

```sh
python3 analysis/rebuild_loss_figures.py --output reproduced_figures
python3 analysis/compute_ma1000_threshold.py
```

The figure script needs NumPy and Matplotlib; the MA1000 script uses only
the Python standard library. The left training panel uses a trailing
100-step mean of ten recorded ten-step means; the gap panel uses
non-overlapping 100-step differences against BF16 at the original block
left-edge x coordinates. The right panel uses the recorded validation
values without smoothing. The MA1000 target is the NVFP4 trailing MA1000
at step 30,000 (3.3932423825263975). The CSV
`results/tables/step5_ma1000_threshold.csv` reports first crossing and
first crossing sustained to step 30,000. This is a training-loss
sensitivity analysis, not the 20-iteration validation time-to-target
or a substitute for the final reevaluation. The optional
`analysis/extract_training_loss.py` extracts the three CSVs from the
original private run folders if those raw logs are available.

## Superseded measurements (retained for transparency)

- The 70 historical sweep logs in `results/sweep/early_lat0/`,
  `early_lat30/`, `lat0_4070s/` and `lat30_4070s/` are **superseded**
  for the revised performance tables by the symmetric two-session sweep.
  Separate asymmetric shape checks document the differences between the
  historical and revised shaping regimes. Do not pool these historical
  measurements with the revised ones.
- The interrupted historical FP8 seed-2 training run (resumed from the
  step-5,000 checkpoint) is **superseded** by the uninterrupted FP8 seed-2
  rerun. `results/training/superseded/seed2_fp8_interrupted.log` preserves
  the chronological original training/validation output lines, including
  repeated steps and two rollback markers; this is a sanitized extract,
  not full raw stdout. The historical final reevaluation remains at
  `results/reeval/reeval-fp8-seed2.txt` and
  `results/reeval/revision_20261212/fp8-2-historical.csv`.
  Revised seed statistics use `fp8-2-rerun.csv`.

## Additional evaluation and diagnostic evidence

`results/reeval/revision_20261212/test_index_evidence.txt` contains exact
sanitized excerpts of the final reevaluation dataset-index logs: global
batch size 16, 640 evaluation iterations, 10,240 evaluated samples per
split, and a test index built with three corpus epochs. The test split
is sampled more than once; this does not establish exactly three complete
passes during evaluation. Test iteration-level SE/CI are descriptive
naive estimates, not intervals for independent draws.

The aggregated tensor diagnostics in
`results/microbench/revision_20261212/captured_tensor_statistics.txt`
include cosine similarity (mean, sample SD, n=32) for six codecs at
steps 1,000 and 30,000, in both forward and backward directions, and
in the separate synthetic Gaussian check.

## Not included

Preprocessed corpus, model checkpoints, raw activation/gradient dumps,
full TensorBoard event files, or cloud credentials. The source corpus is OpenWebText.
A seed reproduces a run only on the same GPU model. The private source repository is not the public release.
