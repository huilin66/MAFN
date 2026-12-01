# Experiment scripts

Each experiment has an independent Bash entry point. Run them from the
repository root or from another directory; each script resolves and switches
to the repository root before invoking its own training or evaluation command.

- `exp01_city_all_models.sh`: EXP-01, train all selected models on the geographically disjoint Beijing-train/Wuhan-validation split.
- `exp01_city_unet.sh`: standalone U-Net run for the forward city split, useful when validating the split or preprocessing independently.
- `exp02_capacity_control.sh`: EXP-02, the larger-backbone 1B (Small/Base/Large), 2B (Small/Base), and 3B-Small supplemental BW runs.
- `exp03_repeatability.sh`: EXP-03, the 1B--4B branch-count chain and the 4B MSCM/MAFN comparisons for two additional seeds (12 runs).
- `exp04_pmrg_evidence.sh`: EXP-04, direct MSCM gate visualization and branch-level missing/noisy-stream evaluation using the existing 4B BW checkpoints (inference only).
- `exp05_cmx.sh`: EXP-05, the CMX-adapted two-stream baseline on BW and AB.
- `exp06_msi_branch_control.sh`: EXP-06, the non-overlapping `RGB | NIR | SAR | HSI` four-branch control for the overlapping MSI split.
- `exp10_city_all_models.sh`: EXP-10, train the same selected models on the reversed Wuhan-train/Beijing-validation split and run full-scene Beijing inference; this reverse-direction experiment is launched separately from `exp_add.sh`.
- `exp12_efficiency_benchmark.sh`: EXP-12, unified Params/FLOPs/FPS benchmark for every paper row in one environment (no checkpoints or datasets required; results land in `benchmark/`).
- `smoke_test_all.sh`: runs the smoke variant of EXP-01--04 and EXP-06; training commands override only `--iters 100`, while EXP-04 keeps its inference conditions. All smoke checkpoints, logs, evaluation outputs, and GPU-memory records are stored below the independent `smoke_test/` folder.

The smoke artifact layout is:

```text
smoke_test/
  exp01/   # city-split checkpoints and logs
  exp02/   # checkpoints and logs
  exp03/   # checkpoints and per-run logs
  exp04/   # evaluation outputs
  exp06/   # checkpoints and logs for the MSI branch-control smoke run
  gpu_memory.csv
  gpu_memory_summary.json
```

After EXP-03 finishes, generate the paired statistics with:

```bash
python tools/summarize_exp03.py
```

The root-level `exp_add.sh` is only the sequential dispatcher. It contains one
command per prepared experiment.

Run smoke tests independently with:

```bash
bash scripts/smoke_test_all.sh
```

## Resuming interrupted runs

Every training experiment script (`exp01`, `exp01_city_unet`, `exp02`, `exp03`,
`exp05`, `exp06`, `exp10`) accepts a
`--resume` flag. When it is set, each `train.py` call automatically resumes
from the **latest `iter_*` checkpoint** already present in that run's
`--save_dir` (via `scripts/resume_helpers.sh::latest_iter_ckpt`). Runs with no
existing checkpoint simply start from scratch. EXP-04 is inference-only, so it
accepts `--resume` but ignores it.

Resume targets an `iter_NNNN` directory (not `best_model`): PaddleSeg parses
the starting iteration from the trailing number of the directory name, which is
also why a run saved only under `best_model/` must be restarted from scratch.

```bash
# resume every core experiment (exp01-06) from their latest checkpoints
bash exp_add.sh resume          # same as: bash exp_add.sh --resume

# resume a single experiment from its latest checkpoints
bash scripts/exp01_city_all_models.sh --resume
bash scripts/exp01_city_unet.sh --resume
bash scripts/exp02_capacity_control.sh --resume
bash scripts/exp03_repeatability.sh --resume
bash scripts/exp04_pmrg_evidence.sh --resume
bash scripts/exp05_cmx.sh --resume
bash scripts/exp06_msi_branch_control.sh --resume
bash scripts/exp10_city_all_models.sh --resume
```

`--smoke` and `--resume` can be combined (e.g. `--smoke --resume`); smoke runs
then resume their own `smoke_test/...` checkpoints.
