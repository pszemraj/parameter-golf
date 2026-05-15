# Parameter Golf Core/Amplifier Fork

This branch is focused on a non-transformer Core/Amplifier language model:
frozen statistical structure plus a small recurrent controller. The root path
does not preserve the upstream transformer baseline, MLX baseline, or historical
`records/` archive; those can be recovered from git history if needed.

## Maintained Path

- `train_gpt.py`: root K7 Core/Amplifier entrypoint for final timed training
- `train_core_amplifier.py`: maintained trainer
- `inspect_model.py`: frozen spec builder and inspector
- `core_amplifier_lm/`: model, spec, config, scan backend, and experiment code
- `scripts/run_5090_final3day_frontier_batch.sh`: staged final-three-day batch
- `scripts/run_5090_trigram_geometry_matrix.sh`: geometry matrix launcher
- `scripts/run_5090_trigram_aligned_geometry_screen.sh`: one geometry screen
- `scripts/run_5090_adaptive_closeout.sh`: bounded adaptive closeout, finalist
  gates, and follow-up probes
- `tools/plan_5090_adaptive_closeout.py`: reads summaries and emits bounded
  next-step commands
- `tools/run_coreamp_phasesweep_trial.py`: phasesweep trial adapter for
  closeout/preflight runs
- `experiments/protocols/coreamp_closeout_5090.yaml`: local 5090 closeout
  suite
- `experiments/protocols/coreamp_h100_portability.yaml`: fresh-host H100
  portability suite

Current planning docs:

- [docs/5090_final_week_plan.md](docs/5090_final_week_plan.md)
- [docs/5090_shape_reassessment.md](docs/5090_shape_reassessment.md)

## Local Environment

Use the local `train` conda env for Python commands:

```bash
conda run -s --name train python -m pytest -q
```

The local dataset path used by the 5090 protocol is:

```text
data/datasets/fineweb10B_sp1024
```

Check shard coverage before long cached builds:

```bash
conda run -s --name train python tools/check_dataset_shards.py \
  data/datasets/fineweb10B_sp1024 \
  --expected-train-files 195 \
  --expected-val-files 1 \
  --expected-train-tokens 19473201340 \
  --expected-val-tokens 62021846
```

## Current Candidate

Current local finalist:

```text
blocks0_d128_l5_i512
trigram_top_k=7
seq_len=2048
bptt_chunks=2
train_gpt.py wallclock cap=570 seconds with 45 second warmdown
seed=1337
full_val_bpb=1.9499987725
artifact_estimate_bytes~=14,916,000
```

`train_gpt.py` defaults to the K7 finalist contract for fresh root builds. It
uses all visible CUDA devices by spawning `torchrun` unless already launched
under `torchrun`; set `COREAMP_AUTO_TORCHRUN=0` for a deliberate single-process
debug run.

The active finalist/preflight commands are in
[docs/5090_final_week_plan.md](docs/5090_final_week_plan.md#active-commands).

Tiny local smoke for the adaptive closeout runner:

```bash
bash scripts/run_5090_adaptive_closeout.sh \
  --smoke-test \
  --run-id smoke_check \
  --no-run-benchmark \
  --stop-after k4 \
  --count-workers 1
```

phasesweep closeout configs are run from an activated Python environment:

```bash
python -m pip install "phasesweep[wandb] @ git+https://github.com/pszemraj/phasesweep.git"
phasesweep validate experiments/protocols/coreamp_closeout_5090.yaml
phasesweep run experiments/protocols/coreamp_closeout_5090.yaml --dry-run
phasesweep run experiments/protocols/coreamp_closeout_5090.yaml
```

## Guardrails

Maintained 5090 runs are expected to keep:

- `SCAN_BACKEND=auto`
- `TORCH_BLAS_PREFER_CUBLASLT=1`
- `COMPILE=0`
- `GRADIENT_CHECKPOINTING=0`
- no `SPEC_MAX_TOKENS` / `DATA_MAX_TOKENS` cap
- W&B project `pg-core-amp` for real ablations
- seed `1337`; do not run seed replication as a normal challenge workflow

Do not silently fall back to slower scan backends, approximate BPB, capped spec
builds, or transformer-like token-token mixing on maintained competition paths.

New launcher work should pass experiment protocol through typed CLI arguments
to `tools/run_core_amp_sweep.py`. Keep environment variables for process-local
controls such as `CUDA_VISIBLE_DEVICES`, `TORCH_BLAS_PREFER_CUBLASLT`,
`WANDB_MODE`, and `PYTHON`; do not add new protocol fields as ambient shell
state.

## Checks

```bash
bash -n scripts/5090_common.sh scripts/run_5090_final3day_frontier_batch.sh \
  scripts/run_5090_trigram_geometry_matrix.sh \
  scripts/run_5090_trigram_aligned_geometry_screen.sh \
  scripts/run_5090_adaptive_closeout.sh

conda run -s --name train python -m py_compile \
  train_gpt.py inspect_model.py train_core_amplifier.py \
  core_amplifier_lm/*.py tools/*.py tests/*.py

conda run -s --name train pytest -q
```
