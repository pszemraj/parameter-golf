# Local experiment storage

This checkout keeps model weights, frozen specs, quantized exports, tokenizers,
run configurations, and compact result summaries in their original locations.
Detailed histories are compressed locally rather than committed to Git.

## Checkpoints

Optimizer state was removed from the existing `final.pt` and `checkpoint_*.pt`
files on 2026-12-06. Each retains its `step` and `model` fields, with model
tensors preserved byte-for-byte. These files remain usable for analysis and
inference; the trainer's `--resume` path requires the removed optimizer state.
Frozen `spec.pt` files and `final_trainable.int8.ptz` exports were left intact.

## Archived histories

The archives live in `local-scratch/study-archives-2026-12-06/` on this machine.
They are ignored by Git and are not included in a fresh clone.

| Archive | Contents |
| --- | --- |
| `5090_architecture.7z` | Architecture-run histories |
| `5090_controller.7z` | Controller-run histories |
| `5090_schedule.7z` | Schedule-run histories |
| `5090_schedule_retune.7z` | Schedule-retuning histories |
| `5090_structure.7z` | Structure-run histories |
| `5090_temporal.7z` | Temporal-run histories |
| `support-logs.7z` | Root `logs/` and the local W&B project audit |

The six experiment archives contain each family's W&B directories, `train.log`,
`metrics.jsonl`, and detailed `diagnostics.json` files. Run configs,
`run_metadata.json`, `run_results.json`, and compact summaries remain unpacked.
Extract a family's archive before running tools that need its metric history.

With 7-Zip installed, run these commands from the repository root:

```bash
7z l local-scratch/study-archives-2026-12-06/5090_architecture.7z
7z x local-scratch/study-archives-2026-12-06/5090_architecture.7z -o. \
  '-xr!debug-core.log'
```

Extraction restores the original relative paths. The command skips W&B
`debug-core.log` aliases to external cache files; run histories and other logs
are restored. Substitute another archive name to restore a different family
or the support logs.

## Rebuildable data cache

The 51.2 GB `.mmap_cache/` under `data/datasets/fineweb10B_sp1024/` was removed.
All original training and validation shards remain. The trainer rebuilds its
flattened int32 cache from those shards when needed.
