"""Generate a resolved v3 override from the versioned animal2vec baseline."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .io import log, sha256


def configure(base, name, data, output, band, updates, workers, indexed, seed=17, checkpoint=None):
    if updates < 4 or updates % 4 or band not in (8000, 16000, 32000):
        raise ValueError("invalid duration or band")
    if not data.is_absolute() or not output.is_absolute():
        raise ValueError("absolute run paths required")
    cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
    root = output if checkpoint is None else checkpoint
    cfg["common"].update(seed=seed, all_gather_list_size=65536, log_interval=5 if updates <= 500 else 15,
                         tensorboard_logdir=str(output/"tensorboard"))
    cfg["task"].update(data=str(data), sample_rate=32000, min_sample_size=80000,
                       max_sample_size=80000, min_label_size=-1, with_labels=False,
                       window_ids=True, window_rate=band if indexed else 0)
    cfg["model"]["modalities"]["audio"]["sample_rate"] = 32000
    cfg["model"]["ema_anneal_end_step"] = updates
    cfg["dataset"].update(train_subset="pretrain", valid_subset="valid_0", num_workers=workers,
                          disable_validation=False, skip_invalid_size_inputs_valid_test=False,
                          fixed_validation_seed=42, validate_interval_updates=updates//4,
                          validate_interval=100000, max_tokens=320000,
                          max_tokens_valid=160000 if updates == 40 else 320000)
    cfg["optimization"].update(max_update=updates, max_epoch=100000, update_freq=[10])
    warm = max(1, updates//10)
    cfg["lr_scheduler"].update(max_update=updates, warmup_updates=warm,
                               lr_period_updates=updates-warm+1)
    # Do not create an extra multi-GB copy at every one-update smoke epoch.
    cfg["checkpoint"].update(save_dir=str(root/"checkpoints"), save_interval=100000,
                             save_interval_updates=updates//4, keep_interval_updates=1 if updates <= 500 else 8,
                             no_epoch_checkpoints=True)
    cfg["distributed_training"].update(distributed_world_size=2, distributed_num_procs=2,
                                        nprocs_per_node=2)
    if (cfg["model"]["depth"], cfg["model"]["clone_batch"], cfg["model"]["num_heads"],
            cfg["model"]["embed_dim"]) != (16, 3, 16, 1024):
        raise ValueError("unexpected architecture")
    text = "# @package _global_\n"+yaml.safe_dump(cfg, sort_keys=False)
    output.mkdir(exist_ok=True, parents=True)
    (root/"checkpoints").mkdir(exist_ok=True, parents=True)
    (output/"trace").mkdir(exist_ok=True)
    for f in (name, output/"resolved.yaml"):
        f.write_text(text, encoding="utf-8", newline="\n")
    log("configuration", updates=updates, indexed=indexed, band=band, base=sha256(base), config=sha256(name))
    return cfg


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("name", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("band", type=int)
    p.add_argument("updates", type=int)
    p.add_argument("--indexed", action="store_true")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--checkpoints", type=Path)
    args = p.parse_args()
    configure(args.base, args.name, args.data, args.out, args.band, args.updates, args.workers,
              args.indexed, checkpoint=args.checkpoints)
