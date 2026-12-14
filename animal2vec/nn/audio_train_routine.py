#!/usr/bin/env python3 -u
# Copyright (c) Max Planck Institute of Animal Behavior
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Train a new model on one or across multiple GPUs.
"""

import argparse
import importlib
import logging
import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

# We need to setup root logger before importing any fairseq libraries.
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=os.environ.get("LOGLEVEL", "INFO").upper(),
    stream=sys.stdout,
)
logger = logging.getLogger("animal2vec.hydra_train")
import animal2vec.nn as nn
import torch

import numpy as np
from packaging import version
from omegaconf import DictConfig, OmegaConf
from itertools import chain
from fairseq import checkpoint_utils, options, quantization_utils, tasks, utils
from fairseq.data import data_utils, iterators
from fairseq.data.plasma_utils import PlasmaStore
from fairseq.dataclass.configs import FairseqConfig
from fairseq.dataclass.initialize import add_defaults
from fairseq.dataclass.utils import convert_namespace_to_omegaconf
from fairseq.distributed import fsdp_enable_wrap, fsdp_wrap
from fairseq.distributed import utils as distributed_utils
from fairseq.file_io import PathManager
from fairseq.logging import meters, metrics, progress_bar
from fairseq.model_parallel.megatron_trainer import MegatronTrainer
from fairseq.trainer import Trainer
import torch.multiprocessing

# torch.multiprocessing.set_sharing_strategy('file_system')


_ORIGINAL_TORCH_PERSISTENT_SAVE = checkpoint_utils.torch_persistent_save


def _torch_persistent_save_with_unique_tmp(obj, filename, async_write: bool = False):
    if async_write or not isinstance(filename, (str, os.PathLike)):
        return _ORIGINAL_TORCH_PERSISTENT_SAVE(obj, filename, async_write=async_write)

    filename = os.fspath(filename)
    if not PathManager.supports_rename(filename):
        return _ORIGINAL_TORCH_PERSISTENT_SAVE(obj, filename, async_write=async_write)

    tmp_filename = f"{filename}.tmp.{os.getpid()}"
    try:
        with PathManager.open(tmp_filename, "wb") as handle:
            checkpoint_utils._torch_persistent_save(obj, handle)
        PathManager.rename(tmp_filename, filename)
    except Exception:
        try:
            os.unlink(tmp_filename)
        except FileNotFoundError:
            pass
        raise


checkpoint_utils.torch_persistent_save = _torch_persistent_save_with_unique_tmp


def _is_primary_process(cfg: FairseqConfig) -> bool:
    device_id = getattr(cfg.distributed_training, "device_id", 0)
    if device_id not in (None, 0):
        return False
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return distributed_utils.is_master(cfg.distributed_training)


def _barrier_if_distributed() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def _maybe_compile_model(model: torch.nn.Module, cfg: FairseqConfig) -> torch.nn.Module:
    if not bool(getattr(cfg.model, "torch_compile", False)):
        return model

    torch_version = version.parse(torch.__version__.split("+", 1)[0])
    if torch_version < version.parse("2.0"):
        raise RuntimeError(
            f"model.torch_compile=true requires torch >= 2.0, found {torch.__version__}"
        )
    if not hasattr(torch, "compile"):
        raise RuntimeError("This torch build does not expose torch.compile")

    try:
        torch_dynamo = importlib.import_module("torch._dynamo")

        torch_dynamo.config.suppress_errors = bool(
            getattr(cfg.model, "torch_compile_suppress_errors", True)
        )
    except Exception as exc:
        logger.warning("Could not configure torch._dynamo suppress_errors: %s", exc)

    compile_kwargs = {
        "backend": getattr(cfg.model, "torch_compile_backend", "inductor"),
        "fullgraph": bool(getattr(cfg.model, "torch_compile_fullgraph", False)),
    }
    mode = getattr(cfg.model, "torch_compile_mode", None)
    if mode:
        compile_kwargs["mode"] = mode
    dynamic = getattr(cfg.model, "torch_compile_dynamic", None)
    if dynamic is not None:
        compile_kwargs["dynamic"] = dynamic

    scope = getattr(cfg.model, "torch_compile_scope", "full")
    if scope == "full":
        logger.info("compiling full model with torch.compile(%s)", compile_kwargs)
        return torch.compile(model, **compile_kwargs)

    if scope != "partial":
        raise ValueError(f"unsupported model.torch_compile_scope={scope!r}")

    compiled = 0
    if hasattr(model, "blocks"):
        for idx, block in enumerate(model.blocks):
            model.blocks[idx] = torch.compile(block, **compile_kwargs)
            compiled += 1

    for modality_encoder in getattr(model, "modality_encoders", {}).values():
        context_encoder = getattr(modality_encoder, "context_encoder", None)
        if context_encoder is not None and hasattr(context_encoder, "blocks"):
            for idx, block in enumerate(context_encoder.blocks):
                context_encoder.blocks[idx] = torch.compile(block, **compile_kwargs)
                compiled += 1

        decoder = getattr(modality_encoder, "decoder", None)
        decoder_blocks = getattr(decoder, "blocks", None)
        if decoder_blocks is not None:
            for idx, block in enumerate(decoder_blocks):
                decoder_blocks[idx] = torch.compile(block, **compile_kwargs)
                compiled += 1

    logger.info("compiled %s model submodules with torch.compile(%s)", compiled, compile_kwargs)
    return model


def animal2vec_audio_main(cfg: FairseqConfig) -> None:
    """
    This is the main train routine for the animal2vec audio model
    """
    if isinstance(cfg, argparse.Namespace):
        cfg = convert_namespace_to_omegaconf(cfg)

    utils.import_user_module(cfg.common)
    add_defaults(cfg)
    is_master = _is_primary_process(cfg)

    if not is_master:
        logging.disable(logging.WARNING)

    if (
            is_master
            and "job_logging_cfg" in cfg
    ):
        # make hydra logging work with ddp (see # see https://github.com/facebookresearch/hydra/issues/1126)
        logging.config.dictConfig(OmegaConf.to_container(cfg.job_logging_cfg))
    assert (
            cfg.dataset.max_tokens is not None or cfg.dataset.batch_size is not None
    ), "Must specify batch size either with --max-tokens or --batch-size"
    metrics.reset()

    if cfg.common.log_file is not None:
        handler = logging.FileHandler(filename=cfg.common.log_file)
        logger.addHandler(handler)

    np.random.seed(cfg.common.seed)
    utils.set_torch_seed(cfg.common.seed)

    if is_master:
        checkpoint_utils.verify_checkpoint_directory(cfg.checkpoint.save_dir)

    # Print args
    logger.info(cfg)

    if cfg.checkpoint.write_checkpoints_asynchronously:
        try:
            import iopath  # noqa: F401
        except ImportError:
            logging.exception(
                "Asynchronous checkpoint writing is specified but iopath is "
                "not installed: `pip install iopath`"
            )
            return

    # Setup task, e.g., translation, language modeling, etc.
    # Copy over properties

    task = tasks.setup_task(cfg.task)

    assert cfg.criterion, "Please specify criterion to train a model"

    # Build model and criterion
    if cfg.distributed_training.ddp_backend == "fully_sharded":
        with fsdp_enable_wrap(cfg.distributed_training):
            model = fsdp_wrap(task.build_model(cfg.model))
    else:
        model = task.build_model(cfg.model)
    model = _maybe_compile_model(model, cfg)
    criterion = task.build_criterion(cfg.criterion)
    logger.info(model)
    logger.info("task: {}".format(task.__class__.__name__))
    logger.info("model: {}".format(model.__class__.__name__))
    logger.info("criterion: {}".format(criterion.__class__.__name__))
    logger.info(
        "num. shared model params: {:,} (num. trained: {:,})".format(
            sum(
                p.numel() for p in model.parameters() if not getattr(p, "expert", False)
            ),
            sum(
                p.numel()
                for p in model.parameters()
                if not getattr(p, "expert", False) and p.requires_grad
            ),
        )
    )

    logger.info(
        "num. expert model params: {} (num. trained: {})".format(
            sum(p.numel() for p in model.parameters() if getattr(p, "expert", False)),
            sum(
                p.numel()
                for p in model.parameters()
                if getattr(p, "expert", False) and p.requires_grad
            ),
        )
    )

    # Load valid dataset (we load training data below, based on the latest checkpoint)
    # We load the valid dataset AFTER building the model
    data_utils.raise_if_valid_subsets_unintentionally_ignored(cfg)
    if cfg.dataset.combine_valid_subsets:
        task.load_dataset(cfg.dataset.valid_subset, combine=True, epoch=1)
    else:
        for valid_sub_split in cfg.dataset.valid_subset.split(","):
            task.load_dataset(valid_sub_split, combine=False, epoch=1)

    # (optionally) Configure quantization
    if cfg.common.quantization_config_path is not None:
        quantizer = quantization_utils.Quantizer(
            config_path=cfg.common.quantization_config_path,
            max_epoch=cfg.optimization.max_epoch,
            max_update=cfg.optimization.max_update,
        )
    else:
        quantizer = None

    # Build trainer
    if cfg.common.model_parallel_size == 1:
        trainer = Trainer(cfg, task, model, criterion, quantizer)
    else:
        trainer = MegatronTrainer(cfg, task, model, criterion)
    logger.info(
        "training on {} devices (GPUs/TPUs)".format(
            cfg.distributed_training.distributed_world_size
        )
    )
    logger.info(
        "max tokens per device = {} and max batch size per device = {}".format(
            cfg.dataset.max_tokens,
            cfg.dataset.batch_size,
        )
    )

    # Load the latest checkpoint if one is available and restore the
    # corresponding train iterator
    extra_state, epoch_itr = checkpoint_utils.load_checkpoint(
        cfg.checkpoint,
        trainer,
        # don't cache epoch iterators for sharded datasets
        disable_iterator_cache=task.has_sharded_data("train"),
    )
    if cfg.common.tpu:
        import torch_xla.core.xla_model as xm

        xm.rendezvous("load_checkpoint")  # wait for all workers

    if os.getenv("MMB_TRACE"):
        from mmb.trace import restored
        restored(trainer, cfg, extra_state)

    max_epoch = cfg.optimization.max_epoch or math.inf
    lr = trainer.get_lr()

    train_meter = meters.StopwatchMeter()
    train_meter.start()

    while epoch_itr.next_epoch_idx <= max_epoch:
        if lr <= cfg.optimization.stop_min_lr:
            logger.info(
                f"stopping training because current learning rate ({lr}) is smaller "
                "than or equal to minimum learning rate "
                f"(--stop-min-lr={cfg.optimization.stop_min_lr})"
            )
            break

        # train for one epoch
        valid_losses, should_stop = train(cfg, trainer, task, epoch_itr)
        if should_stop:
            break

        # only use first validation loss to update the learning rate
        lr = trainer.lr_step(epoch_itr.epoch, valid_losses[0])

        epoch_itr = trainer.get_train_iterator(
            epoch_itr.next_epoch_idx,
            # sharded data: get train iterator for next epoch
            load_dataset=task.has_sharded_data("train"),
            # don't cache epoch iterators for sharded datasets
            disable_iterator_cache=task.has_sharded_data("train"),
        )
    train_meter.stop()
    logger.info("done training in {:.1f} seconds".format(train_meter.sum))

    # ioPath implementation to wait for all asynchronous file writes to complete.
    if cfg.checkpoint.write_checkpoints_asynchronously:
        logger.info(
            "ioPath PathManager waiting for all asynchronous checkpoint "
            "writes to finish."
        )
        PathManager.async_close()
        logger.info("ioPath PathManager finished waiting.")

    # logger.info("Starting the export of the embeddings")
    # _ = validate(cfg, trainer, task, epoch_itr, ["train"], final_eval=True)


def should_stop_early(cfg: DictConfig, valid_loss: float) -> bool:
    # skip check if no validation was done in the current epoch
    if valid_loss is None:
        return False
    if cfg.checkpoint.patience <= 0:
        return False

    def is_better(a, b):
        return a > b if cfg.checkpoint.maximize_best_checkpoint_metric else a < b

    prev_best = getattr(should_stop_early, "best", None)
    if prev_best is None or is_better(valid_loss, prev_best):
        should_stop_early.best = valid_loss
        should_stop_early.num_runs = 0
        return False
    else:
        should_stop_early.num_runs += 1
        if should_stop_early.num_runs >= cfg.checkpoint.patience:
            logger.info(
                "early stop since valid performance hasn't improved for last {} runs".format(
                    cfg.checkpoint.patience
                )
            )
            return True
        else:
            return False


@metrics.aggregate("train")
def train(
        cfg: DictConfig, trainer: Trainer, task: tasks.FairseqTask, epoch_itr
) -> Tuple[List[Optional[float]], bool]:
    """Train the model for one epoch and return validation losses."""
    # Initialize data iterator
    itr = epoch_itr.next_epoch_itr(
        fix_batches_to_gpus=cfg.distributed_training.fix_batches_to_gpus,
        shuffle=(epoch_itr.next_epoch_idx > cfg.dataset.curriculum),
    )
    update_freq = (
        cfg.optimization.update_freq[epoch_itr.epoch - 1]
        if epoch_itr.epoch <= len(cfg.optimization.update_freq)
        else cfg.optimization.update_freq[-1]
    )
    itr = iterators.GroupedIterator(
        itr,
        update_freq,
        skip_remainder_batch=cfg.optimization.skip_remainder_batch,
    )
    if cfg.common.tpu:
        itr = utils.tpu_data_loader(itr)
    progress = progress_bar.progress_bar(
        itr,
        log_format=cfg.common.log_format,
        log_file=cfg.common.log_file,
        log_interval=cfg.common.log_interval,
        epoch=epoch_itr.epoch,
        aim_repo=(
            cfg.common.aim_repo
            if distributed_utils.is_master(cfg.distributed_training)
            else None
        ),
        aim_run_hash=(
            cfg.common.aim_run_hash
            if distributed_utils.is_master(cfg.distributed_training)
            else None
        ),
        aim_param_checkpoint_dir=cfg.checkpoint.save_dir,
        tensorboard_logdir=(
            cfg.common.tensorboard_logdir
            if distributed_utils.is_master(cfg.distributed_training)
            else None
        ),
        default_log_format=("tqdm" if not cfg.common.no_progress_bar else "simple"),
        wandb_project=(
            cfg.common.wandb_project
            if distributed_utils.is_master(cfg.distributed_training)
            else None
        ),
        wandb_run_name=os.environ.get(
            "WANDB_NAME", os.path.basename(cfg.checkpoint.save_dir)
        ),
        azureml_logging=(
            cfg.common.azureml_logging
            if distributed_utils.is_master(cfg.distributed_training)
            else False
        ),
    )
    progress.update_config(_flatten_config(cfg))

    trainer.begin_epoch(epoch_itr.epoch)

    valid_subsets = cfg.dataset.valid_subset.split(",")
    should_stop = False
    num_updates = trainer.get_num_updates()
    logger.info("Start iterating over samples")
    # if cfg.task.verbose_tensorboard_logging:
    #     accumulated_samples = []
    for i, samples in enumerate(progress):  # we iterate over a list with length "update_freq" and accumulate gradients
        oom_count_before = (
            torch.cuda.memory_stats().get("num_ooms", 0)
            if torch.cuda.is_available()
            else 0
        )
        with metrics.aggregate("train_inner"), torch.autograd.profiler.record_function(
                "train_step-%d" % i
        ):
            if (os.getenv("MMB_EXPECT_NEXT") and num_updates > 0 and
                    num_updates % cfg.checkpoint.save_interval_updates == 0):
                from mmb.trace import continuation
                # Retain the first post-checkpoint microbatches for an emergency restart.
                continuation(samples, num_updates, verify=num_updates == int(os.environ["MMB_RESUME"]))
            log_output = trainer.train_step(samples)
            if os.getenv("MMB_TRACE"):
                from mmb.trace import completed
                completed(trainer, samples, log_output, cfg)
        oom_count_after = (
            torch.cuda.memory_stats().get("num_ooms", 0)
            if torch.cuda.is_available()
            else oom_count_before
        )

        if oom_count_after > oom_count_before:
            raise RuntimeError(
                "CUDA OOM detected during train_step; stopping immediately "
                "instead of attempting Fairseq OOM recovery."
            )

        if log_output is not None:  # not OOM, overflow, ...
            # log mid-epoch stats
            num_updates = trainer.get_num_updates()
            if (
                torch.cuda.is_available()
                and cfg.common.empty_cache_freq > 0
                and num_updates % cfg.common.empty_cache_freq == 0
            ):
                torch.cuda.empty_cache()
            if num_updates % cfg.common.log_interval == 0:
                stats = get_training_stats(metrics.get_smoothed_values("train_inner"))
                progress.log(stats, tag=cfg.dataset.train_subset + "_inner", step=num_updates)

                # if cfg.task.verbose_tensorboard_logging:
                #     accumulated_samples.extend(samples)
                # reset mid-epoch stats after each log interval
                # the end-of-epoch stats will still be preserved
                metrics.reset_meters("train_inner")

        end_of_epoch = not itr.has_next()
        valid_losses, should_stop = validate_and_save(
            cfg, trainer, task, epoch_itr, valid_subsets, end_of_epoch
        )

        if should_stop:
            if os.getenv("MMB_EXPECT_NEXT") and num_updates == int(os.environ.get("MMB_PAUSE_AT", "-1")):
                from mmb.trace import continuation
                if end_of_epoch:
                    raise ValueError("the scheduled pause must be inside a training epoch")
                # The cursor is already on disk. Read ahead only in the
                # process that is about to exit, without another update.
                continuation(next(itr), num_updates, verify=False)
            break

    # log end-of-epoch stats
    logger.info("end of epoch {} (average epoch stats below)".format(epoch_itr.epoch))
    stats = get_training_stats(metrics.get_smoothed_values("train"))
    progress.print(stats, tag=cfg.dataset.train_subset, step=num_updates)
    # if cfg.task.verbose_tensorboard_logging:
    #     tensorboard_writer_method = getattr(progress, "_writer", None)
    #     nn.log_metrics(trainer, tensorboard_writer_method,
    #                    cfg, accumulated_samples if len(accumulated_samples) > 0 else samples,
    #                    num_updates, train_str=cfg.dataset.train_subset)
    #     del accumulated_samples
    # reset epoch-level meters
    metrics.reset_meters("train")
    return valid_losses, should_stop


def _flatten_config(cfg: DictConfig):
    config = OmegaConf.to_container(cfg)
    # remove any legacy Namespaces and replace with a single "args"
    namespace = None
    for k, v in list(config.items()):
        if isinstance(v, argparse.Namespace):
            namespace = v
            del config[k]
    if namespace is not None:
        config["args"] = vars(namespace)
    return config


def validate_and_save(
        cfg: DictConfig,
        trainer: Trainer,
        task: tasks.FairseqTask,
        epoch_itr,
        valid_subsets: List[str],
        end_of_epoch: bool,
) -> Tuple[List[Optional[float]], bool]:
    num_updates = trainer.get_num_updates()
    max_update = cfg.optimization.max_update or math.inf

    # Stopping conditions (and an additional one based on validation loss later
    # on)
    should_stop = False
    if num_updates >= max_update:
        should_stop = True
        logger.info(
            f"Stopping training due to "
            f"num_updates: {num_updates} >= max_update: {max_update}"
        )

    training_time_hours = trainer.cumulative_training_time() / (60 * 60)
    if (
            cfg.optimization.stop_time_hours > 0
            and training_time_hours > cfg.optimization.stop_time_hours
    ):
        should_stop = True
        logger.info(
            f"Stopping training due to "
            f"cumulative_training_time: {training_time_hours} > "
            f"stop_time_hours: {cfg.optimization.stop_time_hours} hour(s)"
        )

    do_save = (
            (end_of_epoch and epoch_itr.epoch % cfg.checkpoint.save_interval == 0)
            or should_stop
            or (
                    cfg.checkpoint.save_interval_updates > 0
                    and num_updates > 0
                    and num_updates % cfg.checkpoint.save_interval_updates == 0
                # and num_updates >= cfg.dataset.validate_after_updates
            )
    )
    do_validate = (
            (  # (not end_of_epoch and do_save)  # validate during mid-epoch saves
                    (end_of_epoch and epoch_itr.epoch % cfg.dataset.validate_interval == 0)
                    or should_stop
                    or (
                            cfg.dataset.validate_interval_updates > 0
                            and num_updates > 0
                            and num_updates % cfg.dataset.validate_interval_updates == 0
                    )
                    or (
                            0 < cfg.dataset.validate_after_updates == num_updates
                            and num_updates > 0
                    )
            )
            and not cfg.dataset.disable_validation
            and num_updates >= cfg.dataset.validate_after_updates
    )

    # Validate
    valid_losses = [None]
    if do_validate:
        trainer._criterion.can_sum = False
        trainer.criterion.can_sum = False
        valid_losses = validate(cfg, trainer, task, epoch_itr, valid_subsets)
        trainer._criterion.can_sum = True
        trainer.criterion.can_sum = True

    should_stop |= should_stop_early(cfg, valid_losses[0])

    if os.getenv("MMB_TRACE") and num_updates == int(os.environ.get("MMB_PAUSE_AT", "-1")):
        should_stop = True

    # Save checkpoint
    if do_save or should_stop:
        if os.getenv("MMB_TRACE") and not cfg.checkpoint.no_save:
            from mmb.trace import dump_rng
            dump_rng(trainer, cfg)
        if _is_primary_process(cfg):
            rank = distributed_utils.get_global_rank()
            logger.info("saving checkpoint on rank %s", rank)
            checkpoint_utils.save_checkpoint(
                cfg.checkpoint, trainer, epoch_itr, valid_losses[0]
            )
        _barrier_if_distributed()

    return valid_losses, should_stop


def get_training_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
    stats["wall"] = round(metrics.get_meter("default", "wall").elapsed_time, 0)
    return stats


def validate(
        cfg: DictConfig,
        trainer: Trainer,
        task: tasks.FairseqTask,
        epoch_itr,
        subsets: List[str],
        final_eval: bool = False,
) -> List[Optional[float]]:
    """Evaluate the model on the validation set(s) and return the losses."""

    if cfg.dataset.fixed_validation_seed is not None:
        # set fixed seed for every validation
        utils.set_torch_seed(cfg.dataset.fixed_validation_seed)

    if os.environ.get("MMB_TRACE"):
        os.environ["MMB_VALID_AT"] = str(trainer.get_num_updates())
    trainer.begin_valid_epoch(epoch_itr.epoch)
    valid_losses = []
    for subset_idx, subset in enumerate(subsets):
        logger.info('begin validation on "{}" subset'.format(subset))

        # Initialize data iterator
        itr = trainer.get_valid_iterator(subset).next_epoch_itr(
            shuffle=False, set_dataset_epoch=False  # use a fixed valid set
        )
        if cfg.common.tpu:
            itr = utils.tpu_data_loader(itr)
        progress = progress_bar.progress_bar(
            itr,
            log_format=cfg.common.log_format,
            log_interval=cfg.common.log_interval,
            epoch=epoch_itr.epoch,
            prefix=f"valid on '{subset}' subset",
            aim_repo=(
                cfg.common.aim_repo
                if distributed_utils.is_master(cfg.distributed_training)
                else None
            ),
            aim_run_hash=(
                cfg.common.aim_run_hash
                if distributed_utils.is_master(cfg.distributed_training)
                else None
            ),
            aim_param_checkpoint_dir=cfg.checkpoint.save_dir,
            tensorboard_logdir=(
                cfg.common.tensorboard_logdir
                if distributed_utils.is_master(cfg.distributed_training)
                else None
            ),
            default_log_format=("tqdm" if not cfg.common.no_progress_bar else "simple"),
            wandb_project=(
                cfg.common.wandb_project
                if distributed_utils.is_master(cfg.distributed_training)
                else None
            ),
            wandb_run_name=os.environ.get(
                "WANDB_NAME", os.path.basename(cfg.checkpoint.save_dir)
            ),
        )

        # create a new root metrics aggregator so validation metrics
        # don't pollute other aggregators (e.g., train meters)
        is_master = distributed_utils.is_master(cfg.distributed_training)
        with metrics.aggregate(new_root=True) as agg:
            for i, sample in enumerate(progress):
                # debug
                # print(f"val sample i={i} source.shape: {sample['target'].shape}")
                if (
                        cfg.dataset.max_valid_steps is not None
                        and i > cfg.dataset.max_valid_steps
                ):
                    break
                trainer.valid_step(sample)

        # log validation stats
        # only tracking the best metric on the 1st validation subset
        tracking_best = subset_idx == 0
        stats = get_valid_stats(cfg, trainer, agg.get_smoothed_values(), tracking_best)
        num_updates = stats["num_updates"]
        if cfg.task.verbose_tensorboard_logging and is_master:
            logger.info('begin metric logging on master gpu')
            tensorboard_writer_method = getattr(progress, "_writer", None)
            nn.log_metrics(tensorboard_writer_method, trainer.get_model(), agg, cfg,
                           num_updates, cfg.dataset.valid_subset)

        if hasattr(task, "post_validate"):
            task.post_validate(trainer.get_model(), stats, agg)

        progress.print(stats, tag=subset, step=trainer.get_num_updates())

        valid_losses.append(stats[cfg.checkpoint.best_checkpoint_metric])
    return valid_losses


def get_valid_stats(
        cfg: DictConfig,
        trainer: Trainer,
        stats: Dict[str, Any],
        tracking_best: bool,
) -> Dict[str, Any]:
    stats["num_updates"] = trainer.get_num_updates()
    if tracking_best and hasattr(checkpoint_utils.save_checkpoint, "best"):
        key = "best_{0}".format(cfg.checkpoint.best_checkpoint_metric)
        best_function = max if cfg.checkpoint.maximize_best_checkpoint_metric else min
        stats[key] = best_function(
            checkpoint_utils.save_checkpoint.best,
            stats[cfg.checkpoint.best_checkpoint_metric],
        )
    return stats


def cli_main(
        modify_parser: Optional[Callable[[argparse.ArgumentParser], None]] = None
) -> None:
    parser = options.get_training_parser()
    args = options.parse_args_and_arch(parser, modify_parser=modify_parser)

    cfg = convert_namespace_to_omegaconf(args)

    if cfg.common.use_plasma_view:
        server = PlasmaStore(path=cfg.common.plasma_path)
        logger.info(
            f"Started plasma server pid {server.server.pid} {cfg.common.plasma_path}"
        )

    if args.profile:
        with torch.cuda.profiler.profile():
            with torch.autograd.profiler.emit_nvtx():
                distributed_utils.call_main(cfg, animal2vec_audio_main)
    else:
        distributed_utils.call_main(cfg, animal2vec_audio_main)

    # if cfg.common.use_plasma_view:
    #     server.server.kill()


if __name__ == "__main__":
    cli_main()
