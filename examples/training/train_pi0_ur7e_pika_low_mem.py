#!/usr/bin/env python3

from __future__ import annotations

import argparse
import dataclasses
import enum
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TUTORIAL_PI0_DIR = PROJECT_ROOT / "examples" / "tutorial" / "pi0"
if str(TUTORIAL_PI0_DIR) not in sys.path:
    sys.path.insert(0, str(TUTORIAL_PI0_DIR))

from checkpoint_utils import load_pi0_policy_low_mem
from checkpoint_utils import align_pi0_state_action_features
from checkpoint_utils import resolve_model_checkpoint
from checkpoint_utils import resolve_paligemma_tokenizer_path
from checkpoint_utils import resolve_policy_dtype
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import IMAGENET_STATS, resolve_delta_timestamps
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import cycle
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.random_utils import set_seed
from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    save_checkpoint,
    update_last_checkpoint,
)

BEST_CHECKPOINT_NAME = "best"
BEST_CHECKPOINT_INFO_NAME = "best_checkpoint.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train pi0 expert-only on a local LeRobot dataset using the low-memory checkpoint loader."
    )
    parser.add_argument(
        "--dataset-repo-id",
        default="local/ur7e_pika_joint_image_all",
        help="Logical dataset repo id used by LeRobot metadata.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "ur7e_pika" / "change_position" / "lerobot_10fps_joint",
        help="Local LeRobot dataset root.",
    )
    parser.add_argument(
        "--model-id",
        default=str(PROJECT_ROOT / "ckpt" / "pi0_base"),
        help="Local checkpoint directory or HF model id.",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=PROJECT_ROOT / "ckpt" / "pi0_base",
        help="Directory used when model-id needs to be resolved to local files.",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=PROJECT_ROOT / "ckpt" / "paligemma_tokenizer",
        help="Local tokenizer directory. Falls back to ckpt subdir download logic if missing.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Use 0 by default on local machines to avoid dataloader worker memory spikes.",
    )
    parser.add_argument("--log-freq", type=int, default=1)
    parser.add_argument("--save-freq", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "pi0_ur7e_pika_low_mem_all",
    )
    parser.add_argument("--job-name", default="pi0_ur7e_pika_low_mem_all")
    parser.add_argument(
        "--tensorboard-dir",
        type=Path,
        default=None,
        help="TensorBoard log directory. Defaults to <output-dir>/tensorboard.",
    )
    parser.add_argument(
        "--disable-tensorboard",
        action="store_true",
        help="Disable TensorBoard event logging.",
    )
    parser.add_argument(
        "--skip-final-save",
        action="store_true",
        help="Skip writing the final checkpoint. Useful for smoke tests on constrained disks.",
    )
    return parser.parse_args()


def build_dataset(
    dataset_repo_id: str,
    dataset_root: Path,
    policy_config,
) -> LeRobotDataset:
    dataset_meta = LeRobotDatasetMetadata(dataset_repo_id, root=dataset_root)
    dataset = LeRobotDataset(
        repo_id=dataset_repo_id,
        root=dataset_root,
        delta_timestamps=resolve_delta_timestamps(policy_config, dataset_meta),
    )
    for key in dataset.meta.camera_keys:
        for stats_type, stats in IMAGENET_STATS.items():
            dataset.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)
    return dataset


def create_train_cfg(args: argparse.Namespace, policy_config) -> TrainPipelineConfig:
    return TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=args.dataset_repo_id, root=str(args.dataset_root)),
        policy=policy_config,
        output_dir=args.output_dir,
        job_name=args.job_name,
        seed=args.seed,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        steps=args.steps,
        eval_freq=0,
        log_freq=args.log_freq,
        save_checkpoint=True,
        save_freq=max(args.save_freq, 1),
        use_policy_training_preset=True,
    )


def save_policy_checkpoint(
    step: int,
    total_steps: int,
    output_dir: Path,
    cfg: TrainPipelineConfig,
    policy,
    optimizer,
    scheduler,
    preprocessor,
    postprocessor,
) -> None:
    checkpoint_dir = get_step_checkpoint_dir(output_dir, total_steps, step)
    save_checkpoint(
        checkpoint_dir=checkpoint_dir,
        step=step,
        cfg=cfg,
        policy=policy,
        optimizer=optimizer,
        scheduler=scheduler,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
    )
    update_last_checkpoint(checkpoint_dir)


def get_best_checkpoint_dir(output_dir: Path) -> Path:
    return output_dir / "checkpoints" / BEST_CHECKPOINT_NAME


def get_best_checkpoint_info_path(output_dir: Path) -> Path:
    return get_best_checkpoint_dir(output_dir) / "training_state" / BEST_CHECKPOINT_INFO_NAME


def load_existing_best_checkpoint(output_dir: Path) -> tuple[float, int | None]:
    best_info_path = get_best_checkpoint_info_path(output_dir)
    if not best_info_path.is_file():
        return float("inf"), None

    try:
        best_info = json.loads(best_info_path.read_text())
        return float(best_info["best_loss"]), int(best_info["step"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(
            f"Warning: failed to parse existing best checkpoint metadata at {best_info_path}: {exc}",
            flush=True,
        )
        return float("inf"), None


def remove_checkpoint_dir(checkpoint_dir: Path) -> None:
    if checkpoint_dir.is_symlink() or checkpoint_dir.is_file():
        checkpoint_dir.unlink()
    elif checkpoint_dir.is_dir():
        shutil.rmtree(checkpoint_dir)


def save_best_checkpoint(
    step: int,
    total_steps: int,
    best_loss: float,
    reported_loss: float,
    output_dir: Path,
    cfg: TrainPipelineConfig,
    policy,
    optimizer,
    scheduler,
    preprocessor,
    postprocessor,
) -> None:
    checkpoint_dir = get_best_checkpoint_dir(output_dir)
    remove_checkpoint_dir(checkpoint_dir)
    save_checkpoint(
        checkpoint_dir=checkpoint_dir,
        step=step,
        cfg=cfg,
        policy=policy,
        optimizer=optimizer,
        scheduler=scheduler,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
    )
    best_info_path = get_best_checkpoint_info_path(output_dir)
    best_info_path.parent.mkdir(parents=True, exist_ok=True)
    best_info_path.write_text(
        json.dumps(
            {
                "step": step,
                "total_steps": total_steps,
                "best_loss": best_loss,
                "reported_loss": reported_loss,
                "checkpoint_dir": str(checkpoint_dir),
            },
            indent=2,
            ensure_ascii=True,
        )
        + "\n"
    )


def make_json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, dict):
        return {key: make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    return value


def log_feature_alignment(changes: dict[str, tuple[int | None, int]]) -> None:
    updated = [f"{key}: {old} -> {new}" for key, (old, new) in changes.items() if old != new]
    if not updated:
        return
    print("Aligned PI0 state/action feature dims to dataset schema:", flush=True)
    for line in updated:
        print(f"  {line}", flush=True)


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    dtype = resolve_policy_dtype(device, args.dtype)
    model_path = resolve_model_checkpoint(args.model_id, args.ckpt_dir)
    tokenizer_path = resolve_paligemma_tokenizer_path(args.ckpt_dir, args.tokenizer_path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir = args.tensorboard_dir or (args.output_dir / "tensorboard")
    writer = None
    if not args.disable_tensorboard:
        tensorboard_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(tensorboard_dir))

    set_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.cuda.empty_cache()

    print(f"Resolved model path: {model_path}", flush=True)
    print(f"Resolved tokenizer path: {tokenizer_path}", flush=True)
    print(f"Training device: {device}", flush=True)
    print(f"Training dtype: {dtype}", flush=True)
    if writer is not None:
        writer.add_text(
            "run/args",
            json.dumps(make_json_safe(vars(args)), indent=2, ensure_ascii=True),
            global_step=0,
        )
        writer.add_text(
            "run/paths",
            json.dumps(
                {
                    "model_path": str(model_path),
                    "tokenizer_path": str(tokenizer_path),
                    "dataset_root": str(args.dataset_root),
                    "output_dir": str(args.output_dir),
                },
                indent=2,
                ensure_ascii=True,
            ),
            global_step=0,
        )

    policy = load_pi0_policy_low_mem(
        model_path=model_path,
        device=device,
        dtype=dtype,
        progress_interval=100,
        extra_cli_overrides=[
            "--train_expert_only=true",
            "--gradient_checkpointing=true",
        ],
    )
    policy.train()
    policy.config.push_to_hub = False

    dataset = build_dataset(args.dataset_repo_id, args.dataset_root, policy.config)
    log_feature_alignment(align_pi0_state_action_features(policy, dataset.meta.features))

    processor_kwargs = {
        "preprocessor_overrides": {
            "device_processor": {"device": str(device)},
            "tokenizer_processor": {"tokenizer_name": str(tokenizer_path)},
            "normalizer_processor": {
                "stats": dataset.meta.stats,
                "features": {**policy.config.input_features, **policy.config.output_features},
                "norm_map": policy.config.normalization_mapping,
            },
            "rename_observations_processor": {"rename_map": {}},
        },
        "postprocessor_overrides": {
            "unnormalizer_processor": {
                "stats": dataset.meta.stats,
                "features": policy.config.output_features,
                "norm_map": policy.config.normalization_mapping,
            }
        },
    }
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(model_path),
        **processor_kwargs,
    )

    trainable_params = [param for param in policy.parameters() if param.requires_grad]
    num_learnable_params = sum(param.numel() for param in trainable_params)
    num_total_params = sum(param.numel() for param in policy.parameters())
    print(f"Dataset frames: {dataset.num_frames}", flush=True)
    print(f"Dataset episodes: {dataset.num_episodes}", flush=True)
    print(f"Learnable params: {num_learnable_params}", flush=True)
    print(f"Total params: {num_total_params}", flush=True)
    if writer is not None:
        writer.add_scalar("run/dataset_frames", dataset.num_frames, 0)
        writer.add_scalar("run/dataset_episodes", dataset.num_episodes, 0)
        writer.add_scalar("run/learnable_params", num_learnable_params, 0)
        writer.add_scalar("run/total_params", num_total_params, 0)
        writer.add_text(
            "run/policy_config",
            json.dumps(make_json_safe(dataclasses.asdict(policy.config)), indent=2, ensure_ascii=True),
            global_step=0,
        )

    optimizer_cfg = policy.config.get_optimizer_preset()
    optimizer_cfg.grad_clip_norm = args.grad_clip_norm
    optimizer = optimizer_cfg.build(trainable_params)

    scheduler_cfg = policy.config.get_scheduler_preset()
    scheduler = scheduler_cfg.build(optimizer, args.steps) if scheduler_cfg is not None else None

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    data_iter = cycle(dataloader)

    cfg_for_saving = create_train_cfg(args, policy.config)
    autocast_enabled = device.type == "cuda" and dtype == "bfloat16"
    last_log_time = time.perf_counter()
    best_loss, best_step = load_existing_best_checkpoint(args.output_dir)
    if best_step is None:
        print("Best checkpoint: none yet", flush=True)
    else:
        print(f"Resuming best checkpoint tracking from step {best_step} with loss {best_loss:.6f}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    try:
        for step in range(1, args.steps + 1):
            batch = next(data_iter)
            batch = preprocessor(batch)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                loss, loss_dict = policy.forward(batch)

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

            now = time.perf_counter()
            step_s = now - last_log_time
            last_log_time = now
            lr = optimizer.param_groups[0]["lr"]
            loss_value = float(loss.item())
            reported_loss = float(loss_dict.get("loss", loss_value)) if loss_dict else loss_value
            allocated_gb = None
            reserved_gb = None
            peak_allocated_gb = None
            if device.type == "cuda":
                allocated_gb = torch.cuda.memory_allocated(device) / 1024**3
                reserved_gb = torch.cuda.memory_reserved(device) / 1024**3
                peak_allocated_gb = torch.cuda.max_memory_allocated(device) / 1024**3

            if loss_value < best_loss:
                previous_best_loss = best_loss
                previous_best_step = best_step
                best_loss = loss_value
                best_step = step
                previous_label = "none" if previous_best_step is None else f"{previous_best_loss:.6f} @ step {previous_best_step}"
                print(
                    f"Updating best checkpoint at step {step}: loss={loss_value:.6f} (previous best: {previous_label})",
                    flush=True,
                )
                save_best_checkpoint(
                    step=step,
                    total_steps=args.steps,
                    best_loss=best_loss,
                    reported_loss=reported_loss,
                    output_dir=args.output_dir,
                    cfg=cfg_for_saving,
                    policy=policy,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if writer is not None:
                writer.add_scalar("train/loss", loss_value, step)
                writer.add_scalar("train/reported_loss", reported_loss, step)
                writer.add_scalar("train/grad_norm", float(grad_norm), step)
                writer.add_scalar("train/lr", lr, step)
                writer.add_scalar("train/step_time_s", step_s, step)
                writer.add_scalar("train/best_loss", best_loss, step)
                if best_step is not None:
                    writer.add_scalar("train/best_step", best_step, step)
                if loss_dict and "loss_per_dim" in loss_dict:
                    for dim_index, dim_loss in enumerate(loss_dict["loss_per_dim"]):
                        writer.add_scalar(f"train/loss_per_dim/dim_{dim_index:02d}", float(dim_loss), step)
                if allocated_gb is not None and reserved_gb is not None and peak_allocated_gb is not None:
                    writer.add_scalar("system/cuda_allocated_gb", allocated_gb, step)
                    writer.add_scalar("system/cuda_reserved_gb", reserved_gb, step)
                    writer.add_scalar("system/cuda_peak_allocated_gb", peak_allocated_gb, step)

            if args.log_freq > 0 and step % args.log_freq == 0:
                log_parts = [
                    f"step={step}/{args.steps}",
                    f"loss={loss_value:.6f}",
                    f"grad_norm={float(grad_norm):.4f}",
                    f"lr={lr:.3e}",
                    f"step_s={step_s:.3f}",
                ]
                if best_step is not None:
                    log_parts.append(f"best_loss={best_loss:.6f}@{best_step}")
                if allocated_gb is not None and reserved_gb is not None and peak_allocated_gb is not None:
                    log_parts.extend(
                        [
                            f"cuda_alloc={allocated_gb:.2f}GB",
                            f"cuda_reserved={reserved_gb:.2f}GB",
                            f"cuda_peak={peak_allocated_gb:.2f}GB",
                        ]
                    )
                if loss_dict:
                    log_parts.append(f"reported_loss={reported_loss:.6f}")
                print(" | ".join(log_parts), flush=True)

            if args.save_freq > 0 and step % args.save_freq == 0:
                print(f"Saving checkpoint at step {step}", flush=True)
                save_policy_checkpoint(
                    step=step,
                    total_steps=args.steps,
                    output_dir=args.output_dir,
                    cfg=cfg_for_saving,
                    policy=policy,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        if not args.skip_final_save:
            print("Saving final checkpoint", flush=True)
            save_policy_checkpoint(
                step=args.steps,
                total_steps=args.steps,
                output_dir=args.output_dir,
                cfg=cfg_for_saving,
                policy=policy,
                optimizer=optimizer,
                scheduler=scheduler,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
            )

        print("Training complete.", flush=True)
        return 0
    finally:
        if writer is not None:
            writer.flush()
            writer.close()


if __name__ == "__main__":
    raise SystemExit(main())
