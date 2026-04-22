#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lerobot.configs.default import DatasetConfig, TensorBoardConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.scripts.lerobot_train import train
from lerobot.utils.import_utils import register_third_party_plugins

# DEFAULT_DATASET_REPO_ID = "local/ur7e_pika/change_position/lerobot_100_all_new"
# DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "ur7e_pika" / "change_position" / "lerobot_100_all_new"
# DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "act_change_position"
DEFAULT_DATASET_REPO_ID = "local/pika_change_pos_girl_ori_139_joint_image_30fps"
DEFAULT_DATASET_ROOT = "/home/czy/code/robot/lerobot/data/new_env/lerobot/pika_change_pos_girl_ori_139_joint_image_30fps"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "new_env" / "act_change_position"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train ACT on the local UR7e + Pika joint dataset.",
    )
    parser.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--job-name", default="act_ur7e_pika_change_position")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--log-freq", type=int, default=100)
    parser.add_argument("--save-freq", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--n-action-steps", type=int, default=10)
    parser.add_argument("--optimizer-lr", type=float, default=1e-5)
    parser.add_argument("--optimizer-lr-backbone", type=float, default=1e-5)
    parser.add_argument("--optimizer-weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--kl-weight", type=float, default=10.0)
    parser.add_argument("--no-vae", action="store_true")
    parser.add_argument("--use-amp", action="store_true")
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
    parser.add_argument("--policy-repo-id", default=None)
    parser.add_argument("--push-to-hub", action="store_true")
    return parser.parse_args()


def build_train_config(args: argparse.Namespace) -> TrainPipelineConfig:
    policy_cfg = ACTConfig(
        device=args.device,
        use_amp=args.use_amp,
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps,
        use_vae=not args.no_vae,
        dropout=args.dropout,
        kl_weight=args.kl_weight,
        optimizer_lr=args.optimizer_lr,
        optimizer_lr_backbone=args.optimizer_lr_backbone,
        optimizer_weight_decay=args.optimizer_weight_decay,
        push_to_hub=args.push_to_hub,
        repo_id=args.policy_repo_id,
    )

    return TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=args.dataset_repo_id,
            root=str(args.dataset_root),
            use_imagenet_stats=True,
        ),
        policy=policy_cfg,
        output_dir=args.output_dir,
        job_name=args.job_name,
        seed=args.seed,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        steps=args.steps,
        eval_freq=0,
        log_freq=args.log_freq,
        save_checkpoint=True,
        save_freq=args.save_freq,
        use_policy_training_preset=True,
        tensorboard=TensorBoardConfig(
            enable=not args.disable_tensorboard,
            log_dir=args.tensorboard_dir,
        ),
    )


def main() -> int:
    args = parse_args()
    if args.push_to_hub and not args.policy_repo_id:
        raise SystemExit("--policy-repo-id is required when --push-to-hub is enabled.")

    register_third_party_plugins()
    train(build_train_config(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
