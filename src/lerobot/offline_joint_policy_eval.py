#!/usr/bin/env python3
"""Offline policy validation for joint-space policies on recorded training data.

Feeds dataset observations through the trained policy (preprocess → infer →
postprocess) and compares predicted actions to ground-truth joint targets.

Supports SmolVLA and ACT checkpoints with ``ur_pika_joint`` (7D: 6 joints + gripper).

No robot, EMA, clip, servoj, or RTC buffer timing — isolates whether the model
learned the demonstration distribution.

Usage (from repo root):

    python src/lerobot/offline_joint_policy_eval.py \\
        --dataset-repo-id local/pika_ur7e_peg_insertion \\
        --dataset-root data/pika_ur7e_peg_insertion_old \\
        --policy-path outputs/smolvla_ur7e_peg_lora/checkpoints/last/pretrained_model \\
        --episodes 0 1 2 \\
        --max-frames 400 \\
        --device cuda \\
        --output offline_eval_peg_lora.png

    # Deployment-faithful: consume n_action_steps from each chunk (matches RTC on robot)
    python src/lerobot/offline_joint_policy_eval.py \\
        --inference-mode consume \\
        --n-action-steps 50 \\
        ...

Decision guide (printed at end):
  - PRED joint Δ/step >> GT → model did not learn smooth joint trajectories.
  - PRED ≈ GT offline but robot messy on deploy → init pose, clip, RTC, or camera bug.
"""

from __future__ import annotations

import os
import sys

# Fix sys.path before any stdlib import that transitively loads `types` (shadowed by lerobot/types.py
# when this script's directory is on sys.path).
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
_SRC_ROOT = os.path.join(_REPO_ROOT, "src")
sys.path = [p for p in sys.path if os.path.abspath(p) != os.path.abspath(_SCRIPT_DIR)]
for _p in (_SRC_ROOT, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

DEFAULT_DATASET_REPO_ID = "local/pika_ur7e_peg_insertion"
DEFAULT_DATASET_ROOT = "/home/tashan/lerobot/data/pika_ur7e_peg_insertion_old"
DEFAULT_POLICY_PATH = (
    "/home/tashan/lerobot/outputs/smolvla_ur7e_peg_lora/checkpoints/last/pretrained_model"
)
DEFAULT_ROBOT_TYPE = "ur_pika_joint"
DEFAULT_TASK_SUFFIX = "\n"
DEFAULT_N_ACTION_STEPS = 50

# Reference step-to-step stats from peg_insertion episode 0 (rad for joints, mm for gripper).
TRAIN_JOINT_STEP_RAD = (0.002, 0.008, 0.025)   # mean, p95, max (L2 over 6 joints)
TRAIN_GRIP_STEP_MM = (0.5, 2.0, 5.0)


def resolve_policy_path(policy_path: Path) -> Path:
    resolved = policy_path.expanduser()
    if not resolved.is_absolute():
        resolved = (_REPO_ROOT / resolved).resolve()
    else:
        resolved = resolved.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(
            f"Policy directory not found: {resolved}\n"
            "Pass a local checkpoint folder containing config.json, e.g.\n"
            "  outputs/smolvla_ur7e_peg_lora/checkpoints/last/pretrained_model"
        )
    return resolved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Offline joint-policy vs dataset ground truth (SmolVLA / ACT, ur_pika_joint).",
    )
    p.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO_ID)
    p.add_argument("--dataset-root", type=Path, default=Path(DEFAULT_DATASET_ROOT))
    p.add_argument("--policy-path", type=Path, default=Path(DEFAULT_POLICY_PATH))
    p.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--max-frames", type=int, default=400, help="Cap frames for speed (0 = all).")
    p.add_argument("--device", default=None, help="cuda / cpu (auto if omitted).")
    p.add_argument(
        "--robot-type",
        default=None,
        help="robot_type passed to preprocessor (default: dataset meta or ur_pika_joint).",
    )
    p.add_argument(
        "--task",
        default=None,
        help="Language instruction (default: first task in dataset meta/tasks.parquet).",
    )
    p.add_argument(
        "--inference-mode",
        choices=("fresh", "consume", "select-action"),
        default="consume",
        help=(
            "fresh: predict_action_chunk()[0] every frame; "
            "consume: drain n_action_steps per chunk (RTC-faithful, default); "
            "select-action: policy.select_action() queue."
        ),
    )
    p.add_argument(
        "--n-action-steps",
        type=int,
        default=DEFAULT_N_ACTION_STEPS,
        help="Steps consumed per chunk when --inference-mode=consume.",
    )
    p.add_argument("--tolerance-s", type=float, default=0.01)
    p.add_argument("--output", type=Path, default=Path("offline_eval_joint.png"))
    return p.parse_args()


def resolve_task(meta: LeRobotDatasetMetadata, task_override: str | None) -> str:
    if task_override is not None:
        task = task_override
    elif meta.tasks is not None and len(meta.tasks) > 0:
        task = str(meta.tasks.index[0])
    else:
        task = "insert the peg into the hole"
    return task if task.endswith(DEFAULT_TASK_SUFFIX) else task + DEFAULT_TASK_SUFFIX


def split_joint_gripper_indices(action_names: list[str]) -> tuple[list[int], int]:
    joint_idx = [i for i, name in enumerate(action_names) if name.startswith("joint_")]
    grip_idx = next((i for i, name in enumerate(action_names) if "gripper" in name), len(action_names) - 1)
    if not joint_idx:
        raise ValueError(f"No joint_* action names found in {action_names}")
    return joint_idx, grip_idx


def load_policy_and_processors(
    policy_path: Path,
    dataset_metadata: LeRobotDatasetMetadata,
    device: torch.device,
):
    policy_path = resolve_policy_path(policy_path)
    config = PreTrainedConfig.from_pretrained(
        str(policy_path),
        cli_overrides=[f"--device={device}"],
    )
    if not isinstance(config, (SmolVLAConfig, ACTConfig)):
        raise TypeError(
            f"Unsupported policy config {type(config).__name__}. "
            "Only SmolVLA and ACT are supported."
        )
    config.pretrained_path = policy_path

    policy = make_policy(config, ds_meta=dataset_metadata)
    if isinstance(config, SmolVLAConfig) and hasattr(policy, "base_model") and hasattr(
        policy.base_model, "predict_action_chunk"
    ):
        inference_policy = policy.base_model
    else:
        inference_policy = policy
    inference_policy.to(device)
    inference_policy.eval()

    try:
        preprocess, postprocess = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(policy_path),
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )
    except FileNotFoundError:
        preprocess, postprocess = make_pre_post_processors(
            policy_cfg=config,
            dataset_stats=dataset_metadata.stats,
        )
    return inference_policy, preprocess, postprocess, config


def dataset_item_to_batch(
    item: dict,
    device: torch.device,
    robot_type: str,
    task: str,
) -> dict:
    batch = {}
    for key, value in item.items():
        if key.startswith("observation.") and isinstance(value, torch.Tensor):
            batch[key] = value.unsqueeze(0).to(device)
    batch["task"] = task
    batch["robot_type"] = robot_type
    return batch


class ChunkConsumer:
    """Buffer actions from predict_action_chunk for consume-mode inference."""

    def __init__(self, n_action_steps: int) -> None:
        self.n_action_steps = n_action_steps
        self._queue: deque[torch.Tensor] = deque()

    def clear(self) -> None:
        self._queue.clear()

    def predict(
        self,
        policy: torch.nn.Module,
        preprocess,
        postprocess,
        batch: dict,
    ) -> np.ndarray:
        if not self._queue:
            with torch.inference_mode():
                raw = policy.predict_action_chunk(preprocess(batch))
                actions = postprocess(raw)[0]  # (horizon, dim)
            n = min(self.n_action_steps, actions.shape[0])
            self._queue.extend(actions[i] for i in range(n))
        action = self._queue.popleft()
        return action.cpu().numpy()


def predict_one(
    policy: torch.nn.Module,
    preprocess,
    postprocess,
    item: dict,
    device: torch.device,
    robot_type: str,
    task: str,
    *,
    inference_mode: str,
    chunk_consumer: ChunkConsumer | None,
) -> np.ndarray:
    batch = dataset_item_to_batch(item, device, robot_type, task)
    model_input = preprocess(batch)

    with torch.inference_mode():
        if inference_mode == "select-action":
            raw = policy.select_action(model_input)
            action = postprocess(raw).squeeze(0)
            return action.cpu().numpy()
        if inference_mode == "consume":
            assert chunk_consumer is not None
            return chunk_consumer.predict(policy, preprocess, postprocess, batch)

        # fresh: re-infer chunk index 0 every frame
        raw = policy.predict_action_chunk(model_input)
        action = postprocess(raw)[0, 0]
        return action.cpu().numpy()


def step_to_step_deltas(
    arr: np.ndarray,
    episode_ids: np.ndarray,
    joint_idx: list[int],
    grip_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    joint_deltas: list[np.ndarray] = []
    grip_deltas: list[np.ndarray] = []

    for ep in np.unique(episode_ids):
        a = arr[episode_ids == ep]
        if len(a) < 2:
            continue
        joint_deltas.append(np.linalg.norm(np.diff(a[:, joint_idx], axis=0), axis=1))
        grip_deltas.append(np.abs(np.diff(a[:, grip_idx])))

    return np.concatenate(joint_deltas), np.concatenate(grip_deltas)


def verify_action_is_next_state(ds: LeRobotDataset, episodes: list[int], n_check: int = 3) -> None:
    print("=== sanity: action[t] vs observation.state[t+1] ===")
    for ep in episodes[:n_check]:
        indices = [i for i in range(len(ds)) if int(ds[i]["episode_index"]) == ep]
        if len(indices) < 2:
            continue
        for j in range(min(5, len(indices) - 1)):
            i0, i1 = indices[j], indices[j + 1]
            diff = (ds[i1]["observation.state"] - ds[i0]["action"]).abs().max().item()
            print(f"  ep={ep} frame {j}: max |state[t+1]-action[t]| = {diff:.2e}")
    print()


def print_decision(
    gt_dj: np.ndarray,
    pred_dj: np.ndarray,
    gt_dg: np.ndarray,
    pred_dg: np.ndarray,
    joint_mae_rad: float,
) -> None:
    joint_ratio = pred_dj.mean() / max(gt_dj.mean(), 1e-9)
    grip_ratio = pred_dg.mean() / max(gt_dg.mean(), 1e-9)

    print("\n=== DECISION ===")
    if pred_dj.max() > 0.15 or pred_dj.mean() > 0.05:
        print(
            f"  Joint FAIL: PRED Δ/step mean={pred_dj.mean():.4f} rad "
            f"max={pred_dj.max():.4f} rad (GT max={gt_dj.max():.4f} rad)."
        )
    elif pred_dj.mean() > 3.0 * gt_dj.mean():
        print(
            f"  Joint WARN: PRED noisier than GT ({joint_ratio:.1f}x mean, "
            f"pred max={pred_dj.max():.4f} rad vs GT {gt_dj.max():.4f} rad)."
        )
    else:
        print(f"  Joint OK offline (mean ratio {joint_ratio:.1f}x, max {pred_dj.max():.4f} rad).")

    if pred_dg.max() > 15.0 or pred_dg.mean() > 5.0:
        print(
            f"  Gripper FAIL: PRED Δ/step mean={pred_dg.mean():.1f} mm max={pred_dg.max():.1f} mm."
        )
    elif pred_dg.mean() > 3.0 * gt_dg.mean():
        print(
            f"  Gripper WARN: PRED noisier than GT ({grip_ratio:.1f}x mean, "
            f"max {pred_dg.max():.1f} mm vs GT {gt_dg.max():.1f} mm)."
        )
    else:
        print(f"  Gripper OK offline (mean ratio {grip_ratio:.1f}x).")

    if joint_mae_rad < 0.05 and pred_dj.mean() < 3.0 * gt_dj.mean():
        print(
            "  If robot still jitters ONLINE: check init pose (--init-episode-index), "
            "RTC buffer underrun, servoj clip, dataset-root mismatch, or live camera vs training."
        )


def save_plots(
    output: Path,
    pred: np.ndarray,
    gt: np.ndarray,
    ep_a: np.ndarray,
    action_names: list[str],
    joint_idx: list[int],
    grip_idx: int,
    gt_dj: np.ndarray,
    pred_dj: np.ndarray,
    gt_dg: np.ndarray,
    pred_dg: np.ndarray,
) -> None:
    m0 = ep_a == np.unique(ep_a)[0]
    joint_err = np.linalg.norm(pred[:, joint_idx] - gt[:, joint_idx], axis=1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    plot_joints = joint_idx[:3]
    for j in plot_joints:
        name = action_names[j]
        axes[0, 0].plot(gt[m0, j], label=f"GT {name}")
        axes[0, 0].plot(pred[m0, j], "--", label=f"pred {name}")
    axes[0, 0].set_title("Joint positions ep0: GT vs pred (first 3 joints)")
    axes[0, 0].set_xlabel("frame")
    axes[0, 0].legend(fontsize=7)

    axes[0, 1].plot(joint_err, alpha=0.8, color="C2")
    axes[0, 1].set_title("joint L2 error vs GT (rad)")
    axes[0, 1].set_xlabel("frame")

    axes[1, 0].hist(gt_dj, bins=40, alpha=0.6, label="GT", density=True)
    axes[1, 0].hist(pred_dj, bins=40, alpha=0.6, label="pred", density=True)
    axes[1, 0].axvline(TRAIN_JOINT_STEP_RAD[2], color="k", ls=":", label="train ref max")
    axes[1, 0].set_title("joint L2 Δ/step (rad)")
    axes[1, 0].legend(fontsize=7)

    axes[1, 1].hist(gt_dg, bins=40, alpha=0.6, label="GT", density=True)
    axes[1, 1].hist(pred_dg, bins=40, alpha=0.6, label="pred", density=True)
    axes[1, 1].axvline(TRAIN_GRIP_STEP_MM[2], color="k", ls=":", label="train ref max mm")
    axes[1, 1].set_title("gripper Δ/step (mm)")
    axes[1, 1].legend(fontsize=7)

    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    print(f"\nSaved plot: {output.resolve()}")


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    meta = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    action_names = list(meta.features["action"]["names"])
    joint_idx, grip_idx = split_joint_gripper_indices(action_names)
    robot_type = args.robot_type or meta.info.get("robot_type", DEFAULT_ROBOT_TYPE)
    task = resolve_task(meta, args.task)

    mode_desc = {
        "fresh": "predict_action_chunk[0] every frame",
        "consume": f"consume {args.n_action_steps} steps per chunk",
        "select-action": "select_action()",
    }[args.inference_mode]

    print(f"Dataset: {args.dataset_repo_id}  robot_type={meta.info.get('robot_type')}")
    print(f"Action names ({len(action_names)}): {action_names}")
    print(f"Policy: {args.policy_path}")
    print(f"Episodes: {args.episodes}  max_frames={args.max_frames or 'all'}")
    print(f"Inference: {mode_desc}")
    print(f"Preprocessor robot_type: {robot_type}")
    print(f"Task: {task!r}")
    print(f"Device: {device}\n")

    policy, preprocess, postprocess, cfg = load_policy_and_processors(
        args.policy_path, meta, device
    )
    print(f"Policy type: {cfg.type}\n")

    ds = LeRobotDataset(
        args.dataset_repo_id,
        root=args.dataset_root,
        episodes=args.episodes,
        tolerance_s=args.tolerance_s,
    )
    verify_action_is_next_state(ds, args.episodes)

    pred_list: list[np.ndarray] = []
    gt_list: list[np.ndarray] = []
    ep_list: list[int] = []

    n_limit = len(ds) if args.max_frames <= 0 else min(args.max_frames, len(ds))
    current_ep: int | None = None
    chunk_consumer = ChunkConsumer(args.n_action_steps) if args.inference_mode == "consume" else None

    for idx in range(n_limit):
        item = ds[idx]
        ep = int(item["episode_index"].item())

        if ep != current_ep:
            policy.reset()
            if chunk_consumer is not None:
                chunk_consumer.clear()
            current_ep = ep

        a_pred = predict_one(
            policy,
            preprocess,
            postprocess,
            item,
            device,
            robot_type,
            task,
            inference_mode=args.inference_mode,
            chunk_consumer=chunk_consumer,
        )
        a_gt = item["action"]
        if isinstance(a_gt, torch.Tensor):
            a_gt = a_gt.cpu().numpy()
        a_gt = np.asarray(a_gt, dtype=np.float64).reshape(-1)

        pred_list.append(a_pred)
        gt_list.append(a_gt)
        ep_list.append(ep)

        if (idx + 1) % 50 == 0:
            print(f"  processed {idx + 1}/{n_limit} frames...", flush=True)

    pred = np.stack(pred_list)
    gt = np.stack(gt_list)
    ep_a = np.array(ep_list)

    mae = np.mean(np.abs(pred - gt), axis=0)
    print("=== prediction vs ground truth (per dim) ===")
    for i, name in enumerate(action_names):
        unit = "mm" if "gripper" in name else "rad"
        print(f"  {name}: MAE={mae[i]:.4f} {unit}")

    joint_mae_rad = float(np.mean(mae[joint_idx]))
    print(f"  joint mean MAE: {joint_mae_rad:.4f} rad")
    print(f"  gripper MAE: {mae[grip_idx]:.2f} mm")

    gt_dj, gt_dg = step_to_step_deltas(gt, ep_a, joint_idx, grip_idx)
    pred_dj, pred_dg = step_to_step_deltas(pred, ep_a, joint_idx, grip_idx)

    print("\n=== step-to-step delta (within episode) ===")
    print(
        "GT   joint L2 Δ/step (rad): mean=%.4f  p95=%.4f  max=%.4f  "
        "(train ref mean/p95/max = %.3f/%.3f/%.3f)"
        % (gt_dj.mean(), np.percentile(gt_dj, 95), gt_dj.max(), *TRAIN_JOINT_STEP_RAD)
    )
    print(
        "PRED joint L2 Δ/step (rad): mean=%.4f  p95=%.4f  max=%.4f"
        % (pred_dj.mean(), np.percentile(pred_dj, 95), pred_dj.max())
    )
    print(
        "GT   gripper Δ/step (mm):   mean=%.2f  p95=%.2f  max=%.2f  "
        "(train ref mean/p95/max = %.1f/%.1f/%.1f)"
        % (gt_dg.mean(), np.percentile(gt_dg, 95), gt_dg.max(), *TRAIN_GRIP_STEP_MM)
    )
    print(
        "PRED gripper Δ/step (mm):   mean=%.2f  p95=%.2f  max=%.2f"
        % (pred_dg.mean(), np.percentile(pred_dg, 95), pred_dg.max())
    )

    print_decision(gt_dj, pred_dj, gt_dg, pred_dg, joint_mae_rad)
    save_plots(
        args.output,
        pred,
        gt,
        ep_a,
        action_names,
        joint_idx,
        grip_idx,
        gt_dj,
        pred_dj,
        gt_dg,
        pred_dg,
    )


if __name__ == "__main__":
    main()
