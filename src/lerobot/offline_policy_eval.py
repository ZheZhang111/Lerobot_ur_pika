#!/usr/bin/env python3
"""Offline policy validation on recorded training data.

Feeds **dataset** observations through the trained policy (preprocess → infer →
postprocess) and compares raw predicted actions to ground-truth labels.

Supports SmolVLA and ACT checkpoints saved under ``outputs/.../pretrained_model``.

No robot, EMA, clamp, merge, IK, or tcp↔ee conversion — isolates
"did the model learn?" from "is deployment corrupting it?".

Usage (from repo root):

    python src/lerobot/offline_policy_eval.py \\
        --dataset-repo-id local/pika_ur7e_grasp_bottle \\
        --dataset-root data/pika_ur7e_grasp_bottle \\
        --policy-path outputs/smolvla_ur7e_grasp_bottle_lora_v2/checkpoints/last/pretrained_model \\
        --episodes 0 1 2 \\
        --max-frames 400 \\
        --device cuda

    python src/lerobot/offline_policy_eval.py \\
        --dataset-repo-id local/pika_handheld_grasp_bottle \\
        --dataset-root data/pika_handheld_grasp_bottle \\
        --policy-path outputs/act_pika_handheld_grasp_bottle_s6/checkpoints/best/pretrained_model \\
        --robot-type pika_gripper \\
        --episodes 0 1 2 \\
        --max-frames 400 \\
        --device cuda

Decision guide (printed at end):
  - PRED step-to-step rotation >> GT (e.g. tens of ° vs ~1°) → rotation head / quat training issue.
  - PRED step-to-step ≈ GT but robot messy on deploy → deployment frame / preprocessing bug.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as: python src/lerobot/offline_policy_eval.py  (from repo root)
# The script lives inside package dir `src/lerobot/`; drop that from sys.path so
# `import datasets` resolves to HuggingFace datasets, not lerobot.datasets.
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
sys.path = [p for p in sys.path if Path(p).resolve() != _SCRIPT_DIR]
for _p in (_SRC_ROOT, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

# Defaults (grasp_bottle EE checkpoint)
DEFAULT_DATASET_REPO_ID = "local/pika_ur7e_grasp_bottle"
DEFAULT_DATASET_ROOT = "/home/tashan/lerobot/data/pika_ur7e_grasp_bottle"
DEFAULT_POLICY_PATH = (
    "/home/tashan/lerobot/outputs/smolvla_ur7e_grasp_bottle_lora_v2/checkpoints/last/pretrained_model"
)
DEFAULT_ROBOT_TYPE = "pika_ee"
DEFAULT_TASK_SUFFIX = "\n"

POS = slice(0, 3)
QUAT = slice(3, 7)
GRIP = 7

# Training-set reference (episode 0 stats, documented in ee_example.py)
TRAIN_POS_STEP_MM = (1.0, 5.0, 10.0)   # mean, p95, max
TRAIN_ROT_STEP_DEG = (0.27, 0.78, 2.08)


def resolve_policy_path(policy_path: Path) -> Path:
    """Resolve local checkpoint dir; fail clearly instead of hitting the HF Hub."""
    resolved = policy_path.expanduser()
    if not resolved.is_absolute():
        resolved = (_REPO_ROOT / resolved).resolve()
    else:
        resolved = resolved.resolve()

    if not resolved.is_dir():
        raise FileNotFoundError(
            f"Policy directory not found: {resolved}\n"
            "Pass a local path to a checkpoint folder that contains config.json, e.g.\n"
            "  outputs/act_pika_handheld_grasp_bottle_s6/checkpoints/best/pretrained_model"
        )
    return resolved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline policy vs dataset ground truth (SmolVLA / ACT).")
    p.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO_ID)
    p.add_argument("--dataset-root", type=Path, default=Path(DEFAULT_DATASET_ROOT))
    p.add_argument("--policy-path", type=Path, default=Path(DEFAULT_POLICY_PATH))
    p.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--max-frames", type=int, default=400, help="Cap frames for speed (0 = all).")
    p.add_argument("--device", default=None, help="cuda / cpu (auto if omitted).")
    p.add_argument("--robot-type", default=DEFAULT_ROBOT_TYPE)
    p.add_argument(
        "--use-select-action",
        action="store_true",
        help="Use select_action() with internal queue (deployment-faithful). "
        "Default: predict_action_chunk each step, index 0.",
    )
    p.add_argument(
        "--tolerance-s",
        type=float,
        default=0.01,
        help="Video frame timestamp tolerance when loading dataset items (match training).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("offline_eval.png"),
        help="Path for summary plot.",
    )
    p.add_argument(
        "--tcp-start",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=None,
        help=(
            "上机时的 tcp_start 绝对位置 (m), 例如: --tcp-start 0.467 -0.214 0.413. "
            "提供后会在图中新增一个面板, 显示训练轨迹折算到绝对坐标后的包络范围, "
            "方便确认 tcp_start 是否覆盖瓶子所在区域."
        ),
    )
    return p.parse_args()


def quat_geodesic_deg(q0: np.ndarray, q1: np.ndarray) -> float:
    """Geodesic angle between two unit quaternions (xyzw), degrees."""
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    n0, n1 = np.linalg.norm(q0), np.linalg.norm(q1)
    if n0 > 1e-9:
        q0 = q0 / n0
    if n1 > 1e-9:
        q1 = q1 / n1
    d = min(1.0, abs(float(np.dot(q0, q1))))
    return float(np.degrees(2.0 * np.arccos(d)))


def rot_step_deg(q_prev: np.ndarray, q_next: np.ndarray) -> float:
    """Rotation delta between consecutive actions (handles double cover)."""
    for q in (q_prev, q_next):
        n = np.linalg.norm(q)
        if n > 1e-6:
            q = q / n
    dq = Rotation.from_quat(q_prev).inv() * Rotation.from_quat(q_next)
    return float(np.degrees(np.linalg.norm(dq.as_rotvec())))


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
            "Only SmolVLA and ACT are supported by offline_policy_eval."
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


def dataset_item_to_batch(item: dict, device: torch.device, robot_type: str) -> dict:
    """Build a batch-1 dict from LeRobotDataset __getitem__ (training representation)."""
    batch = {}
    for key, value in item.items():
        if key.startswith("observation.") and isinstance(value, torch.Tensor):
            batch[key] = value.unsqueeze(0).to(device)
    task = item["task"]
    if isinstance(task, str):
        batch["task"] = task if task.endswith("\n") else task + DEFAULT_TASK_SUFFIX
    batch["robot_type"] = robot_type
    return batch


def predict_one(
    policy: torch.nn.Module,
    preprocess,
    postprocess,
    item: dict,
    device: torch.device,
    robot_type: str,
    *,
    fresh_chunk: bool,
) -> np.ndarray:
    """Single-step action in dataset physical units (postprocessed, denormalized)."""
    batch = dataset_item_to_batch(item, device, robot_type)
    model_input = preprocess(batch)

    with torch.inference_mode():
        if fresh_chunk and hasattr(policy, "predict_action_chunk"):
            raw = policy.predict_action_chunk(model_input)  # (1, horizon, dim)
            action = postprocess(raw)[0, 0]
        else:
            raw = policy.select_action(model_input)
            action = postprocess(raw).squeeze(0)

    return action.cpu().numpy()


def step_to_step_deltas(arr: np.ndarray, episode_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-episode position (mm) and rotation (deg) step-to-step deltas."""
    pos_deltas: list[np.ndarray] = []
    rot_deltas: list[np.ndarray] = []

    for ep in np.unique(episode_ids):
        a = arr[episode_ids == ep]
        if len(a) < 2:
            continue
        pos_deltas.append(1000.0 * np.linalg.norm(np.diff(a[:, POS], axis=0), axis=1))
        rot_deltas.append(
            np.array([rot_step_deg(a[k, QUAT], a[k + 1, QUAT]) for k in range(len(a) - 1)])
        )

    return np.concatenate(pos_deltas), np.concatenate(rot_deltas)


def verify_action_is_next_state(ds: LeRobotDataset, episodes: list[int], n_check: int = 3) -> None:
    """Confirm action[t] == observation.state[t+1] within same episode."""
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


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    fresh_chunk = not args.use_select_action

    meta = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    action_names = meta.features["action"]["names"]
    print(f"Dataset: {args.dataset_repo_id}  robot_type={meta.info.get('robot_type')}")
    print(f"Action names ({len(action_names)}): {action_names}")
    print(f"Policy: {args.policy_path}")
    print(f"Episodes: {args.episodes}  max_frames={args.max_frames or 'all'}")
    print(f"Inference: {'predict_action_chunk[0]' if fresh_chunk else 'select_action()'}")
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

    for idx in range(n_limit):
        item = ds[idx]
        ep = int(item["episode_index"].item())

        if ep != current_ep:
            policy.reset()
            current_ep = ep

        a_pred = predict_one(
            policy,
            preprocess,
            postprocess,
            item,
            device,
            args.robot_type,
            fresh_chunk=fresh_chunk,
        )
        a_gt = item["action"]
        if isinstance(a_gt, torch.Tensor):
            a_gt = a_gt.cpu().numpy()
        a_gt = np.asarray(a_gt, dtype=np.float64)
        if a_gt.ndim == 2:
            a_gt = a_gt[0]

        pred_list.append(a_pred)
        gt_list.append(a_gt)
        ep_list.append(ep)

        if (idx + 1) % 50 == 0:
            print(f"  processed {idx + 1}/{n_limit} frames...", flush=True)

    pred = np.stack(pred_list)
    gt = np.stack(gt_list)
    ep_a = np.array(ep_list)

    # ── accuracy vs ground truth ─────────────────────────────────────────────
    pos_err = pred[:, POS] - gt[:, POS]
    rot_err = np.array([quat_geodesic_deg(pred[i, QUAT], gt[i, QUAT]) for i in range(len(pred))])
    grip_err = np.abs(pred[:, GRIP] - gt[:, GRIP])

    print("=== prediction vs ground truth (per frame) ===")
    print(
        "pos MAE  (mm): x=%.2f y=%.2f z=%.2f"
        % tuple(1000.0 * np.mean(np.abs(pos_err), axis=0))
    )
    print(
        "pos RMSE (mm): x=%.2f y=%.2f z=%.2f"
        % tuple(1000.0 * np.sqrt(np.mean(pos_err**2, axis=0)))
    )
    print("rot geodesic vs GT (deg): mean=%.2f  p95=%.2f  max=%.2f" % (
        rot_err.mean(),
        np.percentile(rot_err, 95),
        rot_err.max(),
    ))
    print("gripper MAE (mm): mean=%.2f  max=%.2f" % (grip_err.mean(), grip_err.max()))

    # ── step-to-step delta (key test) ────────────────────────────────────────
    gt_dp, gt_dr = step_to_step_deltas(gt, ep_a)
    pred_dp, pred_dr = step_to_step_deltas(pred, ep_a)

    print("\n=== step-to-step delta (within episode) ===")
    print(
        "GT   pos Δ/step (mm):  mean=%.2f  p95=%.2f  max=%.2f  "
        "(train ref mean/p95/max = %.1f/%.1f/%.1f)"
        % (gt_dp.mean(), np.percentile(gt_dp, 95), gt_dp.max(), *TRAIN_POS_STEP_MM)
    )
    print(
        "PRED pos Δ/step (mm):  mean=%.2f  p95=%.2f  max=%.2f"
        % (pred_dp.mean(), np.percentile(pred_dp, 95), pred_dp.max())
    )
    print(
        "GT   rot Δ/step (deg): mean=%.3f  p95=%.3f  max=%.3f  "
        "(train ref mean/p95/max = %.2f/%.2f/%.2f)"
        % (gt_dr.mean(), np.percentile(gt_dr, 95), gt_dr.max(), *TRAIN_ROT_STEP_DEG)
    )
    print(
        "PRED rot Δ/step (deg): mean=%.3f  p95=%.3f  max=%.3f"
        % (pred_dr.mean(), np.percentile(pred_dr, 95), pred_dr.max())
    )

    print("\n=== DECISION ===")
    rot_ratio = pred_dr.mean() / max(gt_dr.mean(), 1e-6)
    pos_ratio = pred_dp.mean() / max(gt_dp.mean(), 1e-6)

    # Absolute thresholds matter: online 40–150°/step is NOT the same as offline ~1–3°/step.
    if pred_dr.max() > 20.0 or pred_dr.mean() > 10.0:
        print(
            f"  Rotation FAIL: PRED Δ/step mean={pred_dr.mean():.1f}° max={pred_dr.max():.1f}° "
            f"(GT max={gt_dr.max():.1f}°). Model rotation head broken → 6D + retrain."
        )
    elif pred_dr.mean() > 3.0 * gt_dr.mean():
        print(
            f"  Rotation WARN: PRED noisier than GT ({rot_ratio:.1f}x mean, "
            f"pred max={pred_dr.max():.1f}° vs GT max={gt_dr.max():.1f}°). "
            "Some noise in weights; online jitter >> this points to deployment."
        )
    else:
        print(
            f"  Rotation OK offline (mean ratio {rot_ratio:.1f}x, max {pred_dr.max():.1f}°)."
        )

    if pred_dp.max() > 30.0 or pred_dp.mean() > 15.0:
        print(
            f"  Position FAIL: PRED Δ/step mean={pred_dp.mean():.1f}mm max={pred_dp.max():.1f}mm."
        )
    elif pred_dp.mean() > 3.0 * gt_dp.mean():
        print(
            f"  Position WARN: PRED noisier than GT ({pos_ratio:.1f}x mean, "
            f"max {pred_dp.max():.1f}mm vs GT {gt_dp.max():.1f}mm)."
        )
    else:
        print(f"  Position OK offline (mean ratio {pos_ratio:.1f}x).")

    if pred_dr.max() < 15.0 and pred_dp.max() < 30.0:
        print(
            "  If robot still shows 40–150° jumps or 30mm+ skips ONLINE: "
            "deployment bug (tcp_start / relative frame, merge quat blend, movel, live camera) — "
            "not explained by offline raw policy output alone."
        )

    # ── tcp_start 绝对范围检验 (仅当 --tcp-start 提供时) ─────────────────────
    tcp_start_xyz = np.array(args.tcp_start) if args.tcp_start is not None else None
    if tcp_start_xyz is not None:
        abs_pos = gt[:, POS] + tcp_start_xyz          # 所有帧折算为绝对坐标 (m)
        abs_min = abs_pos.min(axis=0)
        abs_max = abs_pos.max(axis=0)
        abs_mean = abs_pos.mean(axis=0)
        print("\n=== tcp_start 绝对范围 ===")
        print(f"  tcp_start: x={tcp_start_xyz[0]:.3f}  y={tcp_start_xyz[1]:.3f}  z={tcp_start_xyz[2]:.3f}  (m)")
        for i, ax_name in enumerate(["X", "Y", "Z"]):
            print(f"  {ax_name}: [{abs_min[i]:.3f}, {abs_max[i]:.3f}] m  (mean={abs_mean[i]:.3f})")
        print("  → 瓶子绝对位置应在上表范围内; 否则 tcp_start 偏离训练起点.")

    # ── plots ────────────────────────────────────────────────────────────────
    n_rows = 3 if tcp_start_xyz is not None else 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 4 * n_rows))
    m0 = ep_a == np.unique(ep_a)[0]
    names = list(action_names[:3])
    for j, nm in enumerate(names):
        axes[0, 0].plot(gt[m0, j], label=f"GT {nm}")
        axes[0, 0].plot(pred[m0, j], "--", label=f"pred {nm}")
    axes[0, 0].set_title("EE position ep0: GT vs pred")
    axes[0, 0].legend(fontsize=7)

    axes[0, 1].plot(rot_err, alpha=0.8)
    axes[0, 1].set_title("rotation geodesic error vs GT (deg)")
    axes[0, 1].set_xlabel("frame")

    axes[1, 0].hist(gt_dr, bins=40, alpha=0.6, label="GT", density=True)
    axes[1, 0].hist(pred_dr, bins=40, alpha=0.6, label="pred", density=True)
    axes[1, 0].axvline(TRAIN_ROT_STEP_DEG[2], color="k", ls=":", label="train max")
    axes[1, 0].set_title("rotation Δ/step (deg)")
    axes[1, 0].legend(fontsize=7)

    axes[1, 1].hist(gt_dp, bins=40, alpha=0.6, label="GT", density=True)
    axes[1, 1].hist(pred_dp, bins=40, alpha=0.6, label="pred", density=True)
    axes[1, 1].axvline(TRAIN_POS_STEP_MM[2], color="k", ls=":", label="train max mm")
    axes[1, 1].set_title("position Δ/step (mm)")
    axes[1, 1].legend(fontsize=7)

    if tcp_start_xyz is not None:
        # 第三行: 绝对坐标包络 (训练轨迹在绝对空间的分布)
        ax_xl = axes[2, 0]
        ax_yz = axes[2, 1]
        # 左图: X-Z 平面 (俯视方向对应水平面)
        ax_xl.scatter(abs_pos[:, 0], abs_pos[:, 2], s=1, alpha=0.3, label="GT frames")
        ax_xl.scatter([tcp_start_xyz[0]], [tcp_start_xyz[2]], s=80, color="red",
                      zorder=5, label=f"tcp_start ({tcp_start_xyz[0]:.3f}, {tcp_start_xyz[2]:.3f})")
        ax_xl.set_xlabel("abs X (m)")
        ax_xl.set_ylabel("abs Z (m)")
        ax_xl.set_title("绝对坐标包络 X-Z  (tcp_start=红点)")
        ax_xl.legend(fontsize=7)
        ax_xl.set_aspect("equal", adjustable="datalim")
        # 右图: X-Y 平面
        ax_yz.scatter(abs_pos[:, 0], abs_pos[:, 1], s=1, alpha=0.3, label="GT frames")
        ax_yz.scatter([tcp_start_xyz[0]], [tcp_start_xyz[1]], s=80, color="red",
                      zorder=5, label=f"tcp_start ({tcp_start_xyz[0]:.3f}, {tcp_start_xyz[1]:.3f})")
        ax_yz.set_xlabel("abs X (m)")
        ax_yz.set_ylabel("abs Y (m)")
        ax_yz.set_title("绝对坐标包络 X-Y  (tcp_start=红点)")
        ax_yz.legend(fontsize=7)
        ax_yz.set_aspect("equal", adjustable="datalim")

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=130)
    print(f"\nSaved plot: {args.output.resolve()}")


if __name__ == "__main__":
    main()
