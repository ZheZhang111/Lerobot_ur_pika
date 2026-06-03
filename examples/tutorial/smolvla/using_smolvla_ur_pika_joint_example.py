#!/usr/bin/env python3

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cv2
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.cameras.pika.configuration_pika import PikaCameraConfig, PikaCameraSource
from lerobot.robots.ur_pika import URPika, URPikaConfig
from lerobot.utils.control_utils import is_headless

DEFAULT_DATASET_REPO_ID = "local/pika_ur7e_peg_insertion"
DEFAULT_DATASET_ROOT = "/home/tashan/lerobot/data/pika_ur7e_peg_insertion"
DEFAULT_POLICY_PATH = (
    "/home/tashan/lerobot/outputs/smolvla_ur7e_peg_lora/checkpoints/best/pretrained_model"
)
DEFAULT_TASK = "peg insertion with pika teleoperated UR7e arm"

JOINT_KEYS = tuple(f"joint_{index}.pos" for index in range(1, 7))
GRIPPER_KEY = "gripper.pos"

INIT_JOINT_TARGET_RAD = {
    "joint_1.pos": 0.0090,
    "joint_2.pos": -1.5036,
    "joint_3.pos": -1.6762,
    "joint_4.pos": -1.4696,
    "joint_5.pos": 1.4066,
    "joint_6.pos": -3.6510,
}
INIT_GRIPPER_TARGET_MM = 96.0

INIT_COMMAND_PERIOD_S = 0.5
INIT_TIMEOUT_S = 60.0
JOINT_TOLERANCE_RAD = 0.05
GRIPPER_TOLERANCE_MM = 1.0
POLICY_STEP_PERIOD_S = 0.05
DEFAULT_POLICY_STEPS = 600
# SmolVLA training chunk_size=50; n_action_steps should match to avoid per-step re-inference.
DEFAULT_N_ACTION_STEPS = 50
DEPLOY_MOVEJ_VELOCITY = 0.7
# With servoj_t=0.2, robot only executes 25% of each command → effective 0.025 rad / 50ms.
# clip=0.1 is safe because the 4x servoj damping prevents rapid OOD drift.
DEPLOY_JOINT_MAX_RELATIVE_TARGET_RAD = 0.1
# 10 mm/step gripper limit (also damped by servoj_t=0.2 factor).
DEPLOY_GRIPPER_MAX_RELATIVE_TARGET_MM = 10.0
GRIPPER_MAX_MM = 97.0
CAMERA_WINDOW_NAME = "UR Pika Wrist Camera (Sent To SmolVLA)"
CAMERA_FRAME_TIMEOUT_MS = 1000
DEFAULT_REALSENSE_SERIAL = "315122271368"


@dataclass(frozen=True)
class InitTargets:
    joint_target_rad: dict[str, float]
    gripper_target_mm: float


def resolve_init_targets(
    dataset_metadata: LeRobotDatasetMetadata,
    dataset_root: Path,
    episode_index: int | None,
    gripper_max_mm: float,
) -> InitTargets:
    if episode_index is None:
        gripper_mm = min(INIT_GRIPPER_TARGET_MM, gripper_max_mm)
        return InitTargets(joint_target_rad=dict(INIT_JOINT_TARGET_RAD), gripper_target_mm=gripper_mm)

    import pandas as pd

    parquet_glob = str(dataset_root / "data" / "chunk-*" / "file-*.parquet")
    parquet_files = sorted(glob.glob(parquet_glob))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {dataset_root / 'data'}")

    state_names = dataset_metadata.features["observation.state"]["names"]
    for parquet_path in parquet_files:
        df = pd.read_parquet(parquet_path, columns=["episode_index", "frame_index", "observation.state"])
        row = df[(df["episode_index"] == episode_index) & (df["frame_index"] == 0)]
        if row.empty:
            continue
        state = np.asarray(row.iloc[0]["observation.state"], dtype=np.float64)
        joint_target = {name: float(state[index]) for index, name in enumerate(state_names) if name in JOINT_KEYS}
        if len(joint_target) != len(JOINT_KEYS):
            raise ValueError(f"Episode {episode_index} state is missing joint keys: {joint_target}")
        gripper_mm = min(float(state[state_names.index(GRIPPER_KEY)]), gripper_max_mm)
        return InitTargets(joint_target_rad=joint_target, gripper_target_mm=gripper_mm)

    raise ValueError(f"Episode {episode_index} frame 0 not found in dataset under {dataset_root}")


def resolve_task_description(
    dataset_metadata: LeRobotDatasetMetadata,
    task_override: str | None,
) -> str:
    if task_override is not None:
        task = task_override
    elif dataset_metadata.tasks is not None and len(dataset_metadata.tasks) > 0:
        task = str(dataset_metadata.tasks.index[0])
    else:
        task = DEFAULT_TASK
    return task if task.endswith("\n") else f"{task}\n"


def resolve_dataset_camera_key(dataset_metadata: LeRobotDatasetMetadata) -> str:
    image_keys = [key for key in dataset_metadata.features if key.startswith("observation.images.")]
    if len(image_keys) != 1:
        raise ValueError(
            "Expected exactly one camera feature in the dataset metadata, got: "
            f"{image_keys or 'none'}"
        )
    return image_keys[0].removeprefix("observation.images.")


def build_robot_cameras(
    camera_key: str,
    realsense_serial: str | None = None,
) -> dict[str, PikaCameraConfig]:
    return {
        camera_key: PikaCameraConfig(
            source=PikaCameraSource.REALSENSE_COLOR,
            width=640,
            height=480,
            fps=30,
            realsense_serial_number=realsense_serial,
            warmup_s=5.0,
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a trained SmolVLA policy (full or LoRA) on UR + Pika in joint control mode.",
    )
    parser.add_argument("--policy-path", type=Path, default=DEFAULT_POLICY_PATH)
    parser.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--robot-ip", default="192.168.1.15")
    parser.add_argument("--gripper-port", default="/dev/ttyUSB0")
    parser.add_argument(
        "--realsense-serial",
        default=None,
        help="RealSense serial on the Pika rig. Defaults to PIKA_REALSENSE_SERIAL env or auto-detect.",
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Language instruction (must match training). Default: first task in dataset meta/tasks.parquet.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_POLICY_STEPS,
        help="Number of closed-loop control cycles on the real robot.",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=DEFAULT_N_ACTION_STEPS,
        help=(
            "Actions consumed from the predicted chunk before re-inferring. "
            "Must match training chunk_size (50) to avoid per-step flow-matching re-sampling which "
            "causes high-frequency oscillation. Use 1 only for debugging / ablation."
        ),
    )
    parser.add_argument(
        "--control-period-s",
        type=float,
        default=POLICY_STEP_PERIOD_S,
        help="Seconds between policy commands; 0.05 matches dataset fps=20.",
    )
    parser.add_argument(
        "--init-episode-index",
        type=int,
        default=None,
        help="Use frame 0 of this dataset episode for init pose. Default: dataset mean pose.",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=PROJECT_ROOT / "calibration" / "ur_pika",
    )
    return parser.parse_args()


def print_named_values(
    title: str,
    values: dict[str, float],
    keys: tuple[str, ...] | list[str] | None = None,
) -> None:
    print(title, flush=True)
    ordered_keys = keys if keys is not None else values.keys()
    for key in ordered_keys:
        print(f"  {key}: {float(values[key]):.6f}", flush=True)


def print_state_transition(
    step: int,
    current_state: dict[str, float],
    predicted_state: dict[str, float],
    applied_state: dict[str, float],
    actual_delta: dict[str, float] | None = None,
) -> None:
    print(f"\nStep {step}", flush=True)
    print_named_values("Current robot state:", current_state, [*JOINT_KEYS, GRIPPER_KEY])
    print_named_values("Predicted next robot state:", predicted_state, [*JOINT_KEYS, GRIPPER_KEY])
    print_named_values("Applied state after clipping:", applied_state, [*JOINT_KEYS, GRIPPER_KEY])

    # Clip diagnostics: which joints were clipped and by how much.
    clipped = {}
    for key in JOINT_KEYS:
        gap = predicted_state[key] - current_state[key]
        applied_gap = applied_state[key] - current_state[key]
        if abs(gap) > 1e-6 and abs(applied_gap) < abs(gap) - 1e-4:
            clipped[key] = (gap, applied_gap)
    gripper_gap = predicted_state[GRIPPER_KEY] - current_state[GRIPPER_KEY]
    applied_gripper_gap = applied_state[GRIPPER_KEY] - current_state[GRIPPER_KEY]
    if abs(gripper_gap) > 1e-4 and abs(applied_gripper_gap) < abs(gripper_gap) - 0.1:
        clipped[GRIPPER_KEY] = (gripper_gap, applied_gripper_gap)

    if clipped:
        clip_parts = [
            f"{k}: want {v[0]:+.4f} got {v[1]:+.4f}"
            for k, v in clipped.items()
        ]
        print(f"  [CLIPPED] {' | '.join(clip_parts)}", flush=True)

    # Actual movement: how far the robot physically moved since last observation.
    if actual_delta is not None:
        max_joint_delta = max(abs(actual_delta[k]) for k in JOINT_KEYS)
        gripper_delta = abs(actual_delta[GRIPPER_KEY])
        print(
            f"  [ACTUAL MOVE] max_joint={max_joint_delta:.4f} rad  gripper={gripper_delta:.2f} mm",
            flush=True,
        )


def describe_camera_frame(frame: np.ndarray) -> str:
    return (
        f"shape={tuple(frame.shape)}, dtype={frame.dtype}, "
        f"min={int(frame.min())}, max={int(frame.max())}, mean={float(frame.mean()):.2f}"
    )


def prepare_frame_for_display(frame: np.ndarray) -> np.ndarray:
    display_frame = np.asarray(frame)
    if display_frame.ndim != 3:
        raise ValueError(f"Expected a 3D image array, got shape={display_frame.shape}")

    if display_frame.shape[0] == 3 and display_frame.shape[-1] != 3:
        display_frame = np.transpose(display_frame, (1, 2, 0))

    if np.issubdtype(display_frame.dtype, np.floating):
        max_value = float(display_frame.max()) if display_frame.size else 0.0
        if max_value <= 1.0:
            display_frame = np.clip(display_frame * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            display_frame = np.clip(display_frame, 0.0, 255.0).astype(np.uint8)
    else:
        display_frame = np.clip(display_frame, 0, 255).astype(np.uint8, copy=False)

    display_frame = np.ascontiguousarray(display_frame)
    return cv2.cvtColor(display_frame, cv2.COLOR_RGB2BGR)


def show_camera_frame(frame: np.ndarray, display_enabled: bool) -> None:
    if not display_enabled:
        return

    cv2.imshow(CAMERA_WINDOW_NAME, prepare_frame_for_display(frame))
    cv2.waitKey(1)


def attach_fresh_camera_frame(
    robot: URPika,
    observation: dict[str, object],
    camera_key: str,
) -> np.ndarray:
    frame = robot.cameras[camera_key].async_read(timeout_ms=CAMERA_FRAME_TIMEOUT_MS)
    observation[camera_key] = frame
    return frame


def build_initialization_action(init_targets: InitTargets) -> dict[str, float]:
    return {
        **init_targets.joint_target_rad,
        GRIPPER_KEY: init_targets.gripper_target_mm,
    }


def max_joint_error_rad(observation: dict[str, object], init_targets: InitTargets) -> float:
    return max(
        abs(float(observation[key]) - init_targets.joint_target_rad[key]) for key in JOINT_KEYS
    )


def is_initialized(observation: dict[str, object], init_targets: InitTargets) -> bool:
    gripper_error_mm = abs(float(observation[GRIPPER_KEY]) - init_targets.gripper_target_mm)
    return (
        max_joint_error_rad(observation, init_targets) <= JOINT_TOLERANCE_RAD
        and gripper_error_mm <= GRIPPER_TOLERANCE_MM
    )


def initialize_robot_pose(
    robot: URPika,
    camera_key: str,
    display_enabled: bool,
    init_targets: InitTargets,
) -> None:
    init_action = build_initialization_action(init_targets)
    print_named_values("Initialization joint target:", init_action, JOINT_KEYS)
    print(f"Initialization gripper target: {init_action[GRIPPER_KEY]:.2f} mm", flush=True)

    # Init is a large point-to-point movement. Switch to movej so the robot can
    # reach the target in one smooth trajectory, regardless of the streaming
    # control mode used during the main policy rollout.
    saved_use_servoj = robot.config.use_servoj
    saved_clip = robot.config.joint_max_relative_target_rad
    robot.config.use_servoj = False
    robot.config.joint_max_relative_target_rad = 0.35

    deadline = time.monotonic() + INIT_TIMEOUT_S
    attempt = 0
    observation: dict[str, object] = {}

    try:
        while True:
            if time.monotonic() > deadline:
                gripper_mm = float(observation[GRIPPER_KEY])
                raise TimeoutError(
                    "Timed out waiting for the startup pose. "
                    f"max_joint_error={max_joint_error_rad(observation, init_targets):.6f} rad "
                    f"(tolerance {JOINT_TOLERANCE_RAD:.3f}), "
                    f"gripper={gripper_mm:.2f} mm "
                    f"(target {init_targets.gripper_target_mm:.2f} ± {GRIPPER_TOLERANCE_MM:.1f} mm)"
                )

            attempt += 1
            robot.send_action(init_action)
            observation = robot.get_observation()
            camera_frame = attach_fresh_camera_frame(robot, observation, camera_key)
            show_camera_frame(camera_frame, display_enabled)
            joint_error = max_joint_error_rad(observation, init_targets)
            gripper_mm = float(observation[GRIPPER_KEY])

            print(
                f"[init {attempt}] max_joint_error={joint_error:.6f} rad | "
                f"gripper={gripper_mm:.2f} mm | "
                f"camera={describe_camera_frame(camera_frame)}",
                flush=True,
            )

            if is_initialized(observation, init_targets):
                print("Initialization complete. Starting policy.", flush=True)
                return

            time.sleep(INIT_COMMAND_PERIOD_S)
    finally:
        robot.config.use_servoj = saved_use_servoj
        robot.config.joint_max_relative_target_rad = saved_clip


def unwrap_inference_policy(policy: torch.nn.Module) -> torch.nn.Module:
    """PeftModel wraps SmolVLAPolicy; expose select_action/reset on the inner policy."""
    base = policy
    if hasattr(base, "base_model") and hasattr(base.base_model, "select_action"):
        base = base.base_model
    return base


def load_policy(
    policy_path: Path,
    device: str,
    n_action_steps: int,
    dataset_metadata: LeRobotDatasetMetadata,
) -> torch.nn.Module:
    policy_path = policy_path.resolve()
    cli_overrides = [
        f"--device={device}",
        f"--n_action_steps={n_action_steps}",
    ]
    config = PreTrainedConfig.from_pretrained(str(policy_path), cli_overrides=cli_overrides)
    if not isinstance(config, SmolVLAConfig):
        raise TypeError(f"Expected a SmolVLAConfig, got {type(config).__name__}")

    # make_policy uses cfg.pretrained_path as the checkpoint/adapter directory (see TrainPipelineConfig).
    config.pretrained_path = policy_path

    policy = make_policy(config, ds_meta=dataset_metadata)
    inference_policy = unwrap_inference_policy(policy)
    inference_policy.eval()
    inference_policy.reset()

    loaded_n = getattr(inference_policy.config, "n_action_steps", None)
    loaded_chunk = getattr(inference_policy.config, "chunk_size", None)
    if loaded_n is not None and loaded_chunk is not None and loaded_n != loaded_chunk:
        print(
            f"[WARNING] n_action_steps={loaded_n} != chunk_size={loaded_chunk}. "
            "SmolVLA will re-sample from flow matching every step → expect high-frequency oscillation. "
            f"Pass --n-action-steps {loaded_chunk} to match training.",
            flush=True,
        )

    return inference_policy


def make_processors(
    policy: torch.nn.Module,
    model_path: Path,
    dataset_metadata: LeRobotDatasetMetadata,
    device: torch.device,
):
    policy_cfg = policy.config
    try:
        return make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=str(model_path),
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )
    except FileNotFoundError:
        return make_pre_post_processors(
            policy_cfg=policy_cfg,
            dataset_stats=dataset_metadata.stats,
        )


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    model_path = args.policy_path.resolve()
    display_enabled = not is_headless()
    dataset_metadata = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    camera_key = resolve_dataset_camera_key(dataset_metadata)
    task_description = resolve_task_description(dataset_metadata, args.task)
    realsense_serial = args.realsense_serial or os.getenv("PIKA_REALSENSE_SERIAL") or DEFAULT_REALSENSE_SERIAL
    robot_type = dataset_metadata.info.get("robot_type", "ur_pika_joint")

    policy = load_policy(model_path, args.device, args.n_action_steps, dataset_metadata)
    preprocess, postprocess = make_processors(policy, model_path, dataset_metadata, device)

    init_targets = resolve_init_targets(
        dataset_metadata,
        args.dataset_root,
        args.init_episode_index,
        gripper_max_mm=GRIPPER_MAX_MM,
    )

    robot = URPika(
        URPikaConfig(
            robot_ip=args.robot_ip,
            gripper_port=args.gripper_port,
            control_mode="joint",
            calibration_dir=args.calibration_dir,
            cameras=build_robot_cameras(camera_key, realsense_serial=realsense_serial),
            gripper_max_mm=GRIPPER_MAX_MM,
            gripper_max_relative_target_mm=DEPLOY_GRIPPER_MAX_RELATIVE_TARGET_MM,
            movej_velocity=DEPLOY_MOVEJ_VELOCITY,
            use_servoj=True,
            servoj_t=0.2,
            servoj_lookahead_time=0.1,
            servoj_gain=300,
            joint_max_relative_target_rad=DEPLOY_JOINT_MAX_RELATIVE_TARGET_RAD,
        )
    )

    expected_camera_feature = f"observation.images.{camera_key}"
    if expected_camera_feature not in dataset_metadata.features:
        raise ValueError(
            f"Dataset metadata does not contain camera feature '{expected_camera_feature}'. "
            f"Available features: {list(dataset_metadata.features)}"
        )
    if expected_camera_feature not in policy.config.image_features:
        raise ValueError(
            f"Policy expects image keys {list(policy.config.image_features)}, "
            f"but the robot exposes camera '{expected_camera_feature}'."
        )

    print(f"Using RealSense serial: {realsense_serial}", flush=True)
    print(f"Resolved policy path: {model_path}", flush=True)
    print(f"Dataset root: {args.dataset_root}", flush=True)
    print(f"Policy device: {device}", flush=True)
    print(f"Policy use_peft: {policy.config.use_peft}", flush=True)
    print(f"Policy chunk_size: {policy.config.chunk_size}", flush=True)
    print(f"Policy n_action_steps: {policy.config.n_action_steps}", flush=True)
    print(f"Policy image keys: {list(policy.config.image_features)}", flush=True)
    print(f"Task: {task_description!r}", flush=True)
    print(f"Robot type: {robot_type}", flush=True)
    print(f"Control period: {args.control_period_s:.3f} s (~{1.0 / args.control_period_s:.0f} Hz)", flush=True)
    print(
        f"Rollout: {args.steps} steps, ~{args.steps * args.control_period_s:.1f} s on robot",
        flush=True,
    )
    if args.init_episode_index is not None:
        print(f"Init pose from dataset episode: {args.init_episode_index}", flush=True)
    else:
        print("Init pose: dataset mean (override with --init-episode-index)", flush=True)

    robot.connect()
    try:
        if display_enabled:
            print(f"Displaying camera stream from: {camera_key}", flush=True)
        else:
            print("Camera display disabled because the environment is headless.", flush=True)

        initialize_robot_pose(robot, camera_key, display_enabled, init_targets)

        # Measure one warm-up inference so we can warn if the loop period is too short.
        _warmup_obs = robot.get_observation()
        _warmup_frame = attach_fresh_camera_frame(robot, _warmup_obs, camera_key)
        _warmup_obs_frame = build_inference_frame(
            observation=_warmup_obs,
            ds_features=dataset_metadata.features,
            device=device,
            task=task_description,
            robot_type=robot_type,
        )
        _t0 = time.perf_counter()
        with torch.inference_mode():
            _ = policy.select_action(preprocess(_warmup_obs_frame))
        _infer_ms = (time.perf_counter() - _t0) * 1000
        print(f"Warm-up inference latency: {_infer_ms:.1f} ms", flush=True)
        if _infer_ms > args.control_period_s * 1000:
            print(
                f"[WARNING] Inference ({_infer_ms:.1f} ms) > control period "
                f"({args.control_period_s * 1000:.0f} ms). "
                f"Effective Hz will be ~{1000 / _infer_ms:.1f} Hz on re-inference steps. "
                "Consider larger --n-action-steps or larger --control-period-s.",
                flush=True,
            )
        policy.reset()
        time.sleep(1.0)
        policy.reset()

        prev_applied_state: dict[str, float] | None = None

        for step in range(args.steps):
            loop_start = time.perf_counter()
            observation = robot.get_observation()
            camera_frame = attach_fresh_camera_frame(robot, observation, camera_key)
            show_camera_frame(camera_frame, display_enabled)

            # Actual movement since last step: current obs minus last applied command.
            # Reveals whether the robot physically tracked the commanded target.
            actual_delta: dict[str, float] | None = None
            if prev_applied_state is not None:
                actual_delta = {
                    key: float(observation[key]) - prev_applied_state[key]
                    for key in [*JOINT_KEYS, GRIPPER_KEY]
                }

            obs_frame = build_inference_frame(
                observation=observation,
                ds_features=dataset_metadata.features,
                device=device,
                task=task_description,
                robot_type=robot_type,
            )

            missing_image_keys = [key for key in policy.config.image_features if key not in obs_frame]
            if missing_image_keys:
                raise ValueError(
                    f"Missing image inputs required by SmolVLA: {missing_image_keys}. "
                    f"Available inputs: {list(obs_frame)}"
                )

            print(
                f"\nStep {step + 1} camera sent to SmolVLA: {describe_camera_frame(camera_frame)}",
                flush=True,
            )
            model_input = preprocess(obs_frame)

            with torch.inference_mode():
                action = policy.select_action(model_input)

            action = postprocess(action)
            robot_action = make_robot_action(action, dataset_metadata.features)
            applied_action = robot.send_action(robot_action)

            current_state = {key: float(observation[key]) for key in JOINT_KEYS}
            current_state[GRIPPER_KEY] = float(observation[GRIPPER_KEY])
            predicted_state = {key: float(robot_action[key]) for key in [*JOINT_KEYS, GRIPPER_KEY]}
            applied_state = {key: float(applied_action[key]) for key in [*JOINT_KEYS, GRIPPER_KEY]}
            prev_applied_state = applied_state

            elapsed_ms = (time.perf_counter() - loop_start) * 1000
            print(f"  [STEP TIME] elapsed={elapsed_ms:.0f} ms  (servoj_t={args.control_period_s} s, clip={DEPLOY_JOINT_MAX_RELATIVE_TARGET_RAD} rad)", flush=True)
            print_state_transition(step + 1, current_state, predicted_state, applied_state, actual_delta)

            remaining_sleep = args.control_period_s - (time.perf_counter() - loop_start)
            if remaining_sleep > 0:
                time.sleep(remaining_sleep)

        print("\nPolicy rollout finished.", flush=True)
        return 0
    finally:
        if display_enabled:
            cv2.destroyAllWindows()
        if robot.is_connected:
            robot.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
