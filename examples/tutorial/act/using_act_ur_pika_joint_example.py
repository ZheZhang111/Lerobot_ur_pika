#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
import time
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
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.robots.ur_pika import URPika, URPikaConfig
from lerobot.utils.control_utils import is_headless

DEFAULT_DATASET_REPO_ID = "local/ur7e_pika/change_position/lerobot_10fps_joint"
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "ur7e_pika" / "change_position" / "lerobot_10fps_joint"
DEFAULT_POLICY_PATH = PROJECT_ROOT / "outputs" / "act_change_position" / "checkpoints" / "best" / "pretrained_model"

JOINT_KEYS = tuple(f"joint_{index}.pos" for index in range(1, 7))
GRIPPER_KEY = "gripper.pos"

INIT_JOINT_TARGET_RAD = {
    "joint_1.pos": -0.139626,
    "joint_2.pos": -1.651605,
    "joint_3.pos": -1.500110,
    "joint_4.pos": -1.283864,
    "joint_5.pos": 1.481785,
    "joint_6.pos": -3.105639,
}

INIT_COMMAND_PERIOD_S = 0.5
INIT_TIMEOUT_S = 30.0
JOINT_TOLERANCE_RAD = 0.05
GRIPPER_TOLERANCE_MM = 1.0
POLICY_STEP_PERIOD_S = 0.1
CAMERA_WINDOW_NAME = "UR Pika Wrist Camera (Sent To ACT)"
CAMERA_FRAME_TIMEOUT_MS = 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a trained ACT policy on UR + Pika in joint control mode.",
    )
    parser.add_argument("--policy-path", type=Path, default=DEFAULT_POLICY_PATH)
    parser.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--robot-ip", default="192.168.1.15")
    parser.add_argument("--gripper-port", default="/dev/ttyUSB0")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--n-action-steps", type=int, default=None)
    parser.add_argument("--control-period-s", type=float, default=POLICY_STEP_PERIOD_S)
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
) -> None:
    print(f"\nStep {step}", flush=True)
    print_named_values("Current robot state:", current_state, [*JOINT_KEYS, GRIPPER_KEY])
    print_named_values("Predicted next robot state:", predicted_state, [*JOINT_KEYS, GRIPPER_KEY])
    print_named_values("Applied state after clipping:", applied_state, [*JOINT_KEYS, GRIPPER_KEY])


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


def build_initialization_action(robot: URPika) -> dict[str, float]:
    return {
        **INIT_JOINT_TARGET_RAD,
        GRIPPER_KEY: float(robot.config.gripper_max_mm),
    }


def max_joint_error_rad(observation: dict[str, object]) -> float:
    return max(abs(float(observation[key]) - INIT_JOINT_TARGET_RAD[key]) for key in JOINT_KEYS)


def is_initialized(observation: dict[str, object], robot: URPika) -> bool:
    return (
        max_joint_error_rad(observation) <= JOINT_TOLERANCE_RAD
        and float(observation[GRIPPER_KEY]) >= float(robot.config.gripper_max_mm) - GRIPPER_TOLERANCE_MM
    )


def initialize_robot_pose(
    robot: URPika,
    camera_key: str,
    display_enabled: bool,
) -> None:
    init_action = build_initialization_action(robot)
    print_named_values("Initialization joint target:", init_action, JOINT_KEYS)
    print(f"Initialization gripper target: {init_action[GRIPPER_KEY]:.2f} mm", flush=True)

    deadline = time.monotonic() + INIT_TIMEOUT_S
    attempt = 0

    while True:
        if time.monotonic() > deadline:
            raise TimeoutError(
                "Timed out waiting for the startup pose. "
                f"Joint tolerance={JOINT_TOLERANCE_RAD:.3f} rad, "
                f"gripper target>={float(robot.config.gripper_max_mm) - GRIPPER_TOLERANCE_MM:.2f} mm"
            )

        attempt += 1
        robot.send_action(init_action)
        observation = robot.get_observation()
        camera_frame = attach_fresh_camera_frame(robot, observation, camera_key)
        show_camera_frame(camera_frame, display_enabled)
        joint_error = max_joint_error_rad(observation)
        gripper_mm = float(observation[GRIPPER_KEY])

        print(
            f"[init {attempt}] max_joint_error={joint_error:.6f} rad | "
            f"gripper={gripper_mm:.2f} mm | "
            f"camera={describe_camera_frame(camera_frame)}",
            flush=True,
        )

        if is_initialized(observation, robot):
            print("Initialization complete. Starting policy.", flush=True)
            return

        time.sleep(INIT_COMMAND_PERIOD_S)


def load_policy(policy_path: Path, device: str, n_action_steps: int | None) -> ACTPolicy:
    cli_overrides = [f"--device={device}"]
    if n_action_steps is not None:
        cli_overrides.append(f"--n_action_steps={n_action_steps}")

    config = PreTrainedConfig.from_pretrained(str(policy_path), cli_overrides=cli_overrides)
    if not isinstance(config, ACTConfig):
        raise TypeError(f"Expected an ACTConfig, got {type(config).__name__}")
    policy = ACTPolicy.from_pretrained(str(policy_path), config=config)
    policy.reset()
    return policy


def make_processors(
    policy: ACTPolicy,
    model_path: Path,
    dataset_metadata: LeRobotDatasetMetadata,
    device: torch.device,
):
    try:
        return make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=str(model_path),
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )
    except FileNotFoundError:
        return make_pre_post_processors(
            policy_cfg=policy.config,
            dataset_stats=dataset_metadata.stats,
        )


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    model_path = args.policy_path
    display_enabled = not is_headless()
    dataset_metadata = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    policy = load_policy(model_path, args.device, args.n_action_steps)
    preprocess, postprocess = make_processors(policy, model_path, dataset_metadata, device)

    robot = URPika(
        URPikaConfig(
            robot_ip=args.robot_ip,
            gripper_port=args.gripper_port,
            control_mode="joint",
            calibration_dir=args.calibration_dir,
        )
    )

    camera_key = next(iter(robot.cameras))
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

    print(f"Resolved policy path: {model_path}", flush=True)
    print(f"Dataset root: {args.dataset_root}", flush=True)
    print(f"Policy device: {device}", flush=True)
    print(f"Policy chunk_size: {policy.config.chunk_size}", flush=True)
    print(f"Policy n_action_steps: {policy.config.n_action_steps}", flush=True)
    print(f"Policy image keys: {list(policy.config.image_features)}", flush=True)
    print(f"Dataset action names: {dataset_metadata.features['action']['names']}", flush=True)

    robot.connect()
    try:
        if display_enabled:
            print(f"Displaying camera stream from: {camera_key}", flush=True)
        else:
            print("Camera display disabled because the environment is headless.", flush=True)

        initialize_robot_pose(robot, camera_key, display_enabled)
        time.sleep(1.0)
        policy.reset()

        for step in range(args.steps):
            loop_start = time.perf_counter()
            observation = robot.get_observation()
            camera_frame = attach_fresh_camera_frame(robot, observation, camera_key)
            show_camera_frame(camera_frame, display_enabled)

            obs_frame = build_inference_frame(
                observation=observation,
                ds_features=dataset_metadata.features,
                device=device,
                robot_type=robot.robot_type,
            )

            missing_image_keys = [key for key in policy.config.image_features if key not in obs_frame]
            if missing_image_keys:
                raise ValueError(
                    f"Missing image inputs required by ACT: {missing_image_keys}. "
                    f"Available inputs: {list(obs_frame)}"
                )

            print(f"\nStep {step + 1} camera sent to ACT: {describe_camera_frame(camera_frame)}", flush=True)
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

            print_state_transition(step + 1, current_state, predicted_state, applied_state)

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
