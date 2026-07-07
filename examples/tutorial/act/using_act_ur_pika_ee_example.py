#!/usr/bin/env python3
"""ACT inference for UR + Pika in **EE Cartesian** mode (handheld grasp-bottle policy).

Handheld dataset (`pika_gripper`, 30 Hz):
  observation.state = [px, py, pz, qx, qy, qz, qw, gripper]  (relative to episode frame 0)
  action            = same layout (next-frame target in relative EE frame)
  cameras           = color + fisheye + depth (depth stored as colormap RGB)
  tactile           = 52-D (filled with dataset mean at deploy time; no sensor on UR rig)

Deploy flow:
  1. Joint-space init → fixed training start pose (tcp_start reproducible)
  2. Build relative EE observation from current TCP vs tcp_start
  3. ACT select_action (n_action_steps=1 + temporal ensemble)
  4. Map relative EE action → absolute TCP + safety mitigations

Example:
  python examples/tutorial/act/using_act_ur_pika_ee_example.py \\
    --policy-path outputs/act_pika_handheld_grasp_bottle_s6/checkpoints/last/pretrained_model \\
    --dataset-repo-id local/pika_handheld_grasp_bottle \\
    --dataset-root data/pika_handheld_grasp_bottle \\
    --robot-ip 192.168.1.15 \\
    --gripper-port /dev/ttyUSB0 \\
    --realsense-serial 315122272459 \\
    --steps 400 --control-period-s 0.033 \\
    --n-action-steps 1 --temporal-ensemble-coeff 0.01 \\
    --tcp-max-step-mm 10 --smooth-alpha 0.2 --freeze-rotation \\
    --init-gripper-mm 96
"""

from __future__ import annotations

import argparse
import os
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
from scipy.spatial.transform import Rotation

from lerobot.cameras.pika.configuration_pika import PikaCameraConfig, PikaCameraSource
from lerobot.cameras.pika.shared import resolve_fisheye_device
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.utils import make_robot_action, prepare_observation_for_inference
from lerobot.robots.ur_pika import URPika, URPikaConfig
from lerobot.robots.ur_pika.config_ur_pika import URPikaControlMode
from lerobot.utils.control_utils import is_headless

# ── Defaults ───────────────────────────────────────────────────────────────────
DEFAULT_DATASET_REPO_ID = "local/pika_handheld_grasp_bottle"
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data/pika_handheld_grasp_bottle"
DEFAULT_POLICY_PATH = (
    PROJECT_ROOT / "outputs/act_pika_handheld_grasp_bottle_s6/checkpoints/last/pretrained_model"
)
ROBOT_TYPE_PIKA_GRIPPER = "pika_gripper"

REL_POS_KEYS = ("px", "py", "pz")
REL_QUAT_KEYS = ("qx", "qy", "qz", "qw")
REL_STATE_KEYS = REL_POS_KEYS + REL_QUAT_KEYS
GRIPPER_ACTION_KEY = "gripper"
GRIPPER_KEY = "gripper.pos"
TCP_POS_KEYS = ("tcp_x.pos", "tcp_y.pos", "tcp_z.pos")
TCP_ROT_KEYS = ("tcp_rx.pos", "tcp_ry.pos", "tcp_rz.pos")
TCP_KEYS = TCP_POS_KEYS + TCP_ROT_KEYS

CAMERA_KEYS = ("color", "fisheye", "depth")
CAMERA_WINDOW_NAME = "ACT Handheld EE (color)"
CAMERA_FRAME_TIMEOUT_MS = 1000
DEFAULT_REALSENSE_SERIAL = "315122272459"

POLICY_STEP_PERIOD_S = 0.033  # 30 Hz, matches handheld dataset
DEFAULT_POLICY_STEPS = 400
GRIPPER_MAX_MM = 97.0
DEPLOY_GRIPPER_MAX_RELATIVE_TARGET_MM = 10.0
DEFAULT_TEMPORAL_ENSEMBLE_COEFF = 0.01
DEFAULT_TCP_MAX_STEP_MM = 10.0
DEFAULT_TCP_MAX_ROT_DEG = 1.5
DEFAULT_SMOOTH_ALPHA = 0.2
ONE_EURO_MIN_CUTOFF = 0.5
ONE_EURO_BETA = 0.01

ACTION_SKIP_POS_DELTA_M = 0.05
ACTION_SKIP_ROT_DELTA_RAD = 0.35

GRIP_CLOSE_TH = 35.0
GRIP_OPEN_TH = 65.0
GRIP_CLOSE_TARGET = 25.0

INIT_JOINT_TARGET_RAD: dict[str, float] = {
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
INIT_JOINT_TOLERANCE_RAD = 0.05
INIT_GRIPPER_TOLERANCE_MM = 1.0
_INIT_JOINT_KEYS = tuple(INIT_JOINT_TARGET_RAD.keys())


class OneEuro:
    def __init__(self, freq: float, min_cutoff: float = 0.5, beta: float = 0.01, dcutoff: float = 1.0):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0

    def _alpha(self, cutoff: float) -> float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        te = 1.0 / self.freq
        return 1.0 / (1.0 + tau / te)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0

    def __call__(self, x: float) -> float:
        if self._x_prev is None:
            self._x_prev = x
            return x
        dx = (x - self._x_prev) * self.freq
        ad = self._alpha(self.dcutoff)
        dx_hat = ad * dx + (1.0 - ad) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


def _closest_rotvec_branch(rvec_target: np.ndarray, rvec_ref: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(rvec_target)
    if angle < 1e-6:
        return rvec_target
    axis = rvec_target / angle
    rvec_antipodal = -(2.0 * np.pi - angle) * axis
    d1 = np.linalg.norm(rvec_target - rvec_ref)
    d2 = np.linalg.norm(rvec_antipodal - rvec_ref)
    return rvec_target if d1 <= d2 else rvec_antipodal


def tcp_to_relative_state(tcp_obs: dict, tcp_start: dict) -> dict[str, float]:
    dx = tcp_obs["tcp_x.pos"] - tcp_start["tcp_x.pos"]
    dy = tcp_obs["tcp_y.pos"] - tcp_start["tcp_y.pos"]
    dz = tcp_obs["tcp_z.pos"] - tcp_start["tcp_z.pos"]

    q_start = Rotation.from_rotvec([tcp_start[k] for k in TCP_ROT_KEYS])
    q_cur = Rotation.from_rotvec([tcp_obs[k] for k in TCP_ROT_KEYS])
    quat = (q_start.inv() * q_cur).as_quat()

    return {
        "px": dx,
        "py": dy,
        "pz": dz,
        "qx": float(quat[0]),
        "qy": float(quat[1]),
        "qz": float(quat[2]),
        "qw": float(quat[3]),
        GRIPPER_ACTION_KEY: float(tcp_obs[GRIPPER_KEY]),
    }


def relative_action_to_tcp(
    rel_action: dict,
    tcp_start: dict,
    rvec_current: np.ndarray | None = None,
) -> dict[str, float]:
    quat = np.array(
        [rel_action[k] for k in REL_QUAT_KEYS],
        dtype=np.float64,
    )
    norm = np.linalg.norm(quat)
    if norm > 1e-6:
        quat /= norm

    q_start = Rotation.from_rotvec([tcp_start[k] for k in TCP_ROT_KEYS])
    q_action = Rotation.from_quat(quat)
    rvec_raw = (q_start * q_action).as_rotvec()

    rvec_ref = rvec_current if rvec_current is not None else np.array([tcp_start[k] for k in TCP_ROT_KEYS])
    rvec = _closest_rotvec_branch(rvec_raw, rvec_ref)

    return {
        "tcp_x.pos": tcp_start["tcp_x.pos"] + rel_action["px"],
        "tcp_y.pos": tcp_start["tcp_y.pos"] + rel_action["py"],
        "tcp_z.pos": tcp_start["tcp_z.pos"] + rel_action["pz"],
        "tcp_rx.pos": float(rvec[0]),
        "tcp_ry.pos": float(rvec[1]),
        "tcp_rz.pos": float(rvec[2]),
        GRIPPER_KEY: float(rel_action[GRIPPER_ACTION_KEY]),
    }


def apply_ema_smooth(
    tcp_raw: dict,
    tcp_smooth_prev: dict | None,
    alpha: float,
    pos_filters: dict | None = None,
) -> dict:
    result: dict[str, float] = {}

    for k in TCP_POS_KEYS:
        if pos_filters is not None:
            result[k] = pos_filters[k](tcp_raw[k])
        elif tcp_smooth_prev is not None and alpha < 1.0:
            result[k] = alpha * tcp_raw[k] + (1.0 - alpha) * tcp_smooth_prev.get(k, tcp_raw[k])
        else:
            result[k] = tcp_raw[k]

    if tcp_smooth_prev is not None and alpha < 1.0:
        rvec_raw = np.array([tcp_raw[k] for k in TCP_ROT_KEYS])
        rvec_prev = np.array([tcp_smooth_prev.get(k, tcp_raw[k]) for k in TCP_ROT_KEYS])
        rvec_prev_norm = _closest_rotvec_branch(rvec_prev, rvec_raw)
        rvec_smooth = alpha * rvec_raw + (1.0 - alpha) * rvec_prev_norm
        for i, k in enumerate(TCP_ROT_KEYS):
            result[k] = float(rvec_smooth[i])
    else:
        for k in TCP_ROT_KEYS:
            result[k] = tcp_raw[k]

    result[GRIPPER_KEY] = tcp_raw[GRIPPER_KEY]
    return result


def check_action_jump(rel_action: dict, rel_prev_action: dict | None, step: int) -> bool:
    if rel_prev_action is None:
        return False

    pos_delta = np.linalg.norm(
        [rel_action[k] - rel_prev_action[k] for k in REL_POS_KEYS],
    )
    if pos_delta > ACTION_SKIP_POS_DELTA_M:
        print(
            f"  [SKIP] Step {step}: action pos jump {pos_delta * 1000:.1f}mm > "
            f"{ACTION_SKIP_POS_DELTA_M * 1000:.0f}mm",
            flush=True,
        )
        return True

    q_prev = np.array([rel_prev_action[k] for k in REL_QUAT_KEYS], dtype=np.float64)
    q_next = np.array([rel_action[k] for k in REL_QUAT_KEYS], dtype=np.float64)
    for q in (q_prev, q_next):
        n = np.linalg.norm(q)
        if n > 1e-6:
            q /= n
    rot_delta = np.linalg.norm((Rotation.from_quat(q_prev).inv() * Rotation.from_quat(q_next)).as_rotvec())
    if rot_delta > ACTION_SKIP_ROT_DELTA_RAD:
        print(
            f"  [SKIP] Step {step}: action rot jump {np.degrees(rot_delta):.1f}° > "
            f"{np.degrees(ACTION_SKIP_ROT_DELTA_RAD):.1f}°",
            flush=True,
        )
        return True
    return False


def apply_overrides(
    tcp_raw: dict,
    tcp_start: dict,
    grip_state: list[bool],
    freeze_rotation: bool,
    grip_hysteresis: bool,
    grip_close_target: float,
) -> dict:
    result = dict(tcp_raw)
    if freeze_rotation:
        for k in TCP_ROT_KEYS:
            result[k] = tcp_start[k]

    if grip_hysteresis:
        g = tcp_raw[GRIPPER_KEY]
        if not grip_state[0] and g < GRIP_CLOSE_TH:
            grip_state[0] = True
            print(f"  [GRIP] close (pred {g:.1f}mm < {GRIP_CLOSE_TH}mm)", flush=True)
        elif grip_state[0] and g > GRIP_OPEN_TH:
            grip_state[0] = False
            print(f"  [GRIP] open (pred {g:.1f}mm > {GRIP_OPEN_TH}mm)", flush=True)
        result[GRIPPER_KEY] = grip_close_target if grip_state[0] else GRIPPER_MAX_MM
    return result


def depth_to_colormap_rgb(depth_frame: np.ndarray) -> np.ndarray:
    depth_u8 = cv2.convertScaleAbs(np.asanyarray(depth_frame), alpha=0.03)
    depth_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)
    return cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)


def resolve_tactile_vector(
    dataset_stats: dict,
    fill: str,
) -> np.ndarray:
    tactile_stats = dataset_stats.get("observation.tactile")
    if tactile_stats is None:
        raise KeyError("Dataset stats missing observation.tactile")
    if fill == "zero":
        return np.zeros(len(tactile_stats["mean"]), dtype=np.float32)
    return np.asarray(tactile_stats["mean"], dtype=np.float32)


def resolve_policy_path(policy_path: Path) -> Path:
    """Resolve local checkpoint; fail clearly if missing."""
    resolved = policy_path.expanduser()
    if not resolved.is_absolute():
        resolved = (PROJECT_ROOT / resolved).resolve()
    else:
        resolved = resolved.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(
            f"Policy directory not found: {resolved}\n"
            "Expected a folder containing config.json, e.g.\n"
            "  outputs/act_pika_handheld_grasp_bottle_s6/checkpoints/last/pretrained_model"
        )
    return resolved


def resolve_init_gripper_mm(
    override_mm: float | None,
    gripper_max_mm: float,
) -> float:
    """Init uses absolute gripper width (mm), not relative EE coords from dataset frame 0."""
    target = INIT_GRIPPER_TARGET_MM if override_mm is None else override_mm
    return min(max(target, 0.0), gripper_max_mm)


def resolve_fisheye_index(fisheye_index: int | None, gripper_port: str | None) -> int:
    if fisheye_index is not None:
        return int(fisheye_index)
    env_device = os.getenv("PIKA_FISHEYE_DEVICE")
    if env_device:
        return resolve_fisheye_device(env_device, gripper_port=gripper_port)
    return resolve_fisheye_device(gripper_port=gripper_port)


def build_robot_cameras(
    realsense_serial: str | None,
    fisheye_index: int,
    gripper_port: str | None,
) -> dict[str, PikaCameraConfig]:
    common = dict(width=640, height=480, fps=30, warmup_s=5.0)
    # Fisheye first: RealSense connect can delay shared Pika SDK init; fisheye must be ready before rollout.
    return {
        "fisheye": PikaCameraConfig(
            source=PikaCameraSource.FISHEYE,
            fisheye_index=fisheye_index,
            port=gripper_port,
            **common,
        ),
        "color": PikaCameraConfig(
            source=PikaCameraSource.REALSENSE_COLOR,
            realsense_serial_number=realsense_serial,
            port=gripper_port,
            **common,
        ),
    }


def verify_cameras(robot: URPika, fisheye_index: int) -> None:
    """Fail fast if fisheye/color cannot produce frames (policy needs both)."""
    for key in ("fisheye", "color"):
        frame = robot.cameras[key].async_read(timeout_ms=5000)
        extra = f", fisheye_index={fisheye_index}" if key == "fisheye" else ""
        print(f"Camera '{key}' OK: shape={tuple(frame.shape)}{extra}", flush=True)


def read_camera_frames(robot: URPika) -> dict[str, np.ndarray]:
    return {
        key: robot.cameras[key].async_read(timeout_ms=CAMERA_FRAME_TIMEOUT_MS)
        for key in ("color", "fisheye")
    }


def read_depth_rgb_frame(robot: URPika, realsense_serial: str) -> np.ndarray:
    color_cam = robot.cameras["color"]
    rs_cam = color_cam.shared_device.get_realsense_camera(realsense_serial)
    if rs_cam is None:
        raise RuntimeError("RealSense backend unavailable for depth read.")
    success, depth = rs_cam.get_depth_frame()
    if not success or depth is None:
        raise RuntimeError("Failed to read depth frame from RealSense.")
    return depth_to_colormap_rgb(depth)


def build_handheld_obs_frame(
    tcp_obs: dict,
    tcp_start: dict,
    camera_frames: dict[str, np.ndarray],
    tactile_vector: np.ndarray,
    dataset_metadata: LeRobotDatasetMetadata,
    device: torch.device,
) -> dict:
    rel = tcp_to_relative_state(tcp_obs, tcp_start)
    state_names = dataset_metadata.features["observation.state"]["names"]
    observation = {
        "observation.state": np.array([rel[name] for name in state_names], dtype=np.float32),
        "observation.tactile": tactile_vector,
    }
    for cam_key, frame in camera_frames.items():
        observation[f"observation.images.{cam_key}"] = frame
    return prepare_observation_for_inference(
        observation,
        device,
        task=None,
        robot_type=ROBOT_TYPE_PIKA_GRIPPER,
    )


def initialize_robot_to_home(robot: URPika, gripper_target_mm: float) -> None:
    init_action = {
        **INIT_JOINT_TARGET_RAD,
        GRIPPER_KEY: min(gripper_target_mm, GRIPPER_MAX_MM),
    }
    print("Init: moving arm to training start joints...", flush=True)
    for k, v in INIT_JOINT_TARGET_RAD.items():
        print(f"  {k}: {v:.4f} rad", flush=True)

    saved_mode = robot.config.control_mode
    saved_use_servoj = robot.config.use_servoj
    saved_clip = robot.config.joint_max_relative_target_rad

    robot.config.control_mode = URPikaControlMode.JOINT
    robot.config.use_servoj = False
    # No per-step joint clip during large movej homing (avoids joint_4 stall warnings).
    robot.config.joint_max_relative_target_rad = None

    deadline = time.monotonic() + INIT_TIMEOUT_S
    attempt = 0
    obs: dict = {}
    try:
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Init timed out after {INIT_TIMEOUT_S}s.")
            attempt += 1
            robot.send_action(init_action)
            obs = robot.get_observation()
            joint_error = max(abs(float(obs[k]) - INIT_JOINT_TARGET_RAD[k]) for k in _INIT_JOINT_KEYS)
            gripper_mm = float(obs[GRIPPER_KEY])
            print(
                f"  [init {attempt}] max_joint_error={joint_error:.4f} rad | gripper={gripper_mm:.1f} mm",
                flush=True,
            )
            if (
                joint_error <= INIT_JOINT_TOLERANCE_RAD
                and abs(gripper_mm - init_action[GRIPPER_KEY]) <= INIT_GRIPPER_TOLERANCE_MM
            ):
                print("Init complete.", flush=True)
                break
            time.sleep(INIT_COMMAND_PERIOD_S)
    finally:
        robot.config.control_mode = saved_mode
        robot.config.use_servoj = saved_use_servoj
        robot.config.joint_max_relative_target_rad = saved_clip


def load_policy(
    policy_path: Path,
    device: str,
    n_action_steps: int | None,
    temporal_ensemble_coeff: float,
) -> ACTPolicy:
    effective_n_action_steps = n_action_steps if n_action_steps is not None else 1
    cli_overrides = [
        f"--device={device}",
        f"--n_action_steps={effective_n_action_steps}",
        f"--temporal_ensemble_coeff={temporal_ensemble_coeff}",
    ]
    config = PreTrainedConfig.from_pretrained(str(policy_path), cli_overrides=cli_overrides)
    if not isinstance(config, ACTConfig):
        raise TypeError(f"Expected ACTConfig, got {type(config).__name__}")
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


def show_frame(frame: np.ndarray, enabled: bool) -> None:
    if not enabled:
        return
    disp = np.ascontiguousarray(frame)
    if disp.ndim == 3 and disp.shape[0] == 3 and disp.shape[-1] != 3:
        disp = np.transpose(disp, (1, 2, 0))
    if np.issubdtype(disp.dtype, np.floating):
        disp = np.clip(disp * 255.0 if disp.max() <= 1.0 else disp, 0, 255).astype(np.uint8)
    else:
        disp = np.clip(disp, 0, 255).astype(np.uint8, copy=False)
    cv2.imshow(CAMERA_WINDOW_NAME, cv2.cvtColor(disp, cv2.COLOR_RGB2BGR))
    cv2.waitKey(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ACT handheld grasp-bottle policy on UR + Pika (EE / TCP mode).",
    )
    parser.add_argument("--policy-path", type=Path, default=DEFAULT_POLICY_PATH)
    parser.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--robot-ip", default="192.168.1.15")
    parser.add_argument("--gripper-port", default="/dev/ttyUSB0")
    parser.add_argument("--realsense-serial", default=None)
    parser.add_argument("--fisheye-index", type=int, default=None)
    parser.add_argument("--steps", type=int, default=DEFAULT_POLICY_STEPS)
    parser.add_argument("--n-action-steps", type=int, default=1)
    parser.add_argument("--control-period-s", type=float, default=POLICY_STEP_PERIOD_S)
    parser.add_argument("--temporal-ensemble-coeff", type=float, default=DEFAULT_TEMPORAL_ENSEMBLE_COEFF)
    parser.add_argument("--tcp-max-step-mm", type=float, default=DEFAULT_TCP_MAX_STEP_MM)
    parser.add_argument("--tcp-max-rot-deg", type=float, default=DEFAULT_TCP_MAX_ROT_DEG)
    parser.add_argument("--smooth-alpha", type=float, default=DEFAULT_SMOOTH_ALPHA)
    parser.add_argument("--use-one-euro", action="store_true", default=False)
    parser.add_argument("--freeze-rotation", action="store_true", default=True)
    parser.add_argument("--no-freeze-rotation", dest="freeze_rotation", action="store_false")
    parser.add_argument("--no-grip-hysteresis", action="store_true", default=False)
    parser.add_argument("--grip-close-target", type=float, default=GRIP_CLOSE_TARGET)
    parser.add_argument("--skip-init", action="store_true", default=False)
    parser.add_argument(
        "--init-gripper-mm",
        type=float,
        default=None,
        help=f"Absolute gripper width for init (default {INIT_GRIPPER_TARGET_MM} mm). "
        "Do NOT use dataset frame-0 gripper: pose is relative but gripper must be absolute mm.",
    )
    parser.add_argument(
        "--use-movel",
        action="store_true",
        default=False,
        help="Use movel instead of servol for TCP tracking (debug only).",
    )
    parser.add_argument(
        "--tactile-fill",
        choices=("mean", "zero"),
        default="mean",
        help="Fill missing tactile sensor with dataset mean or zeros.",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=PROJECT_ROOT / "calibration" / "ur_pika",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    model_path = resolve_policy_path(args.policy_path)
    display_enabled = not is_headless()
    realsense_serial = (
        args.realsense_serial or os.getenv("PIKA_REALSENSE_SERIAL") or DEFAULT_REALSENSE_SERIAL
    )
    fisheye_index = resolve_fisheye_index(args.fisheye_index, args.gripper_port)

    if args.temporal_ensemble_coeff is not None and args.n_action_steps not in (None, 1):
        raise ValueError("temporal_ensemble_coeff requires --n-action-steps 1.")

    dataset_metadata = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    tactile_vector = resolve_tactile_vector(dataset_metadata.stats, args.tactile_fill)
    init_gripper_mm = resolve_init_gripper_mm(args.init_gripper_mm, GRIPPER_MAX_MM)

    policy = load_policy(model_path, args.device, args.n_action_steps, args.temporal_ensemble_coeff)
    preprocess, postprocess = make_processors(policy, model_path, dataset_metadata, device)

    tcp_step_m = args.tcp_max_step_mm / 1000.0
    tcp_rot_rad = np.radians(args.tcp_max_rot_deg)

    servol_t = args.control_period_s
    servol_lookahead = max(0.03, args.control_period_s * 3.0)

    robot = URPika(
        URPikaConfig(
            robot_ip=args.robot_ip,
            gripper_port=args.gripper_port,
            control_mode=URPikaControlMode.TCP,
            calibration_dir=args.calibration_dir,
            cameras=build_robot_cameras(
                realsense_serial=realsense_serial,
                fisheye_index=fisheye_index,
                gripper_port=args.gripper_port,
            ),
            gripper_max_mm=GRIPPER_MAX_MM,
            gripper_max_relative_target_mm=DEPLOY_GRIPPER_MAX_RELATIVE_TARGET_MM,
            tcp_max_relative_target={
                "tcp_x": tcp_step_m,
                "tcp_y": tcp_step_m,
                "tcp_z": tcp_step_m,
                "tcp_rx": tcp_rot_rad,
                "tcp_ry": tcp_rot_rad,
                "tcp_rz": tcp_rot_rad,
            },
            use_servol=not args.use_movel,
            servol_t=servol_t,
            servol_lookahead_time=servol_lookahead,
        )
    )

    expected_images = [f"observation.images.{k}" for k in CAMERA_KEYS]
    missing = [k for k in expected_images if k not in policy.config.image_features]
    if missing:
        raise ValueError(
            f"Policy missing image inputs {missing}. Expected {list(policy.config.image_features)}."
        )

    checkpoint_dir = model_path.parent
    checkpoint_label = checkpoint_dir.name
    if checkpoint_dir.is_symlink():
        checkpoint_label = f"{checkpoint_dir.name} -> {checkpoint_dir.resolve().name}"

    print(f"Policy path: {model_path}", flush=True)
    print(f"Checkpoint: {checkpoint_label}", flush=True)
    print(f"Dataset: {args.dataset_repo_id} @ {args.dataset_root}", flush=True)
    print(f"RealSense serial: {realsense_serial}", flush=True)
    print(f"Fisheye index: {fisheye_index} (override: PIKA_FISHEYE_DEVICE / --fisheye-index)", flush=True)
    tcp_mode = "movel" if args.use_movel else f"servol (t={servol_t:.3f}s, lookahead={servol_lookahead:.3f}s)"
    print(f"Control: TCP/{tcp_mode}, period={args.control_period_s:.3f}s (~{1 / args.control_period_s:.0f} Hz)", flush=True)
    print(
        f"ACT n_action_steps={policy.config.n_action_steps}, "
        f"temporal_ensemble={policy.config.temporal_ensemble_coeff}",
        flush=True,
    )
    print(
        f"Limits: tcp step {args.tcp_max_step_mm:.1f} mm, rot {args.tcp_max_rot_deg:.1f}°/step",
        flush=True,
    )
    print(
        f"Smooth alpha={args.smooth_alpha}, one-euro={'on' if args.use_one_euro else 'off'}, "
        f"freeze_rotation={'yes' if args.freeze_rotation else 'no'}",
        flush=True,
    )
    print(f"Tactile fill: {args.tactile_fill} (52-D)", flush=True)
    print(f"Init gripper target: {init_gripper_mm:.1f} mm (absolute open width)", flush=True)
    print(f"Rollout: {args.steps} steps (~{args.steps * args.control_period_s:.1f} s)", flush=True)

    robot.connect()
    try:
        verify_cameras(robot, fisheye_index)

        if not args.skip_init:
            initialize_robot_to_home(robot, init_gripper_mm)
        else:
            print("Skipping joint init (--skip-init).", flush=True)

        tcp_start = {k: float(robot.get_observation()[k]) for k in TCP_KEYS + (GRIPPER_KEY,)}
        print("tcp_start:", flush=True)
        for k, v in tcp_start.items():
            print(f"  {k}: {v:.6f}", flush=True)

        policy.reset()
        time.sleep(1.0)

        freq = 1.0 / args.control_period_s
        pos_filters = (
            {k: OneEuro(freq, ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA) for k in TCP_POS_KEYS}
            if args.use_one_euro
            else None
        )
        tcp_smooth: dict | None = None
        rel_prev_action: dict | None = None
        grip_state = [False]

        for step in range(args.steps):
            loop_start = time.perf_counter()

            tcp_obs = robot.get_observation()
            camera_frames = read_camera_frames(robot)
            camera_frames["depth"] = read_depth_rgb_frame(robot, realsense_serial)
            show_frame(camera_frames["color"], display_enabled)

            obs_frame = build_handheld_obs_frame(
                tcp_obs,
                tcp_start,
                camera_frames,
                tactile_vector,
                dataset_metadata,
                device,
            )

            with torch.inference_mode():
                action = policy.select_action(preprocess(obs_frame))
            action = postprocess(action)
            rel_action = make_robot_action(action, dataset_metadata.features)

            if check_action_jump(rel_action, rel_prev_action, step + 1):
                remaining = args.control_period_s - (time.perf_counter() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
                continue

            rvec_now = np.array([tcp_obs[k] for k in TCP_ROT_KEYS])
            tcp_raw = relative_action_to_tcp(rel_action, tcp_start, rvec_current=rvec_now)
            tcp_raw = apply_overrides(
                tcp_raw,
                tcp_start,
                grip_state,
                freeze_rotation=args.freeze_rotation,
                grip_hysteresis=not args.no_grip_hysteresis,
                grip_close_target=args.grip_close_target,
            )
            tcp_action = apply_ema_smooth(tcp_raw, tcp_smooth, args.smooth_alpha, pos_filters)
            tcp_smooth = tcp_action
            rel_prev_action = rel_action
            applied_action = robot.send_action(tcp_action)

            elapsed_ms = (time.perf_counter() - loop_start) * 1000
            present = {k: float(tcp_obs[k]) for k in TCP_POS_KEYS}
            applied_pos = {k: float(applied_action[k]) for k in TCP_POS_KEYS}
            clamped = any(abs(applied_pos[k] - tcp_action[k]) > 1e-4 for k in TCP_POS_KEYS)
            pos_line = (
                f"applied x={applied_pos['tcp_x.pos']:.3f} y={applied_pos['tcp_y.pos']:.3f} "
                f"z={applied_pos['tcp_z.pos']:.3f}"
            )
            if clamped:
                pos_line += (
                    f" (pred x={tcp_action['tcp_x.pos']:.3f} y={tcp_action['tcp_y.pos']:.3f} "
                    f"z={tcp_action['tcp_z.pos']:.3f})"
                )
            rel_px = present["tcp_x.pos"] - tcp_start["tcp_x.pos"]
            print(
                f"  Step {step + 1}/{args.steps} t={elapsed_ms:.0f}ms "
                f"{pos_line} rel_px={rel_px * 1000:.1f}mm "
                f"gripper={applied_action[GRIPPER_KEY]:.1f}mm",
                flush=True,
            )

            remaining = args.control_period_s - (time.perf_counter() - loop_start)
            if remaining > 0:
                time.sleep(remaining)

        print("\nPolicy rollout finished.", flush=True)
        return 0
    finally:
        if display_enabled:
            cv2.destroyAllWindows()
        if robot.is_connected:
            robot.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
