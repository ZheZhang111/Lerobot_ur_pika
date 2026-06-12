#!/usr/bin/env python3
"""SmolVLA inference for UR + Pika in **EE Cartesian / pika_ee** mode.

数据集格式 (pika_ee):
  observation.state = [ee.px, ee.py, ee.pz, ee.qx, ee.qy, ee.qz, ee.qw, gripper.pos]
  action            = 同上 (下一帧的目标 EE 姿态)

关键发现 (从数据集中验证):
  state[t+1] == action[t]  → action 是"下一步目标 EE 姿态"，而非增量
  所有坐标相对 episode 起始帧 (frame 0) 的 TCP 位姿表达:
    pos_rel   = current_tcp_pos - start_tcp_pos       (世界系位移)
    quat_rel  = q_start.inv() * q_current             (相对于起始朝向的旋转)

这意味着:
  1. 推理开始时记录 tcp_start = 当前机器人 TCP 位姿
  2. 观测 state = 相对 tcp_start 的 EE 姿态 (初始时为 [0,0,0, identity])
  3. 策略输出 action = 目标 EE 姿态 (相对 tcp_start)
  4. 发给机器人: tcp_target = tcp_start ⊕ action

URPika TCP 空间: [tcp_x.pos, tcp_y.pos, tcp_z.pos, tcp_rx.pos, tcp_ry.pos, tcp_rz.pos]
  (位置 m, 旋转向量 rad)

示例:
  python examples/tutorial/smolvla/using_smolvla_ur_pika_ee_example.py \\
    --realsense-serial 315122271368 \\
    --gripper-port /dev/ttyUSB0 \\
    --robot-ip 192.168.1.15 \\
    --policy-path outputs/smolvla_ur7e_grasp_bottle_lora_v2/checkpoints/last/pretrained_model \\
    --dataset-repo-id local/pika_ur7e_grasp_bottle \\
    --dataset-root data/pika_ur7e_grasp_bottle \\
    --steps 800 \\
    --device cuda

注意: 运行前请手动将机器人移到抓取任务的起始姿态 (类似训练时录制数据时的起始位置),
      脚本会以此位置作为所有动作的参考原点 (tcp_start).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path
from threading import Event, Lock, Thread

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.cameras.pika.configuration_pika import PikaCameraConfig, PikaCameraSource
from lerobot.robots.ur_pika import URPika, URPikaConfig
from lerobot.robots.ur_pika.config_ur_pika import URPikaControlMode
from lerobot.utils.control_utils import is_headless

# ── 默认值 ────────────────────────────────────────────────────────────────────
DEFAULT_DATASET_REPO_ID = "local/pika_ur7e_grasp_bottle"
DEFAULT_DATASET_ROOT = "/home/tashan/lerobot/data/pika_ur7e_grasp_bottle"
DEFAULT_POLICY_PATH = (
    "/home/tashan/lerobot/outputs/smolvla_ur7e_grasp_bottle_lora_v2/checkpoints/last/pretrained_model"
)
DEFAULT_TASK = "grasp the bottle from the table"
ROBOT_TYPE_PIKA_EE = "pika_ee"  # 训练时用的 robot_type 标识

# ── 键名 ──────────────────────────────────────────────────────────────────────
EE_KEYS = ("ee.px", "ee.py", "ee.pz", "ee.qx", "ee.qy", "ee.qz", "ee.qw")
GRIPPER_KEY = "gripper.pos"
TCP_POS_KEYS = ("tcp_x.pos", "tcp_y.pos", "tcp_z.pos")
TCP_ROT_KEYS = ("tcp_rx.pos", "tcp_ry.pos", "tcp_rz.pos")
TCP_KEYS = TCP_POS_KEYS + TCP_ROT_KEYS

# ── 运行参数 ──────────────────────────────────────────────────────────────────
POLICY_STEP_PERIOD_S = 0.08   # 12.5Hz (原 20Hz → 伺服有更多插值时间)
DEFAULT_POLICY_STEPS = 800
DEFAULT_N_ACTION_STEPS = 50
GRIPPER_MAX_MM = 97.0
DEPLOY_GRIPPER_MAX_RELATIVE_TARGET_MM = 10.0

# ── 安全限幅 (基于训练数据统计) ────────────────────────────────────────────────
# 训练数据统计 (episode 0, 879 frames):
#   position:  mean=1mm/step, p95=5mm,  max=10mm
#   rotation:  mean=0.27°,    p95=0.78°, max=2.08° (as rotvec magnitude)
# 推理限幅设为训练 max 的 3x, 超出认为是模型输出异常.
DEPLOY_TCP_MAX_RELATIVE_M = 0.006    # 6mm/step @ 12.5Hz ≈ 75mm/s (关节加速度友好)
DEPLOY_TCP_MAX_RELATIVE_RAD = 0.03   # ~1.7°/step @ 12.5Hz ≈ 21°/s

# 动作流跳变检测阈值 — 比较相邻 action 之间的 delta (不与机器人位姿比)
# 这样机器人滞后不会引起雪崩式 SKIP.
# 训练数据位置最大步长 10mm, 旋转最大 2.08°/步; 给 5× 余量.
ACTION_SKIP_POS_DELTA_M = 0.05       # 5 cm, 动作流相邻跳变超过则跳过
ACTION_SKIP_ROT_DELTA_RAD = 0.35     # ~20°, 动作流相邻旋转跳变超过则跳过
CAMERA_FRAME_TIMEOUT_MS = 1000
DEFAULT_REALSENSE_SERIAL = "315122271368"
DEFAULT_RTC_PREFILL_THRESHOLD = 25
CAMERA_WINDOW_NAME = "UR Pika EE Inference"

# ── 平滑参数 ──────────────────────────────────────────────────────────────────
# 位置用 One-Euro 自适应滤波 (慢时强平滑, 快时自动放开).
# 旋转用 branch-aware EMA.
#   alpha=1.0: 无平滑 (原始输出)
#   alpha=0.2: 默认 (振荡衰减 ~80%, 约 200ms 相位滞后)
DEFAULT_SMOOTH_ALPHA = 0.2
ONE_EURO_MIN_CUTOFF = 0.5   # Hz, 静止时低通截止频率 (越小越平滑)
ONE_EURO_BETA = 0.01        # 速度系数 (越大越快跟手)

# ── 夹爪滞回控制 ───────────────────────────────────────────────────────────────
# 模型夹爪输出噪声大 (每步 ±90mm 跳动), 用滞回阈值将其转为干净的二值开/合.
# 按瓶径调整 GRIP_CLOSE_TARGET (瓶子约 Φ65mm → 目标 ~25mm).
GRIP_CLOSE_TH = 35.0         # mm: 模型预测 < 此值 → 触发关闭
GRIP_OPEN_TH = 65.0          # mm: 模型预测 > 此值 → 触发开启
GRIP_CLOSE_TARGET = 25.0     # mm: 夹紧目标 (非 0, 避免夹爆)
# 可通过 --grip-close-target 运行时覆盖

# ── 动作张量各维索引 (action 共 8 维) ─────────────────────────────────────────
# 顺序与 data/pika_ur7e_grasp_bottle/meta/info.json 的 action.names 一致:
#   [0:3] = ee.px, ee.py, ee.pz  (位置, m)
#   [3:7] = ee.qx, ee.qy, ee.qz, ee.qw  (四元数)
#   [7]   = gripper.pos  (夹爪宽度, mm)
ACTION_IDX_POS = slice(0, 3)
ACTION_IDX_QUAT = slice(3, 7)
ACTION_IDX_GRIP = 7

# ── 自动初始化: 机械臂每次自动回到训练时录制数据的起始关节角 ─────────────────────
# 这些值从 using_smolvla_ur_pika_joint_example.py 的 INIT_JOINT_TARGET_RAD 复制,
# 代表了训练时每条 episode 开始时机械臂的标准停靠姿态.
# 自动初始化后 tcp_start 每次都是同一绝对 TCP 位姿, 消除「参考系不一致」问题.
INIT_JOINT_TARGET_RAD: dict[str, float] = {
    "joint_1.pos": 0.0090,
    "joint_2.pos": -1.5036,
    "joint_3.pos": -1.6762,
    "joint_4.pos": -1.4696,
    "joint_5.pos": 1.4066,
    "joint_6.pos": -3.6510,
}
INIT_GRIPPER_TARGET_MM: float = 96.0
INIT_COMMAND_PERIOD_S: float = 0.5
INIT_TIMEOUT_S: float = 60.0
INIT_JOINT_TOLERANCE_RAD: float = 0.05
INIT_GRIPPER_TOLERANCE_MM: float = 1.0
_INIT_JOINT_KEYS = tuple(INIT_JOINT_TARGET_RAD.keys())


# ── One-Euro 自适应低通滤波器 ─────────────────────────────────────────────────
class OneEuro:
    """One-Euro 自适应滤波: 静止时强平滑, 运动时自动放开.

    相比固定 EMA:
    - 低速/静止: 使用低截止频率 (min_cutoff Hz), 将 ±10mm 噪声压到 <1mm
    - 高速运动: 截止频率随速度升高, 避免拖拽真实运动
    参考: Géry Casiez et al., "1€ Filter", CHI 2012.
    """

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


def _blend_quat(q0: np.ndarray, q1: np.ndarray, w: float) -> np.ndarray:
    """四元数加权混合 (半球对齐, 归一化).

    直接线性插值 (1-w)*q0 + w*q1 时, 若 q0 与 q1 为同一旋转的相反符号表示
    (q 与 -q), w≈0.5 处两者相消趋近零向量, 归一化后指向完全随机 → 假的 150° 跳变.
    修复: 先对齐半球 (dot<0 则翻转 q1), 再插值归一化.
    """
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    if np.dot(q0, q1) < 0.0:
        q1 = -q1
    q = (1.0 - w) * q0 + w * q1
    return q / (np.linalg.norm(q) + 1e-9)


# ── 线程安全 Action Buffer ───────────────────────────────────────────────────
class _ActionBuffer:
    def __init__(self) -> None:
        self._deque: deque = deque()
        self._lock = Lock()

    def extend(self, actions: list) -> None:
        with self._lock:
            self._deque.extend(actions)

    def merge(self, new_chunk: list, blend_steps: int = 10) -> None:
        """软混合新 chunk 到现有 buffer, 避免 chunk 边界硬跳.

        重叠区域用 0→1 线性权重从旧预测过渡到新预测:
        - i=0:        100% 旧 (机器人正在跟踪旧轨迹)
        - i=blend:    100% 新
        - i>len(old): 纯新 chunk 追加

        各维度处理:
          位置 [0:3]:   线性插值
          四元数 [3:7]: 半球对齐后线性插值+归一化 (消除 q/-q 相消问题)
          夹爪 [7]:     直接取新值 (由夹爪滞回独立控制)
        """
        with self._lock:
            old = list(self._deque)
            n_overlap = min(len(old), len(new_chunk))
            bs = min(blend_steps, max(1, n_overlap))
            merged = []
            for i in range(n_overlap):
                w = min(1.0, i / bs)
                a = old[i].clone()
                b = new_chunk[i]
                # 位置: 线性混合
                a[ACTION_IDX_POS] = (1.0 - w) * a[ACTION_IDX_POS] + w * b[ACTION_IDX_POS]
                # 四元数: 半球对齐混合
                q = _blend_quat(
                    a[ACTION_IDX_QUAT].cpu().numpy(),
                    b[ACTION_IDX_QUAT].cpu().numpy(),
                    w,
                )
                a[ACTION_IDX_QUAT] = torch.as_tensor(q, dtype=a.dtype, device=a.device)
                # 夹爪: 取新值
                a[ACTION_IDX_GRIP] = b[ACTION_IDX_GRIP]
                merged.append(a)
            merged.extend(list(new_chunk[n_overlap:]))
            self._deque = deque(merged)

    def popleft(self):
        with self._lock:
            return self._deque.popleft() if self._deque else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._deque)


# ── 核心转换: TCP ↔ 相对EE ────────────────────────────────────────────────────
def tcp_to_ee_relative(tcp_obs: dict, tcp_start: dict) -> dict[str, float]:
    """当前 TCP 位姿 → 相对于 tcp_start 的 EE 位姿 (数据集坐标系).

    pos_rel  = current_pos - start_pos  (世界系 m)
    quat_rel = q_start.inv() * q_current
    """
    dx = tcp_obs["tcp_x.pos"] - tcp_start["tcp_x.pos"]
    dy = tcp_obs["tcp_y.pos"] - tcp_start["tcp_y.pos"]
    dz = tcp_obs["tcp_z.pos"] - tcp_start["tcp_z.pos"]

    q_start = Rotation.from_rotvec([tcp_start[k] for k in TCP_ROT_KEYS])
    q_cur   = Rotation.from_rotvec([tcp_obs[k]   for k in TCP_ROT_KEYS])
    q_rel   = q_start.inv() * q_cur
    quat    = q_rel.as_quat()  # [qx, qy, qz, qw]

    return {
        "ee.px": dx,
        "ee.py": dy,
        "ee.pz": dz,
        "ee.qx": float(quat[0]),
        "ee.qy": float(quat[1]),
        "ee.qz": float(quat[2]),
        "ee.qw": float(quat[3]),
        GRIPPER_KEY: float(tcp_obs[GRIPPER_KEY]),
    }


def _closest_rotvec_branch(rvec_target: np.ndarray, rvec_ref: np.ndarray) -> np.ndarray:
    """旋转向量 branch-cut 修正: 选取与 rvec_ref 数值最近的等价表示.

    旋转向量的两个等价表示 (代表同一物理旋转):
      r1 = θ * n            (角度 θ, 轴 n)
      r2 = -(2π-θ) * n      (角度 2π-θ, 轴 -n)

    当 tcp_start 旋转向量模长接近 π (如本任务 ≈175°) 时,
    scipy.as_rotvec() 可能选择 r1 而机器人期待 r2,
    导致 6+ rad 的数值跳变, 触发 UR protective stop.
    """
    angle = np.linalg.norm(rvec_target)
    if angle < 1e-6:
        return rvec_target
    axis = rvec_target / angle
    rvec_antipodal = -(2.0 * np.pi - angle) * axis
    d1 = np.linalg.norm(rvec_target    - rvec_ref)
    d2 = np.linalg.norm(rvec_antipodal - rvec_ref)
    return rvec_target if d1 <= d2 else rvec_antipodal


def ee_relative_to_tcp(
    ee_action: dict,
    tcp_start: dict,
    rvec_current: np.ndarray | None = None,
) -> dict[str, float]:
    """相对EE目标 → 绝对TCP指令.

    tcp_target_pos  = start_pos + action_pos
    q_target        = q_start * q_action
    旋转向量使用 branch-cut 修正, 保证与当前机器人状态连续.

    Args:
        rvec_current: 机器人当前 TCP 旋转向量 [rx, ry, rz], 用于选 branch.
                      若为 None 则以 tcp_start rvec 为参考 (第一步时可用).
    """
    quat = np.array([ee_action["ee.qx"], ee_action["ee.qy"],
                     ee_action["ee.qz"], ee_action["ee.qw"]], dtype=np.float64)
    norm = np.linalg.norm(quat)
    if norm > 1e-6:
        quat /= norm

    q_start  = Rotation.from_rotvec([tcp_start[k] for k in TCP_ROT_KEYS])
    q_action = Rotation.from_quat(quat)
    q_target = q_start * q_action
    rvec_raw = q_target.as_rotvec()

    # Branch-cut 修正: 选最靠近当前机器人 rvec 的等价表示
    rvec_ref = rvec_current if rvec_current is not None else np.array(
        [tcp_start[k] for k in TCP_ROT_KEYS]
    )
    rvec = _closest_rotvec_branch(rvec_raw, rvec_ref)

    return {
        "tcp_x.pos":  tcp_start["tcp_x.pos"] + ee_action["ee.px"],
        "tcp_y.pos":  tcp_start["tcp_y.pos"] + ee_action["ee.py"],
        "tcp_z.pos":  tcp_start["tcp_z.pos"] + ee_action["ee.pz"],
        "tcp_rx.pos": float(rvec[0]),
        "tcp_ry.pos": float(rvec[1]),
        "tcp_rz.pos": float(rvec[2]),
        GRIPPER_KEY: float(ee_action[GRIPPER_KEY]),
    }


# ── 工具函数 ──────────────────────────────────────────────────────────────────
def resolve_dataset_camera_key(meta: LeRobotDatasetMetadata) -> str:
    keys = [k for k in meta.features if k.startswith("observation.images.")]
    if len(keys) != 1:
        raise ValueError(f"Expected one camera feature, got: {keys or 'none'}")
    return keys[0].removeprefix("observation.images.")


def resolve_task_description(meta: LeRobotDatasetMetadata, override: str | None) -> str:
    if override:
        task = override
    elif meta.tasks is not None and len(meta.tasks) > 0:
        task = str(meta.tasks.index[0])
    else:
        task = DEFAULT_TASK
    return task if task.endswith("\n") else f"{task}\n"


def build_robot_cameras(camera_key: str, realsense_serial: str | None = None) -> dict:
    return {
        camera_key: PikaCameraConfig(
            source=PikaCameraSource.REALSENSE_COLOR,
            width=640, height=480, fps=30,
            realsense_serial_number=realsense_serial,
            warmup_s=5.0,
        )
    }


def apply_ema_smooth(
    tcp_raw: dict,
    tcp_smooth_prev: dict | None,
    alpha: float,
    pos_filters: dict | None = None,
) -> dict:
    """平滑 TCP 指令.

    位置: 若提供 pos_filters (dict[key -> OneEuro]) 则用 One-Euro,
          否则用线性 EMA.
    旋转: branch-aware EMA — 先把 prev state 规范到与 raw 同 branch 再插值,
          防止机器人 FK 在 π 附近切换分支时产生错误中间值.
    夹爪: 不平滑.

    Args:
        alpha:       旋转 EMA 系数 (0 < alpha ≤ 1).
        pos_filters: {tcp_x.pos: OneEuro, ...}, 由调用方持有并传入.
    """
    result = {}

    # 位置: One-Euro (自管理状态) 或线性 EMA
    for k in TCP_POS_KEYS:
        if pos_filters is not None:
            result[k] = pos_filters[k](tcp_raw[k])
        elif tcp_smooth_prev is not None and alpha < 1.0:
            result[k] = alpha * tcp_raw[k] + (1.0 - alpha) * tcp_smooth_prev.get(k, tcp_raw[k])
        else:
            result[k] = tcp_raw[k]

    # 旋转: branch-aware EMA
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

    # 夹爪: 不平滑
    result[GRIPPER_KEY] = tcp_raw[GRIPPER_KEY]
    return result


def check_action_jump(
    ee_action: dict,
    ee_prev_action: dict | None,
    step: int,
) -> bool:
    """动作流跳变检测: 比较相邻两步 action 之间的差分.

    旧逻辑 (比较 action vs 机器人当前位姿) 的问题:
      机器人受限幅和滞后, 实际位置总落后于预测目标;
      一旦落后超过阈值, 所有后续 action 都被 SKIP → 机器人冻住 → 雪崩.

    新逻辑: 只检测 chunk 内部相邻 action 之间的真实跳变.
      - 不受机器人滞后影响
      - 不会因为机器人追赶落后而连续误判
    """
    if ee_prev_action is None:
        return False

    # 位置跳变 (L2)
    pos_delta = np.linalg.norm([
        ee_action["ee.px"] - ee_prev_action["ee.px"],
        ee_action["ee.py"] - ee_prev_action["ee.py"],
        ee_action["ee.pz"] - ee_prev_action["ee.pz"],
    ])
    if pos_delta > ACTION_SKIP_POS_DELTA_M:
        print(
            f"  [SKIP] Step {step}: 动作流位置跳变 {pos_delta*1000:.1f}mm > "
            f"{ACTION_SKIP_POS_DELTA_M*1000:.0f}mm, 丢弃.",
            flush=True,
        )
        return True

    # 旋转跳变 (四元数差)
    q_prev = np.array([ee_prev_action["ee.qx"], ee_prev_action["ee.qy"],
                       ee_prev_action["ee.qz"], ee_prev_action["ee.qw"]], dtype=np.float64)
    q_next = np.array([ee_action["ee.qx"], ee_action["ee.qy"],
                       ee_action["ee.qz"], ee_action["ee.qw"]], dtype=np.float64)
    for q in (q_prev, q_next):
        n = np.linalg.norm(q)
        if n > 1e-6:
            q /= n
    dq = Rotation.from_quat(q_prev).inv() * Rotation.from_quat(q_next)
    rot_delta = np.linalg.norm(dq.as_rotvec())
    if rot_delta > ACTION_SKIP_ROT_DELTA_RAD:
        print(
            f"  [SKIP] Step {step}: 动作流旋转跳变 {np.degrees(rot_delta):.1f}° > "
            f"{np.degrees(ACTION_SKIP_ROT_DELTA_RAD):.1f}°, 丢弃.",
            flush=True,
        )
        return True

    return False


def apply_overrides(
    tcp_raw: dict,
    tcp_start: dict,
    grip_state: list,   # [grip_closed: bool] — 用列表传递以允许原地修改
    freeze_rotation: bool,
    grip_hysteresis: bool,
    grip_close_target: float,
) -> dict:
    """对 tcp_raw 应用旋转冻结和夹爪滞回覆盖.

    Args:
        grip_state: 单元素列表 [grip_closed], 跨帧持久化夹爪状态.
    """
    result = dict(tcp_raw)

    # 旋转冻结: 锁定在 tcp_start
    if freeze_rotation:
        for k in TCP_ROT_KEYS:
            result[k] = tcp_start[k]

    # 夹爪滞回: 把模型噪声输出转换为干净的二值开/合
    if grip_hysteresis:
        g = tcp_raw[GRIPPER_KEY]
        if not grip_state[0] and g < GRIP_CLOSE_TH:
            grip_state[0] = True
            print(f"  [GRIP] 关闭 (模型预测 {g:.1f}mm < {GRIP_CLOSE_TH}mm)", flush=True)
        elif grip_state[0] and g > GRIP_OPEN_TH:
            grip_state[0] = False
            print(f"  [GRIP] 开启 (模型预测 {g:.1f}mm > {GRIP_OPEN_TH}mm)", flush=True)
        result[GRIPPER_KEY] = grip_close_target if grip_state[0] else GRIPPER_MAX_MM

    return result


def describe_frame(frame: np.ndarray) -> str:
    return f"shape={tuple(frame.shape)} min={int(frame.min())} max={int(frame.max())} mean={float(frame.mean()):.1f}"


def show_frame(frame: np.ndarray, enabled: bool) -> None:
    if not enabled:
        return
    disp = np.asarray(frame)
    if disp.ndim == 3 and disp.shape[0] == 3 and disp.shape[-1] != 3:
        disp = np.transpose(disp, (1, 2, 0))
    if np.issubdtype(disp.dtype, np.floating):
        disp = np.clip(disp * 255.0 if disp.max() <= 1.0 else disp, 0, 255).astype(np.uint8)
    else:
        disp = np.clip(disp, 0, 255).astype(np.uint8, copy=False)
    cv2.imshow(CAMERA_WINDOW_NAME, cv2.cvtColor(np.ascontiguousarray(disp), cv2.COLOR_RGB2BGR))
    cv2.waitKey(1)


# ── 观测帧构建 ────────────────────────────────────────────────────────────────
def build_ee_obs_frame(
    tcp_obs: dict,
    tcp_start: dict,
    camera_key: str,
    dataset_metadata: LeRobotDatasetMetadata,
    device: torch.device,
    task_description: str,
) -> dict:
    """TCP 当前观测 → 策略推理帧 (相对EE坐标系)."""
    ee_obs = tcp_to_ee_relative(tcp_obs, tcp_start)
    ee_obs[camera_key] = tcp_obs[camera_key]
    return build_inference_frame(
        observation=ee_obs,
        ds_features=dataset_metadata.features,
        device=device,
        task=task_description,
        robot_type=ROBOT_TYPE_PIKA_EE,
    )


# ── 策略加载 ──────────────────────────────────────────────────────────────────
def unwrap_inference_policy(policy: torch.nn.Module) -> torch.nn.Module:
    base = policy
    if hasattr(base, "base_model") and hasattr(base.base_model, "select_action"):
        base = base.base_model
    return base


def initialize_robot_to_home(robot: "URPika") -> None:
    """临时切到关节控制模式，驱动机械臂回到训练起始关节角，然后恢复 TCP 模式.

    作用: 保证每次 tcp_start = 固定绝对 TCP 位姿，消除「手动摆放误差」导致的
    参考系不一致问题 (即上机轨迹偏离工作空间边缘的根因).
    """
    init_action = {**INIT_JOINT_TARGET_RAD, GRIPPER_KEY: min(INIT_GRIPPER_TARGET_MM, GRIPPER_MAX_MM)}
    print("初始化: 驱动机械臂回到训练起始关节角...", flush=True)
    for k, v in INIT_JOINT_TARGET_RAD.items():
        print(f"  {k}: {v:.4f} rad", flush=True)

    saved_mode = robot.config.control_mode
    saved_use_servoj = robot.config.use_servoj
    saved_clip = robot.config.joint_max_relative_target_rad

    robot.config.control_mode = URPikaControlMode.JOINT
    robot.config.use_servoj = False          # 大幅运动用 movej，非流式伺服
    robot.config.joint_max_relative_target_rad = 0.35  # 0.35 rad/step → 平滑逼近

    deadline = time.monotonic() + INIT_TIMEOUT_S
    attempt = 0
    obs: dict = {}
    try:
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"超时: 未能在 {INIT_TIMEOUT_S}s 内到达训练起始姿态. "
                    f"请检查机械臂是否受阻或关节限位."
                )
            attempt += 1
            robot.send_action(init_action)
            obs = robot.get_observation()
            joint_error = max(
                abs(float(obs[k]) - INIT_JOINT_TARGET_RAD[k]) for k in _INIT_JOINT_KEYS
            )
            gripper_mm = float(obs[GRIPPER_KEY])
            print(
                f"  [init {attempt}] max_joint_error={joint_error:.4f} rad | gripper={gripper_mm:.1f} mm",
                flush=True,
            )
            gripper_target = min(INIT_GRIPPER_TARGET_MM, GRIPPER_MAX_MM)
            if joint_error <= INIT_JOINT_TOLERANCE_RAD and abs(gripper_mm - gripper_target) <= INIT_GRIPPER_TOLERANCE_MM:
                print("初始化完成. 机械臂已到达训练起始姿态.", flush=True)
                break
            time.sleep(INIT_COMMAND_PERIOD_S)
    finally:
        robot.config.control_mode = saved_mode
        robot.config.use_servoj = saved_use_servoj
        robot.config.joint_max_relative_target_rad = saved_clip


def load_policy(
    policy_path: Path,
    device: str,
    n_action_steps: int,
    dataset_metadata: LeRobotDatasetMetadata,
) -> torch.nn.Module:
    policy_path = policy_path.resolve()
    config = PreTrainedConfig.from_pretrained(
        str(policy_path),
        cli_overrides=[f"--device={device}", f"--n_action_steps={n_action_steps}"],
    )
    if not isinstance(config, SmolVLAConfig):
        raise TypeError(f"Expected SmolVLAConfig, got {type(config).__name__}")
    config.pretrained_path = policy_path
    policy = make_policy(config, ds_meta=dataset_metadata)
    inference_policy = unwrap_inference_policy(policy)
    inference_policy.eval()
    inference_policy.reset()
    return inference_policy


def make_processors(policy, model_path: Path, dataset_metadata, device):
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


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SmolVLA EE-space inference (pika_ee / relative cartesian).",
    )
    parser.add_argument("--policy-path", type=Path, default=DEFAULT_POLICY_PATH)
    parser.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--robot-ip", default="192.168.1.15")
    parser.add_argument("--gripper-port", default="/dev/ttyUSB0")
    parser.add_argument("--realsense-serial", default=None)
    parser.add_argument("--task", default=None)
    parser.add_argument("--steps", type=int, default=DEFAULT_POLICY_STEPS)
    parser.add_argument("--n-action-steps", type=int, default=DEFAULT_N_ACTION_STEPS)
    parser.add_argument("--control-period-s", type=float, default=POLICY_STEP_PERIOD_S)
    parser.add_argument(
        "--calibration-dir", type=Path,
        default=PROJECT_ROOT / "calibration" / "ur_pika",
    )
    parser.add_argument("--rtc", dest="rtc", action="store_true", default=True)
    parser.add_argument("--no-rtc", dest="rtc", action="store_false")
    parser.add_argument("--rtc-threshold", type=int, default=DEFAULT_RTC_PREFILL_THRESHOLD)
    parser.add_argument(
        "--smooth-alpha", type=float, default=DEFAULT_SMOOTH_ALPHA,
        help=(
            "EMA 平滑系数 (0 < alpha ≤ 1). 越小越平滑但响应越慢. "
            f"默认 {DEFAULT_SMOOTH_ALPHA}. 设为 1.0 关闭平滑."
        ),
    )
    parser.add_argument(
        "--freeze-rotation", action="store_true", default=False,
        help=(
            "锁定旋转到 tcp_start, 只让模型控制位置和夹爪. "
            "用于隔离模型旋转噪声: 如果开启后机器人平稳, 说明旋转维度是噪声来源."
        ),
    )
    parser.add_argument(
        "--no-grip-hysteresis", action="store_true", default=False,
        help="禁用夹爪滞回控制, 直接使用模型原始夹爪输出 (调试用).",
    )
    parser.add_argument(
        "--grip-close-target", type=float, default=GRIP_CLOSE_TARGET,
        help=f"夹爪关闭目标宽度 (mm). 按瓶径调整. 默认 {GRIP_CLOSE_TARGET}mm.",
    )
    return parser.parse_args()


# ── RTC 推理线程 ──────────────────────────────────────────────────────────────
def _inference_loop(
    policy,
    preprocess,
    postprocess,
    robot: URPika,
    robot_lock: Lock,
    tcp_start: dict,
    camera_key: str,
    task_description: str,
    dataset_metadata: LeRobotDatasetMetadata,
    device: torch.device,
    action_buffer: _ActionBuffer,
    latest_frame: list,
    shutdown_event: Event,
    prefill_threshold: int,
    n_action_steps: int,
) -> None:
    try:
        print("[RTC-INFER] 推理线程启动.", flush=True)
        while not shutdown_event.is_set():
            if len(action_buffer) <= prefill_threshold:
                # ① 加锁: 读取 TCP 观测 + 摄像头
                with robot_lock:
                    tcp_obs = robot.get_observation()
                    frame = robot.cameras[camera_key].async_read(timeout_ms=CAMERA_FRAME_TIMEOUT_MS)
                tcp_obs[camera_key] = frame
                latest_frame[0] = frame

                # ② 构建相对EE观测帧 (无锁)
                obs_frame = build_ee_obs_frame(
                    tcp_obs, tcp_start, camera_key, dataset_metadata, device, task_description
                )
                model_input = preprocess(obs_frame)

                # ③ predict_action_chunk (~150 ms, 无锁)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    actions = policy.predict_action_chunk(model_input)
                infer_ms = (time.perf_counter() - t0) * 1000

                # ④ 后处理 + 软混合压入 buffer (merge 代替 extend, 消除 chunk 边界硬跳)
                actions_post = postprocess(actions).squeeze(0)
                steps_to_add = min(n_action_steps, actions_post.shape[0])
                action_buffer.merge([actions_post[i] for i in range(steps_to_add)])

                print(
                    f"[RTC-INFER] {infer_ms:.0f} ms | +{steps_to_add} steps | buf={len(action_buffer)}",
                    flush=True,
                )
            else:
                time.sleep(0.005)
    except Exception as exc:
        import traceback as _tb
        print(f"[RTC-INFER] 致命错误: {exc}", flush=True)
        _tb.print_exc()
        shutdown_event.set()


# ── 主函数 ────────────────────────────────────────────────────────────────────
def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    model_path = args.policy_path.resolve()
    display_enabled = not is_headless()
    realsense_serial = (
        args.realsense_serial or os.getenv("PIKA_REALSENSE_SERIAL") or DEFAULT_REALSENSE_SERIAL
    )

    dataset_metadata = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    camera_key = resolve_dataset_camera_key(dataset_metadata)
    task_description = resolve_task_description(dataset_metadata, args.task)

    policy = load_policy(model_path, args.device, args.n_action_steps, dataset_metadata)
    preprocess, postprocess = make_processors(policy, model_path, dataset_metadata, device)

    robot = URPika(
        URPikaConfig(
            robot_ip=args.robot_ip,
            gripper_port=args.gripper_port,
            control_mode=URPikaControlMode.TCP,
            calibration_dir=args.calibration_dir,
            cameras=build_robot_cameras(camera_key, realsense_serial=realsense_serial),
            gripper_max_mm=GRIPPER_MAX_MM,
            gripper_max_relative_target_mm=DEPLOY_GRIPPER_MAX_RELATIVE_TARGET_MM,
            tcp_max_relative_target={
                "tcp_x":  DEPLOY_TCP_MAX_RELATIVE_M,    # 1.5 cm/step
                "tcp_y":  DEPLOY_TCP_MAX_RELATIVE_M,
                "tcp_z":  DEPLOY_TCP_MAX_RELATIVE_M,
                "tcp_rx": DEPLOY_TCP_MAX_RELATIVE_RAD,  # 4.6°/step
                "tcp_ry": DEPLOY_TCP_MAX_RELATIVE_RAD,
                "tcp_rz": DEPLOY_TCP_MAX_RELATIVE_RAD,
            },
        )
    )

    # 校验摄像头 feature
    expected_cam = f"observation.images.{camera_key}"
    if expected_cam not in dataset_metadata.features:
        raise ValueError(f"Dataset missing camera feature '{expected_cam}'")
    if expected_cam not in policy.config.image_features:
        raise ValueError(
            f"Policy expects {list(policy.config.image_features)}, robot has '{expected_cam}'"
        )

    print(f"Policy path: {model_path}", flush=True)
    print(f"Control mode: TCP  robot_type → policy: '{ROBOT_TYPE_PIKA_EE}'", flush=True)
    print(f"chunk_size={policy.config.chunk_size}  n_action_steps={policy.config.n_action_steps}", flush=True)
    print(f"Task: {task_description!r}", flush=True)
    print(f"Steps: {args.steps}  period: {args.control_period_s:.3f}s ({1/args.control_period_s:.0f}Hz)", flush=True)
    print(f"RTC: {'on' if args.rtc else 'off'}  threshold={args.rtc_threshold}", flush=True)
    print(f"EMA smooth alpha: {args.smooth_alpha} {'(平滑关闭)' if args.smooth_alpha >= 1.0 else ''}", flush=True)
    print(f"freeze-rotation: {'YES ← 旋转锁定在 tcp_start' if args.freeze_rotation else 'no'}", flush=True)
    print(f"grip-hysteresis: {'disabled' if args.no_grip_hysteresis else f'enabled (close<{GRIP_CLOSE_TH}mm open>{GRIP_OPEN_TH}mm target={args.grip_close_target}mm)'}", flush=True)
    print(flush=True)

    robot.connect()
    try:
        if display_enabled:
            print(f"Camera display: {camera_key}", flush=True)

        # ── 自动回到训练起始关节角 → 保证 tcp_start 每次一致 ─────────────────
        initialize_robot_to_home(robot)

        # ── 记录起始 TCP 位姿 (所有动作的参考原点) ──────────────────────────
        tcp_start = robot.get_observation()
        # 去掉非 TCP 键 (摄像头帧等), 只保留 TCP + gripper
        tcp_start = {k: float(tcp_start[k]) for k in TCP_KEYS + (GRIPPER_KEY,)}
        print("tcp_start (参考原点):", flush=True)
        for k, v in tcp_start.items():
            print(f"  {k}: {v:.6f}", flush=True)

        # ── Warm-up 推理 ──────────────────────────────────────────────────────
        _tcp_obs = robot.get_observation()
        _tcp_obs[camera_key] = robot.cameras[camera_key].async_read(timeout_ms=CAMERA_FRAME_TIMEOUT_MS)
        _warmup_frame = build_ee_obs_frame(
            _tcp_obs, tcp_start, camera_key, dataset_metadata, device, task_description
        )
        _t0 = time.perf_counter()
        with torch.inference_mode():
            _ = policy.predict_action_chunk(preprocess(_warmup_frame))
        _infer_ms = (time.perf_counter() - _t0) * 1000
        print(f"Warm-up inference (full chunk): {_infer_ms:.1f} ms", flush=True)

        policy.reset()
        time.sleep(1.0)
        policy.reset()

        if args.rtc:
            # ═════════════════════════════════════════════════════════════════
            # 模式 B: RTC 双线程
            # ═════════════════════════════════════════════════════════════════
            print(f"\n[RTC] 双线程模式  threshold={args.rtc_threshold}", flush=True)

            action_buffer = _ActionBuffer()
            robot_lock = Lock()
            shutdown_event = Event()
            latest_frame: list = [None]

            infer_thread = Thread(
                target=_inference_loop,
                args=(
                    policy, preprocess, postprocess,
                    robot, robot_lock, tcp_start, camera_key,
                    task_description, dataset_metadata, device,
                    action_buffer, latest_frame, shutdown_event,
                    args.rtc_threshold, args.n_action_steps,
                ),
                daemon=True,
                name="SmolVLA-Infer",
            )
            infer_thread.start()

            print("[RTC] 等待 buffer 预填充...", flush=True)
            t_deadline = time.monotonic() + 15.0
            while len(action_buffer) == 0 and time.monotonic() < t_deadline:
                if shutdown_event.is_set():
                    raise RuntimeError("推理线程启动失败.")
                time.sleep(0.05)
            print(f"[RTC] buffer={len(action_buffer)} steps. 开始执行.", flush=True)

            # One-Euro 位置滤波器 (每个 TCP 位置轴各一个)
            freq = 1.0 / args.control_period_s
            pos_filters = {k: OneEuro(freq, ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA) for k in TCP_POS_KEYS}
            tcp_smooth: dict | None = None       # 旋转 EMA 状态
            ee_prev_action: dict | None = None   # 上一步实际发出的 ee_action (用于动作流跳变检测)
            grip_state = [False]                 # [grip_closed], 单元素列表便于传引用

            try:
                for step in range(args.steps):
                    if shutdown_event.is_set():
                        print("[RTC] 推理线程报错, 终止.", flush=True)
                        break

                    loop_start = time.perf_counter()

                    if display_enabled and latest_frame[0] is not None:
                        show_frame(latest_frame[0], display_enabled)

                    # 取下一步 action (EE 相对坐标)
                    action_tensor = action_buffer.popleft()
                    if action_tensor is None:
                        print(
                            f"  [WARN] Step {step+1}: buffer 空! "
                            "推理速度跟不上执行, 请增大 --rtc-threshold.",
                            flush=True,
                        )
                        time.sleep(args.control_period_s)
                        continue

                    # EE action dict
                    ee_action = make_robot_action(action_tensor, dataset_metadata.features)

                    # 跳变检测: 比较与上一步 action 的差分 (不与机器人位姿比, 避免雪崩)
                    if check_action_jump(ee_action, ee_prev_action, step + 1):
                        remaining = args.control_period_s - (time.perf_counter() - loop_start)
                        if remaining > 0:
                            time.sleep(remaining)
                        continue

                    # 绝对 TCP 指令 (branch-cut 修正, 用机器人当前 rvec)
                    with robot_lock:
                        tcp_now = robot.get_observation()
                    rvec_now = np.array([tcp_now[k] for k in TCP_ROT_KEYS])
                    tcp_raw = ee_relative_to_tcp(ee_action, tcp_start, rvec_current=rvec_now)

                    # 旋转冻结 + 夹爪滞回
                    tcp_raw = apply_overrides(
                        tcp_raw, tcp_start, grip_state,
                        freeze_rotation=args.freeze_rotation,
                        grip_hysteresis=not args.no_grip_hysteresis,
                        grip_close_target=args.grip_close_target,
                    )

                    # 平滑 (位置 One-Euro + 旋转 branch-aware EMA)
                    tcp_action = apply_ema_smooth(tcp_raw, tcp_smooth, args.smooth_alpha, pos_filters)
                    tcp_smooth = tcp_action   # 更新旋转 EMA 状态
                    ee_prev_action = ee_action  # 更新动作流跳变检测参考

                    with robot_lock:
                        robot.send_action(tcp_action)

                    elapsed_ms = (time.perf_counter() - loop_start) * 1000
                    print(
                        f"  Step {step+1}/{args.steps} buf={len(action_buffer)} "
                        f"t={elapsed_ms:.0f}ms "
                        f"x={tcp_action['tcp_x.pos']:.3f} "
                        f"y={tcp_action['tcp_y.pos']:.3f} "
                        f"z={tcp_action['tcp_z.pos']:.3f} "
                        f"gripper={tcp_action[GRIPPER_KEY]:.1f}mm",
                        flush=True,
                    )

                    remaining = args.control_period_s - (time.perf_counter() - loop_start)
                    if remaining > 0:
                        time.sleep(remaining)
            finally:
                shutdown_event.set()
                infer_thread.join(timeout=5.0)

        else:
            # ═════════════════════════════════════════════════════════════════
            # 模式 A: 单线程 (--no-rtc)
            # ═════════════════════════════════════════════════════════════════
            print("\n[NO-RTC] 单线程模式.", flush=True)
            freq = 1.0 / args.control_period_s
            pos_filters = {k: OneEuro(freq, ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA) for k in TCP_POS_KEYS}
            tcp_smooth: dict | None = None
            ee_prev_action: dict | None = None
            grip_state = [False]

            for step in range(args.steps):
                loop_start = time.perf_counter()

                tcp_obs = robot.get_observation()
                tcp_obs[camera_key] = robot.cameras[camera_key].async_read(
                    timeout_ms=CAMERA_FRAME_TIMEOUT_MS
                )
                show_frame(tcp_obs[camera_key], display_enabled)

                obs_frame = build_ee_obs_frame(
                    tcp_obs, tcp_start, camera_key, dataset_metadata, device, task_description
                )
                with torch.inference_mode():
                    action = policy.select_action(preprocess(obs_frame))
                action = postprocess(action)
                ee_action = make_robot_action(action, dataset_metadata.features)

                if check_action_jump(ee_action, ee_prev_action, step + 1):
                    remaining = args.control_period_s - (time.perf_counter() - loop_start)
                    if remaining > 0:
                        time.sleep(remaining)
                    continue

                rvec_now = np.array([tcp_obs[k] for k in TCP_ROT_KEYS])
                tcp_raw = ee_relative_to_tcp(ee_action, tcp_start, rvec_current=rvec_now)
                tcp_raw = apply_overrides(
                    tcp_raw, tcp_start, grip_state,
                    freeze_rotation=args.freeze_rotation,
                    grip_hysteresis=not args.no_grip_hysteresis,
                    grip_close_target=args.grip_close_target,
                )
                tcp_action = apply_ema_smooth(tcp_raw, tcp_smooth, args.smooth_alpha, pos_filters)
                tcp_smooth = tcp_action
                ee_prev_action = ee_action
                robot.send_action(tcp_action)

                elapsed_ms = (time.perf_counter() - loop_start) * 1000
                print(
                    f"  Step {step+1}/{args.steps} t={elapsed_ms:.0f}ms "
                    f"x={tcp_action['tcp_x.pos']:.3f} z={tcp_action['tcp_z.pos']:.3f} "
                    f"gripper={tcp_action[GRIPPER_KEY]:.1f}mm",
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
