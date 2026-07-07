#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pika 统一转换 → LeRobot（UR7e 遥操 + 手持，同一末端笛卡尔空间）
================================================================

把两套采集（UR7e 遥操 / 手持 Pika）转换成**完全对等**的 LeRobot 数据集，
用于公平对比实验（单独训 UR7e、单独训手持、合并训，三组可直接比较）。

统一后的 schema（两边一模一样）
--------------------------------
  observation.state (8D, float32):
      [ee.px, ee.py, ee.pz, ee.qx, ee.qy, ee.qz, ee.qw, gripper.pos]
      —— 末端 7D 位姿（相对 episode 第一帧）+ 夹爪指距(mm)
  action (8D, float32):
      下一帧的 observation.state（同一 episode 原点系），最后一帧丢弃
  observation.images.color:
      RGB 主相机, FPS = 20

两种输入只差“位姿来源”
----------------------
  ur7e_tcp : arm_ur7e.csv 列 timestamp,j1..j6,x,y,z,rx,ry,rz
             —— 用 x,y,z(米) + rx,ry,rz(UR 旋转矢量/轴角, 弧度)→四元数
             —— 这是 UR 控制器自带 TCP 的位姿, 与手持夹爪物理同点, 不需要 FK
  pika_vio : pika_pose.csv 列 timestamp,px,py,pz,qx,qy,qz,qw
             —— VIO 世界系下的夹爪位姿, 已是四元数(标量在后)

================================================================
输入 / 输出 数据格式
================================================================

【输入】两种 embodiment，都是「CSV + color 散图」，统一从原始数据转。
        手持的 .mcap 不读；depth / depth_raw / tactile / imu 全部忽略。

A) UR7e 遥操  (pose_source = ur7e_tcp，任务 1/3/5)
   目录: RAW_ROOT/{操作员}/{任务N}/session_YYYYMMDD_HHMMSS/
   ├── arm_ur7e.csv
   │     列: timestamp, j1,j2,j3,j4,j5,j6, x,y,z, rx,ry,rz
   │       timestamp : Unix 秒 (float)
   │       j1..j6    : 关节角(弧度)        —— 脚本不用
   │       x,y,z     : 末端 TCP 位置(米)，UR base 系
   │       rx,ry,rz  : 末端 TCP 姿态，UR 旋转矢量/轴角(弧度)
   ├── gripper_pika.csv
   │     列: timestamp, gripper_distance_mm, motor_position_rad, ... , enable, error
   │       只用 timestamp + gripper_distance_mm(毫米)
   └── images/color_<timestamp>.jpg        (depth_*.jpg / imu_data.csv 忽略)

B) 手持 Pika  (pose_source = pika_vio，任务 2/4/6)
   目录: RAW_ROOT/pika_<task>/{操作员}/{任务N}/pika_gripper_sensor_tactile_ros_YYYYMMDD_HHMMSS/
   ├── pika_pose.csv
   │     列: timestamp, px,py,pz, qx,qy,qz,qw
   │       px,py,pz   : 末端位置(米)，VIO 世界系(每 session 原点不同)
   │       qx,qy,qz,qw: 末端姿态四元数(标量在后)
   │       ★ 首行全空(仅 timestamp)，脚本自动过滤
   ├── gripper_pika.csv   (同 A，只用 gripper_distance_mm，首行常空)
   └── images/
         ├── color_<timestamp>.jpg            ← 用这个
         ├── depth_<timestamp>.jpg            (忽略)
         └── depth_raw/depth_<timestamp>.png  (忽略)
       (*.mcap 忽略)

   时间对齐: pose / gripper / color 三路按「完全相同的时间戳字符串」取交集。

【输出】LeRobot 数据集，两套字段完全对等(同一 LeRobotDataset.create 写出，
        磁盘格式 / codebase 版本一致，可单训、可合并训)。
   OUTPUT_ROOT/<dataset_name>/   (meta/ + data/ + videos/，版本由所装 lerobot 决定)

   features (meta/info.json):
     observation.state : float32, shape (8,)
        [ee.px, ee.py, ee.pz, ee.qx, ee.qy, ee.qz, ee.qw, gripper.pos]
          ee.px..pz  : 末端位置，相对【该 episode 第一帧】(米)
          ee.qx..qw  : 末端姿态四元数，相对第一帧(标量在后)
          gripper.pos: 夹爪指距(毫米，绝对值，不相对化)
     action            : float32, shape (8,)  = 下一帧的 observation.state(同一 episode 原点系)
     observation.images.color : video, shape (H,W,3), fps=20
     (+ 标准列 timestamp / frame_index / episode_index / index / task_index)

   语义:
     - 每个 session = 一个 episode；同任务多操作员合并进同一数据集
     - 重采样后 N 帧 → 输出 N-1 帧(最后一帧无 action 目标，丢弃)
     - 每个 episode 第一帧 state = [0,0,0, 0,0,0,1, gripper_0]
================================================================

关键统一点
----------
  1. 末端笛卡尔 8D（方向 B）—— UR7e 这边因 CSV 已含 TCP 位姿, 省掉 FK
  2. 相对位姿（思路1）—— 每个 episode 以第一帧为原点, 两边都做, 消除
     “VIO 世界原点 vs UR base_link” 的坐标系差异
  3. 20fps 贪心重采样（不插值）—— state / color 用同一组选中帧
  4. 全空首行过滤 —— pika_pose.csv / gripper_pika.csv 第一行常为空锚点
  5. float32 + observation.images.color + 同一 LeRobotDataset.create 写入
     —— 保证两个数据集磁盘格式 / codebase 版本字节级一致, 可合并训练

依赖
----
  pip install scipy pillow pandas numpy lerobot
"""

from __future__ import annotations

import re
import sys
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.transform import Rotation as R

# ─────────────────────────────────────────────────────────────────────────────
# ── 配置区（按需修改）────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

# 原始数据根目录（UR7e 与 手持 都在它下面, 用 marker + must_contain 区分）
RAW_ROOT = Path("/home/share_data/vla-202605/raw")

# LeRobot 输出根目录（每个数据集一个子目录）
OUTPUT_ROOT = Path("/home/share_data/vla-202605/lerobot_datasets")

# ── 任务的自然语言指令（同一任务跨 embodiment 用同一句, 便于合并/对比）────────
TASKS = {
    "peg_insertion": "insert the peg into the hole",
    "grasp_bottle":  "grasp the bottle from the table",
    "switch_on":     "switch on the device",
}

# ── 六个数据集定义 ───────────────────────────────────────────────────────────
#   pose_source  : ur7e_tcp | pika_vio   —— 决定读哪个 csv、怎么取位姿
#   marker       : 用于在 RAW_ROOT 下递归定位 session 目录的标志文件
#   must_contain : session 路径里必须出现的子串, 用于把不同任务分开
#                  ⚠️ 请按你的实际目录核对下面的 must_contain
DATASETS = [
    # ===== UR7e 遥操：每个 session 含 arm_ur7e.csv + gripper_pika.csv + images/ =====
    dict(name="pika_ur7e_peg_insertion", pose_source="ur7e_tcp",
         marker="arm_ur7e.csv", must_contain="任务1",
         task_text=TASKS["peg_insertion"], repo_id="local/pika_ur7e_peg_insertion"),
    dict(name="pika_ur7e_grasp_bottle", pose_source="ur7e_tcp",
         marker="arm_ur7e.csv", must_contain="任务3",
         task_text=TASKS["grasp_bottle"], repo_id="local/pika_ur7e_grasp_bottle"),
    dict(name="pika_ur7e_switch_on", pose_source="ur7e_tcp",
         marker="arm_ur7e.csv", must_contain="任务5",
         task_text=TASKS["switch_on"], repo_id="local/pika_ur7e_switch_on"),

    # ===== 手持 Pika：每个 session 含 pika_pose.csv + gripper_pika.csv + images/ =====
    #   手持按“任务类型顶层目录名”区分最稳（grasp 已确认是 pika_grasp_bottle）
    dict(name="pika_handheld_peg_insertion", pose_source="pika_vio",
         marker="pika_pose.csv", must_contain="pika_peg_insertion",   # ⚠️ 核对文件夹名
         task_text=TASKS["peg_insertion"], repo_id="local/pika_handheld_peg_insertion"),
    dict(name="pika_handheld_grasp_bottle", pose_source="pika_vio",
         marker="pika_pose.csv", must_contain="pika_grasp_bottle",    # ← 截图已确认
         task_text=TASKS["grasp_bottle"], repo_id="local/pika_handheld_grasp_bottle"),
    dict(name="pika_handheld_switch_on", pose_source="pika_vio",
         marker="pika_pose.csv", must_contain="pika_switch_on",       # ⚠️ 核对文件夹名
         task_text=TASKS["switch_on"], repo_id="local/pika_handheld_switch_on"),
]

# ── 相机 / 状态 / 机器人配置 ─────────────────────────────────────────────────
CAMERA_KEY = "observation.images.color"        # 两边统一相机 key
GRIPPER_COLUMN = "gripper_distance_mm"          # gripper_pika.csv 里取这一列(mm)

# 统一后的 8D 末端笛卡尔 state
STATE_NAMES = [
    "ee.px", "ee.py", "ee.pz",
    "ee.qx", "ee.qy", "ee.qz", "ee.qw",
    "gripper.pos",
]
STATE_DIM = len(STATE_NAMES)

# 统一后两套数据的控制接口相同(8D 末端 delta + 夹爪), 故用同一 robot_type
ROBOT_TYPE = "pika_ee"

# 各 pose_source 需要读取的位姿列
POSE_COLUMNS = {
    "ur7e_tcp": ["x", "y", "z", "rx", "ry", "rz"],
    "pika_vio": ["px", "py", "pz", "qx", "qy", "qz", "qw"],
}

# ── 采样 / 过滤参数 ──────────────────────────────────────────────────────────
FPS               = 20      # 目标帧率（与 UR7e 看齐）
MIN_FRAMES        = 10      # episode 最少有效帧, 不足则跳过
OVERWRITE         = True    # 输出目录已存在时是否覆盖
USE_RELATIVE_POSE = True    # 思路1：每个 episode 以第一帧为原点（两边必须一致）

# ── LeRobot 源码路径（已 pip install lerobot 则无需修改） ─────────────────────
LEROBOT_SRC = Path("/home/share_data/lerobot")
for _p in (LEROBOT_SRC, LEROBOT_SRC / "src"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError as e:
    raise ImportError(
        "无法导入 lerobot，请激活对应 conda 环境，或在配置区指定 LEROBOT_SRC 路径。\n"
        f"原始错误: {e}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# ── 位姿工具：轴角→四元数、相对位姿 ──────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def pose_df_to_pose7(df: pd.DataFrame, pose_source: str) -> np.ndarray:
    """
    把对齐/重采样后的 df 转成 (N, 7) 的 [px,py,pz, qx,qy,qz,qw]（标量在后）。
      ur7e_tcp : x,y,z(米) + rx,ry,rz(旋转矢量/轴角, 弧度) → 四元数
      pika_vio : px..qw 原样
    """
    if pose_source == "ur7e_tcp":
        xyz    = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
        rotvec = df[["rx", "ry", "rz"]].to_numpy(dtype=np.float64)
        quat   = R.from_rotvec(rotvec).as_quat()          # (N,4) [qx,qy,qz,qw]
        return np.concatenate([xyz, quat], axis=1)
    elif pose_source == "pika_vio":
        return df[["px", "py", "pz", "qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)
    else:
        raise ValueError(f"未知 pose_source: {pose_source}")


def make_pose_relative(poses: np.ndarray) -> np.ndarray:
    """
    把 (N,7) 位姿全部变换到“第一帧坐标系”下（思路1）。
      p_rel(t) = R0^{-1} (p(t) - p0)
      q_rel(t) = q0^{-1} ⊗ q(t)
    第一帧结果 = [0,0,0, 0,0,0,1]。只作用于 7D 位姿, 夹爪不参与。
    """
    p = poses[:, :3]
    q = poses[:, 3:7]                       # [qx,qy,qz,qw]
    R_all  = R.from_quat(q)                 # scipy 内部会归一化
    R0_inv = R.from_quat(q[0]).inv()
    p_rel = R0_inv.apply(p - p[0])          # (N,3)
    q_rel = (R0_inv * R_all).as_quat()      # (N,4)
    return np.concatenate([p_rel, q_rel], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# ── CSV / 图像读取 ────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def read_timestamp_csv(csv_path: Path) -> pd.DataFrame:
    """读取含 timestamp 列的 CSV，按时间戳升序返回，附加数值列 _ts。"""
    if not csv_path.exists():
        raise FileNotFoundError(f"缺少文件: {csv_path}")
    try:
        df = pd.read_csv(csv_path, dtype={"timestamp": "string"})
    except pd.errors.EmptyDataError:
        raise ValueError(f"CSV 文件为空: {csv_path}")
    if "timestamp" not in df.columns:
        raise ValueError(f"缺少 timestamp 列: {csv_path}")
    df["timestamp"] = df["timestamp"].astype("string").str.strip()
    if df["timestamp"].isna().any():
        raise ValueError(f"timestamp 列含空值: {csv_path}")
    df["_ts"] = pd.to_numeric(df["timestamp"], errors="raise")
    return df.sort_values("_ts", kind="stable").reset_index(drop=True)


def read_pose_csv(csv_path: Path, pose_source: str) -> pd.DataFrame:
    """读位姿 CSV，强制位姿列为数值，丢掉空行（如 pika_pose.csv 全空首行）。"""
    df = read_timestamp_csv(csv_path)
    cols = POSE_COLUMNS[pose_source]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} 缺少位姿列: {missing}")
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    before = len(df)
    df = df.dropna(subset=cols).reset_index(drop=True)

    # pika_vio 额外剔除零模四元数行（极少见, 但会让 from_quat 崩）
    if pose_source == "pika_vio" and len(df):
        qn = np.linalg.norm(df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64), axis=1)
        df = df[qn > 1e-6].reset_index(drop=True)

    dropped = before - len(df)
    if dropped:
        print(f"      过滤无效位姿行: {dropped}")
    return df


def read_gripper_csv(csv_path: Path) -> pd.DataFrame:
    """读夹爪 CSV，只保留 timestamp + gripper_distance_mm，丢掉空行。"""
    df = read_timestamp_csv(csv_path)
    if GRIPPER_COLUMN not in df.columns:
        raise ValueError(f"{csv_path} 缺少列: {GRIPPER_COLUMN}")
    df[GRIPPER_COLUMN] = pd.to_numeric(df[GRIPPER_COLUMN], errors="coerce")
    before = len(df)
    df = df.dropna(subset=[GRIPPER_COLUMN]).reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"      过滤无效夹爪行: {dropped}")
    return df


def read_color_map(image_dir: Path) -> dict[str, Path]:
    """扫描 images/ 下 color_<ts>.jpg(或 .png)，返回 {ts_str: path}。depth_* 忽略。"""
    if not image_dir.exists():
        raise FileNotFoundError(f"图像目录不存在: {image_dir}")
    img_map: dict[str, Path] = {}
    for p in sorted(image_dir.glob("color_*.jpg")):
        key = p.stem.removeprefix("color_")
        if key in img_map:
            raise ValueError(f"重复时间戳 color 图像: color_{key}")
        img_map[key] = p
    if not img_map:
        for p in sorted(image_dir.glob("color_*.png")):
            img_map[p.stem.removeprefix("color_")] = p
    return img_map


# ─────────────────────────────────────────────────────────────────────────────
# ── 对齐 / 重采样 / 构造 state-action ─────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def align_modalities(
    pose_df: pd.DataFrame,
    gripper_df: pd.DataFrame,
    color_map: dict[str, Path],
    pose_source: str,
) -> pd.DataFrame:
    """取 pose / gripper / color 三路时间戳交集（保持 pose 行顺序）。"""
    pose_ts_list   = pose_df["timestamp"].tolist()
    gripper_ts_set = set(gripper_df["timestamp"].tolist())
    color_ts_set   = set(color_map.keys())

    common  = set(pose_ts_list) & gripper_ts_set & color_ts_set
    ordered = [ts for ts in pose_ts_list if ts in common]
    if len(ordered) < 2:
        raise ValueError(
            f"三模态时间戳交集不足 2 帧 "
            f"(pose={len(pose_ts_list)}, gripper={len(gripper_ts_set)}, "
            f"color={len(color_ts_set)}, common={len(ordered)})"
        )

    order_map = {ts: i for i, ts in enumerate(ordered)}

    def _filter(df: pd.DataFrame) -> pd.DataFrame:
        f = df[df["timestamp"].isin(order_map)].copy()
        f["_order"] = f["timestamp"].map(order_map)
        return f.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)

    pose_a = _filter(pose_df)
    grp_a  = _filter(gripper_df)
    if pose_a["timestamp"].tolist() != grp_a["timestamp"].tolist():
        raise AssertionError("pose 与 gripper 对齐后时间戳顺序不一致，请检查原始数据。")

    keep_cols = ["timestamp", "_ts"] + POSE_COLUMNS[pose_source]
    merged = pose_a[keep_cols].merge(
        grp_a[["timestamp", GRIPPER_COLUMN]],
        on="timestamp", how="inner", validate="one_to_one",
    )
    if len(merged) != len(ordered):
        raise ValueError(f"merge 后行数异常: 预期 {len(ordered)}, 实际 {len(merged)}")

    merged["color_path"] = [str(color_map[ts].resolve()) for ts in ordered]
    return merged.reset_index(drop=True)


def resample_to_fixed_fps(df: pd.DataFrame, fps: int) -> pd.DataFrame:
    """贪心重采样：从第 0 帧起，每次取距下一目标时刻(+1/fps)最近的原始帧。不插值。"""
    ts_arr   = df["_ts"].astype(np.float64).to_numpy()
    interval = 1.0 / float(fps)
    selected = [0]
    next_t   = float(ts_arr[0]) + interval
    for idx in range(1, len(ts_arr)):
        t = float(ts_arr[idx])
        if t + 1e-9 < next_t:
            continue
        selected.append(idx)
        next_t += interval
        while next_t <= t + 1e-9:
            next_t += interval
    if len(selected) < 2:
        raise ValueError(f"重采样到 {fps} fps 后不足 2 帧，无法构造 action。")
    return df.iloc[selected].copy().reset_index(drop=True)


def build_export_df(aligned_df: pd.DataFrame, pose_source: str) -> pd.DataFrame:
    """
    重采样 → 8D 末端 state（可选相对位姿）→ action = 下一帧 state，丢最后一帧。
    state = [pose7(相对) , gripper(mm)] , float32
    """
    resampled = resample_to_fixed_fps(aligned_df, FPS)

    pose7 = pose_df_to_pose7(resampled, pose_source)            # (N,7) float64
    if USE_RELATIVE_POSE:
        pose7 = make_pose_relative(pose7)                       # 第一帧为原点

    gripper = resampled[GRIPPER_COLUMN].to_numpy(dtype=np.float64)   # (N,)
    state   = np.concatenate([pose7, gripper[:, None]], axis=1).astype(np.float32)  # (N,8)
    assert state.shape[1] == STATE_DIM, f"state 维度应为 {STATE_DIM}, 实得 {state.shape[1]}"

    export = resampled.iloc[:-1].copy().reset_index(drop=True)
    export["observation.state"] = list(state[:-1])
    export["action"]            = list(state[1:])
    return export


# ─────────────────────────────────────────────────────────────────────────────
# ── LeRobot dataset 操作 ──────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def get_rgb_shape(image_path: str) -> tuple[int, int, int]:
    with Image.open(image_path) as im:
        w, h = im.convert("RGB").size
    return h, w, 3


def create_lerobot_dataset(repo_id: str, output_dir: Path, first_img_path: str) -> "LeRobotDataset":
    h, w, c = get_rgb_shape(first_img_path)
    features = {
        "observation.state": {"dtype": "float32", "shape": (STATE_DIM,), "names": STATE_NAMES},
        "action":            {"dtype": "float32", "shape": (STATE_DIM,), "names": STATE_NAMES},
        CAMERA_KEY: {
            "dtype": "video",
            "shape": (h, w, c),
            "names": ["height", "width", "channels"],
            "info": {
                "video.fps":          float(FPS),
                "video.height":       h,
                "video.width":        w,
                "video.channels":     c,
                "video.codec":        "av1",
                "video.pix_fmt":      "yuv420p",
                "video.is_depth_map": False,
                "has_audio":          False,
            },
        },
    }
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=FPS,
        features=features,
        root=output_dir,
        robot_type=ROBOT_TYPE,
        use_videos=True,
    )


def add_episode(dataset: "LeRobotDataset", export_df: pd.DataFrame, task_text: str) -> None:
    total = len(export_df)
    for frame_idx, record in enumerate(export_df.to_dict(orient="records")):
        with Image.open(record["color_path"]) as im:
            rgb = np.asarray(im.convert("RGB"))     # (H,W,3) uint8
        dataset.add_frame({
            "observation.state": np.asarray(record["observation.state"], dtype=np.float32),
            "action":            np.asarray(record["action"],            dtype=np.float32),
            CAMERA_KEY:          rgb,
            "task":              task_text,
        })
        if (frame_idx + 1) % 50 == 0 or (frame_idx + 1) == total:
            print(f"      写入帧 {frame_idx + 1:4d}/{total}", end="\r")
    dataset.save_episode()
    print()


# ─────────────────────────────────────────────────────────────────────────────
# ── session 发现 / 单 session 处理 ────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def discover_sessions(marker: str, must_contain: str) -> list[Path]:
    """
    在 RAW_ROOT 下递归找含 marker 文件的目录 = 一个 session；
    只保留路径里包含 must_contain 的, 按目录名(含时间戳)排序确保 episode 顺序确定。
    对 UR7e(marker=arm_ur7e.csv) / 手持(marker=pika_pose.csv) 两种布局都适用。
    """
    sessions: list[Path] = []
    for m in RAW_ROOT.rglob(marker):
        sess = m.parent
        if must_contain in str(sess):
            sessions.append(sess)
    sessions = sorted(set(sessions), key=lambda p: p.name)
    return sessions


def process_session(session_path: Path, pose_source: str) -> "pd.DataFrame | None":
    """读取单 session → export_df；任何错误均 catch 打印并返回 None。"""
    pose_csv = "arm_ur7e.csv" if pose_source == "ur7e_tcp" else "pika_pose.csv"
    try:
        pose_df    = read_pose_csv(session_path / pose_csv, pose_source)
        gripper_df = read_gripper_csv(session_path / "gripper_pika.csv")
        color_map  = read_color_map(session_path / "images")
        if not color_map:
            print(f"      [SKIP] images/ 下无 color_*: {session_path.name}")
            return None

        aligned   = align_modalities(pose_df, gripper_df, color_map, pose_source)
        export_df = build_export_df(aligned, pose_source)
        if len(export_df) < MIN_FRAMES:
            print(f"      [SKIP] 有效帧过少 ({len(export_df)} < {MIN_FRAMES}): {session_path.name}")
            return None
        return export_df
    except Exception as ex:
        print(f"      [ERROR] {session_path}: {ex}")
        return None


def convert_dataset(cfg: dict) -> None:
    """处理一个数据集：发现所有 session → 转成一个 LeRobot dataset。"""
    name        = cfg["name"]
    pose_source = cfg["pose_source"]
    task_text   = cfg["task_text"]
    repo_id     = cfg["repo_id"]
    output_dir  = OUTPUT_ROOT / name

    bar = "─" * 70
    print(f"\n{bar}")
    print(f"  数据集: {name}   (pose_source={pose_source})")
    print(f"  指令  : {task_text}")
    print(f"  来源  : RAW_ROOT 下 marker={cfg['marker']!r}, 含 {cfg['must_contain']!r}")
    print(bar)

    sessions = discover_sessions(cfg["marker"], cfg["must_contain"])
    if not sessions:
        print(f"  [WARN] 未找到任何 session，跳过 {name}\n")
        return
    print(f"  找到 {len(sessions)} 个候选 session")

    print("\n  预处理 session ...")
    valid: list[tuple[Path, pd.DataFrame]] = []
    for sess in sessions:
        print(f"    {sess.name} ...", end=" ")
        export_df = process_session(sess, pose_source)
        if export_df is not None:
            dur = (pd.to_numeric(export_df["timestamp"].iloc[-1])
                   - pd.to_numeric(export_df["timestamp"].iloc[0]))
            print(f"OK  {len(export_df)} frames  {dur:.1f}s")
            valid.append((sess, export_df))

    if not valid:
        print(f"  [WARN] 所有 session 预处理失败，跳过 {name}\n")
        return
    print(f"\n  有效 session: {len(valid)} / {len(sessions)}")

    if output_dir.exists():
        if OVERWRITE:
            print(f"  覆盖已有输出目录: {output_dir}")
            shutil.rmtree(output_dir)
        else:
            raise RuntimeError(f"输出目录非空且 OVERWRITE=False: {output_dir}")

    first_img = valid[0][1]["color_path"].iloc[0]
    print(f"\n  创建 LeRobotDataset ({repo_id})  参考图像尺寸 {get_rgb_shape(first_img)}")
    try:
        dataset = create_lerobot_dataset(repo_id, output_dir, first_img)
        for ep_idx, (sess, export_df) in enumerate(valid):
            print(f"\n  Episode {ep_idx:03d}  {sess.name}  ({len(export_df)} frames)")
            add_episode(dataset, export_df, task_text)
        dataset.finalize()
        tmp = output_dir / "images"
        if tmp.exists():
            shutil.rmtree(tmp)
    except Exception:
        if output_dir.exists():
            shutil.rmtree(output_dir)
        raise

    print(f"\n  ✅ {name}  episodes={dataset.num_episodes}  frames={dataset.num_frames}")
    info_path = output_dir / "meta" / "info.json"
    if info_path.exists():
        print("\n  ── meta/info.json ──")
        print(info_path.read_text(encoding="utf-8"))


# ─────────────────────────────────────────────────────────────────────────────
# ── 主流程 ────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 70)
    print("Pika 统一转换 → LeRobot（UR7e + 手持, 末端 8D, 相对位姿, 20fps）")
    print(f"  RAW_ROOT          : {RAW_ROOT}")
    print(f"  OUTPUT_ROOT       : {OUTPUT_ROOT}")
    print(f"  数据集数          : {len(DATASETS)}")
    print(f"  FPS={FPS}  STATE_DIM={STATE_DIM}  USE_RELATIVE_POSE={USE_RELATIVE_POSE}")
    print(f"  CAMERA_KEY={CAMERA_KEY}  dtype=float32")
    print("=" * 70)

    results, errors = [], []
    for cfg in DATASETS:
        try:
            convert_dataset(cfg)
            info_path = OUTPUT_ROOT / cfg["name"] / "meta" / "info.json"
            if info_path.exists():
                info = json.loads(info_path.read_text(encoding="utf-8"))
                results.append((cfg["name"],
                                info.get("total_episodes", "?"),
                                info.get("total_frames", "?")))
        except Exception as ex:
            print(f"\n  [FATAL] {cfg['name']} 转换失败: {ex}")
            import traceback; traceback.print_exc()
            errors.append((cfg["name"], str(ex)))

    print("\n" + "=" * 70)
    print("转换汇总")
    print("=" * 70)
    for name, eps, frames in results:
        print(f"  ✅  {name:<32}  episodes={eps}  frames={frames}")
    for name, msg in errors:
        print(f"  ❌  {name:<32}  {msg}")
    print("=" * 70)
    print(f"完成: {len(results)} 成功, {len(errors)} 失败   输出: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
