from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

CAMERA_KEY = "observation.images.right_wrist_0_rgb"
DEFAULT_TASK = "pick object and place"
DEFAULT_CONFIG = {
    "task": DEFAULT_TASK,
    "raw_fps": 30,
    "video_codec": "h264",
    "episodes": None,
    "preprocess": ["delete_ori", {"name": "downsample", "factor": 3}],
}
STATE_SPECS = {
    "joint": {
        "robot_type": "ur_pika_joint",
        "columns": ["j1", "j2", "j3", "j4", "j5", "j6", "gripper_distance_mm"],
        "names": [
            "joint_1.pos",
            "joint_2.pos",
            "joint_3.pos",
            "joint_4.pos",
            "joint_5.pos",
            "joint_6.pos",
            "gripper.pos",
        ],
    },
    "tcp": {
        "robot_type": "ur_pika_tcp",
        "columns": ["x", "y", "z", "rx", "ry", "rz", "gripper_distance_mm"],
        "names": [
            "tcp_x.pos",
            "tcp_y.pos",
            "tcp_z.pos",
            "tcp_rx.pos",
            "tcp_ry.pos",
            "tcp_rz.pos",
            "gripper.pos",
        ],
    },
}


def detect_pregrasp_end(
    frame_df: pd.DataFrame,
    motion_speed_threshold: float = 0.5,
    motion_jump_threshold_mm: float = 1.0,
    stable_window: int = 8,
    stationary_speed_tolerance: float = 0.01,
    stationary_distance_range_mm: float = 0.02,
) -> dict:
    df = frame_df.copy().reset_index(drop=True)
    df["distance_jump_mm"] = df["gripper_distance_mm"].diff().fillna(0.0).abs()
    motion_mask = (
        df["motor_speed"].abs().gt(motion_speed_threshold)
        | df["distance_jump_mm"].gt(motion_jump_threshold_mm)
    )
    if not motion_mask.any():
        raise ValueError("No significant gripper motion detected.")

    first_motion_idx = int(np.flatnonzero(motion_mask.to_numpy())[0])
    for start_idx in range(first_motion_idx + 1, len(df) - stable_window + 1):
        window = df.iloc[start_idx : start_idx + stable_window]
        speed_ok = window["motor_speed"].abs().max() <= stationary_speed_tolerance
        dist_ok = (
            window["gripper_distance_mm"].max() - window["gripper_distance_mm"].min()
            <= stationary_distance_range_mm
        )
        if speed_ok and dist_ok:
            return {
                "first_motion_idx": first_motion_idx,
                "start_idx": start_idx,
                "start_timestamp_s": float(df.loc[start_idx, "timestamp_s"]),
            }
    raise ValueError("Unable to locate the end of the pre-grasp state.")


def step_delete_ori(df: pd.DataFrame, ctx: dict, step: dict) -> pd.DataFrame:
    marker = detect_pregrasp_end(df, **{k: v for k, v in step.items() if k != "name"})
    out = df.loc[df["timestamp_s"] >= marker["start_timestamp_s"]].copy().reset_index(drop=True)
    ctx["detected_start_timestamp_s"] = marker["start_timestamp_s"]
    ctx["trace"].append(
        {
            "step": "delete_ori",
            "rows_before": len(df),
            "rows_after": len(out),
            "start_timestamp_s": marker["start_timestamp_s"],
            "start_index": marker["start_idx"],
        }
    )
    return out


def step_downsample(df: pd.DataFrame, ctx: dict, step: dict) -> pd.DataFrame:
    factor = int(step.get("factor", 3))
    if factor <= 0:
        raise ValueError("downsample factor must be a positive integer.")
    out = df.iloc[::factor].copy().reset_index(drop=True)
    out["dt_s"] = out["timestamp_s"].diff()
    ctx["trace"].append(
        {
            "step": "downsample",
            "rows_before": len(df),
            "rows_after": len(out),
            "factor": factor,
        }
    )
    return out


PREPROCESSORS = {
    "delete_ori": step_delete_ori,
    "downsample": step_downsample,
}


def load_config(path: Path) -> dict:
    cfg = {**DEFAULT_CONFIG, **json.loads(path.read_text(encoding="utf-8"))}
    cfg["config_path"] = str(path.resolve())
    cfg["raw_dir"] = Path(cfg["raw_dir"])
    cfg["output_dir"] = Path(cfg["output_dir"])
    if cfg["state_mode"] not in STATE_SPECS:
        raise ValueError(f"state_mode must be one of {sorted(STATE_SPECS)}")
    if cfg["media_mode"] not in {"image", "video"}:
        raise ValueError("media_mode must be 'image' or 'video'")
    cfg["preprocess"] = normalize_preprocess(cfg.get("preprocess", []))
    cfg["dataset_fps"] = get_dataset_fps(cfg["raw_fps"], cfg["preprocess"])
    return cfg


def normalize_preprocess(steps: list) -> list[dict]:
    normalized = []
    for step in steps:
        item = {"name": step} if isinstance(step, str) else dict(step)
        name = item.get("name")
        if name not in PREPROCESSORS:
            raise ValueError(f"Unknown preprocess step: {name}. Known: {sorted(PREPROCESSORS)}")
        normalized.append(item)
    return normalized


def get_dataset_fps(raw_fps: int, steps: list[dict]) -> int:
    fps = raw_fps
    for step in steps:
        if step["name"] == "downsample":
            factor = int(step.get("factor", 3))
            if factor <= 0 or fps % factor != 0:
                raise ValueError(f"Invalid downsample factor={factor} for current fps={fps}")
            fps //= factor
    return fps


def list_episode_dirs(raw_dir: Path, names: list[str] | None) -> list[Path]:
    dirs = [raw_dir / name for name in names] if names else sorted(p for p in raw_dir.iterdir() if p.is_dir())
    needed = {"arm_ur7e.csv", "gripper_pika.csv", "images"}
    missing = [str(p) for p in dirs if not p.exists() or not needed.issubset({x.name for x in p.iterdir()})]
    if missing:
        raise FileNotFoundError(f"Episode directories are missing required inputs: {missing}")
    return dirs


def prepare_output_root(output_dir: Path) -> None:
    if output_dir.exists():
        if any(output_dir.iterdir()):
            raise RuntimeError(f"Output directory is not empty: {output_dir}")
        output_dir.rmdir()


def load_episode_df(episode_dir: Path) -> tuple[pd.DataFrame, dict]:
    arm_df = pd.read_csv(episode_dir / "arm_ur7e.csv", dtype={"timestamp": "string"}).rename(
        columns={"timestamp": "timestamp_key"}
    )
    gripper_df = pd.read_csv(episode_dir / "gripper_pika.csv", dtype={"timestamp": "string"}).rename(
        columns={"timestamp": "timestamp_key"}
    )
    for df in (arm_df, gripper_df):
        df["timestamp_s"] = df["timestamp_key"].astype(float)

    image_dir = episode_dir / "images"
    color_df = pd.DataFrame(
        {
            "timestamp_key": [p.stem.removeprefix("color_") for p in sorted(image_dir.glob("color_*.jpg"))],
            "color_path": [str(p.resolve()) for p in sorted(image_dir.glob("color_*.jpg"))],
        }
    )
    depth_df = pd.DataFrame(
        {
            "timestamp_key": [p.stem.removeprefix("depth_") for p in sorted(image_dir.glob("depth_*.jpg"))],
            "depth_path": [str(p.resolve()) for p in sorted(image_dir.glob("depth_*.jpg"))],
        }
    )
    image_df = color_df.merge(depth_df, on="timestamp_key", how="inner", validate="one_to_one")
    if image_df.empty:
        raise ValueError(f"No RGB / depth image pairs found in {episode_dir}")
    image_df["timestamp_s"] = image_df["timestamp_key"].astype(float)

    merged = (
        arm_df.merge(gripper_df, on=["timestamp_key", "timestamp_s"], how="inner", validate="one_to_one")
        .merge(image_df, on=["timestamp_key", "timestamp_s"], how="inner", validate="one_to_one")
        .sort_values("timestamp_s", kind="stable")
        .reset_index(drop=True)
    )
    if not merged["timestamp_key"].is_unique:
        raise ValueError(f"Duplicate timestamps remain after alignment in {episode_dir}")

    meta = {
        "image_pairing": {
            "dropped_color_count": int(len(color_df) - len(image_df)),
            "dropped_depth_count": int(len(depth_df) - len(image_df)),
        }
    }
    return merged, meta


def apply_preprocess(df: pd.DataFrame, steps: list[dict]) -> tuple[pd.DataFrame, dict]:
    ctx = {"trace": [], "detected_start_timestamp_s": None}
    for step in steps:
        df = PREPROCESSORS[step["name"]](df, ctx, step)
    if df.empty:
        raise RuntimeError("Episode became empty after preprocessing.")
    return df, ctx


def build_export_df(df: pd.DataFrame, state_columns: list[str]) -> pd.DataFrame:
    if len(df) < 2:
        raise ValueError("At least two frames are required after preprocessing.")
    current = df.loc[:, state_columns].reset_index(drop=True)
    export_df = df.iloc[:-1].copy().reset_index(drop=True)
    export_df["observation.state"] = current.iloc[:-1].to_numpy(dtype=np.float32).tolist()
    export_df["action"] = current.shift(-1).iloc[:-1].to_numpy(dtype=np.float32).tolist()
    return export_df


def image_shape(image_path: str) -> tuple[int, int, int]:
    with Image.open(image_path) as image:
        width, height = image.size
    return height, width, 3


def create_dataset(cfg: dict, first_color_path: str) -> LeRobotDataset:
    state_spec = STATE_SPECS[cfg["state_mode"]]
    h, w, c = image_shape(first_color_path)
    visual_dtype = "video" if cfg["media_mode"] == "video" else "image"
    features = {
        "observation.state": {"dtype": "float32", "shape": (len(state_spec["names"]),), "names": state_spec["names"]},
        "action": {"dtype": "float32", "shape": (len(state_spec["names"]),), "names": state_spec["names"]},
        CAMERA_KEY: {"dtype": visual_dtype, "shape": (h, w, c), "names": ["height", "width", "channels"]},
    }
    return LeRobotDataset.create(
        repo_id=str(cfg["output_dir"]),
        fps=cfg["dataset_fps"],
        features=features,
        root=cfg["output_dir"],
        robot_type=state_spec["robot_type"],
        use_videos=cfg["media_mode"] == "video",
        vcodec=cfg["video_codec"],
    )


def add_episode(dataset: LeRobotDataset, export_df: pd.DataFrame, task: str) -> None:
    for record in export_df.to_dict(orient="records"):
        with Image.open(record["color_path"]) as image:
            rgb = np.asarray(image)
        dataset.add_frame(
            {
                "observation.state": np.asarray(record["observation.state"], dtype=np.float32),
                "action": np.asarray(record["action"], dtype=np.float32),
                CAMERA_KEY: rgb,
                "task": task,
            }
        )
    dataset.save_episode()


def write_summary(cfg: dict, summaries: list[dict]) -> None:
    payload = {
        "config_path": cfg["config_path"],
        "raw_dir": str(cfg["raw_dir"]),
        "output_dir": str(cfg["output_dir"]),
        "state_mode": cfg["state_mode"],
        "media_mode": cfg["media_mode"],
        "task": cfg["task"],
        "raw_fps": cfg["raw_fps"],
        "dataset_fps": cfg["dataset_fps"],
        "preprocess": cfg["preprocess"],
        "episodes": summaries,
    }
    (cfg["output_dir"] / "processing_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def process_dataset(cfg: dict) -> list[dict]:
    prepare_output_root(cfg["output_dir"])
    episode_dirs = list_episode_dirs(cfg["raw_dir"], cfg.get("episodes"))
    state_columns = STATE_SPECS[cfg["state_mode"]]["columns"]
    dataset, summaries = None, []

    try:
        for episode_dir in episode_dirs:
            aligned_df, meta = load_episode_df(episode_dir)
            processed_df, ctx = apply_preprocess(aligned_df.copy(), cfg["preprocess"])
            export_df = build_export_df(processed_df, state_columns)
            dataset = dataset or create_dataset(cfg, export_df.loc[0, "color_path"])
            add_episode(dataset, export_df, cfg["task"])

            summary = {
                "episode_name": episode_dir.name,
                "rows_aligned": len(aligned_df),
                "rows_after_preprocess": len(processed_df),
                "rows_exported": len(export_df),
                "detected_start_timestamp_s": ctx["detected_start_timestamp_s"],
                "image_pairing": meta["image_pairing"],
                "preprocess_trace": ctx["trace"],
            }
            summaries.append(summary)
            print(
                f"[processed] episode={summary['episode_name']} aligned={summary['rows_aligned']} "
                f"after_preprocess={summary['rows_after_preprocess']} exported={summary['rows_exported']}"
            )

        if dataset is None:
            raise RuntimeError("No dataset was created.")

        dataset.finalize()
        write_summary(cfg, summaries)
        return summaries
    except Exception:
        if cfg["output_dir"].exists():
            shutil.rmtree(cfg["output_dir"])
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Process UR7e + Pika raw data with a JSON config file.")
    parser.add_argument("--config", required=True, type=Path, help="Path to a JSON config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(
        "Configuration:\n"
        f"  raw_dir={cfg['raw_dir']}\n"
        f"  output_dir={cfg['output_dir']}\n"
        f"  state_mode={cfg['state_mode']}\n"
        f"  media_mode={cfg['media_mode']}\n"
        f"  preprocess={[step['name'] for step in cfg['preprocess']]}\n"
        f"  dataset_fps={cfg['dataset_fps']}"
    )
    summaries = process_dataset(cfg)
    print(
        "\nDone.\n"
        f"  episodes={len(summaries)}\n"
        f"  exported_frames={sum(item['rows_exported'] for item in summaries)}\n"
        f"  dataset_root={cfg['output_dir']}"
    )


if __name__ == "__main__":
    main()
