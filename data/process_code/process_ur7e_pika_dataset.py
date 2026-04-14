from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

CAMERA_KEY = "observation.images.right_wrist_0_rgb"
DEFAULT_TASK = "pick object and place"

STATE_SPECS = {
    "joint": {
        "robot_type": "ur_pika_joint",
        "state_columns": ["j1", "j2", "j3", "j4", "j5", "j6", "gripper_distance_mm"],
        "state_names": [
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
        "state_columns": ["x", "y", "z", "rx", "ry", "rz", "gripper_distance_mm"],
        "state_names": [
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


@dataclass
class ProcessConfig:
    raw_dir: Path
    output_dir: Path
    state_mode: str
    media_mode: str
    preprocess_steps: list[str]
    task: str = DEFAULT_TASK
    raw_fps: int = 30
    downsample_factor: int = 3
    video_codec: str = "h264"
    episodes: list[str] | None = None

    @property
    def use_videos(self) -> bool:
        return self.media_mode == "video"

    @property
    def visual_dtype(self) -> str:
        return "video" if self.use_videos else "image"

    @property
    def robot_type(self) -> str:
        return STATE_SPECS[self.state_mode]["robot_type"]

    @property
    def state_columns(self) -> list[str]:
        return list(STATE_SPECS[self.state_mode]["state_columns"])

    @property
    def state_names(self) -> list[str]:
        return list(STATE_SPECS[self.state_mode]["state_names"])

    @property
    def dataset_fps(self) -> int:
        if "downsample" not in self.preprocess_steps:
            return self.raw_fps
        if self.downsample_factor <= 0:
            raise ValueError("downsample_factor must be a positive integer.")
        if self.raw_fps % self.downsample_factor != 0:
            raise ValueError(
                f"raw_fps={self.raw_fps} is not divisible by downsample_factor={self.downsample_factor}."
            )
        return self.raw_fps // self.downsample_factor


@dataclass
class EpisodeBundle:
    episode_name: str
    episode_dir: Path
    arm_df: pd.DataFrame
    gripper_df: pd.DataFrame
    image_df: pd.DataFrame
    audit_df: pd.DataFrame
    working_df: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeSummary:
    episode_name: str
    rows_aligned: int
    rows_after_preprocess: int
    rows_exported: int
    detected_start_timestamp_s: float | None = None
    image_pairing: dict[str, Any] = field(default_factory=dict)
    preprocess_trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_name": self.episode_name,
            "rows_aligned": self.rows_aligned,
            "rows_after_preprocess": self.rows_after_preprocess,
            "rows_exported": self.rows_exported,
            "detected_start_timestamp_s": self.detected_start_timestamp_s,
            "image_pairing": self.image_pairing,
            "preprocess_trace": self.preprocess_trace,
        }


class EpisodePreprocessor:
    name = "base"

    def apply(self, bundle: EpisodeBundle, config: ProcessConfig) -> EpisodeBundle:
        raise NotImplementedError


PREPROCESSOR_REGISTRY: dict[str, type[EpisodePreprocessor]] = {}


def register_preprocessor(name: str):
    def decorator(cls: type[EpisodePreprocessor]) -> type[EpisodePreprocessor]:
        PREPROCESSOR_REGISTRY[name] = cls
        cls.name = name
        return cls

    return decorator


def append_trace(bundle: EpisodeBundle, step_name: str, rows_before: int, rows_after: int, **extra: Any) -> None:
    trace = bundle.metadata.setdefault("preprocess_trace", [])
    trace.append(
        {
            "step": step_name,
            "rows_before": rows_before,
            "rows_after": rows_after,
            **extra,
        }
    )


@register_preprocessor("delete_ori")
class DeleteOriPreprocessor(EpisodePreprocessor):
    def apply(self, bundle: EpisodeBundle, config: ProcessConfig) -> EpisodeBundle:
        rows_before = len(bundle.working_df)
        marker = detect_pregrasp_end(bundle.working_df)
        bundle.working_df = (
            bundle.working_df.loc[bundle.working_df["timestamp_s"] >= marker["start_timestamp_s"]]
            .copy()
            .reset_index(drop=True)
        )
        bundle.metadata["detected_start_timestamp_s"] = marker["start_timestamp_s"]
        append_trace(
            bundle,
            self.name,
            rows_before,
            len(bundle.working_df),
            start_timestamp_s=marker["start_timestamp_s"],
            start_index=marker["start_idx"],
        )
        return bundle


@register_preprocessor("downsample")
class DownsamplePreprocessor(EpisodePreprocessor):
    def apply(self, bundle: EpisodeBundle, config: ProcessConfig) -> EpisodeBundle:
        rows_before = len(bundle.working_df)
        if config.downsample_factor <= 0:
            raise ValueError("downsample_factor must be a positive integer.")

        sampled_df = bundle.working_df.iloc[:: config.downsample_factor].copy().reset_index(drop=True)
        sampled_df["dt_s"] = sampled_df["timestamp_s"].diff()
        bundle.working_df = sampled_df
        append_trace(
            bundle,
            self.name,
            rows_before,
            len(bundle.working_df),
            factor=config.downsample_factor,
        )
        return bundle


def parse_preprocess_steps(raw_value: str) -> list[str]:
    spec = raw_value.strip()
    if not spec or spec.lower() in {"none", "[]"}:
        return []

    if spec.startswith("[") and spec.endswith("]"):
        spec = spec[1:-1]

    steps = []
    for item in spec.split(","):
        step = item.strip().strip("'\"")
        if step:
            steps.append(step)

    unknown_steps = [step for step in steps if step not in PREPROCESSOR_REGISTRY]
    if unknown_steps:
        known = ", ".join(sorted(PREPROCESSOR_REGISTRY))
        raise ValueError(f"Unknown preprocess step(s): {unknown_steps}. Known steps: {known}")

    return steps


def prepare_output_root(output_root: Path) -> None:
    if output_root.exists():
        if any(output_root.iterdir()):
            raise RuntimeError(
                f"Output directory is not empty: {output_root}. Delete it manually before re-running export."
            )
        output_root.rmdir()


def list_episode_dirs(raw_dir: Path, episodes: list[str] | None = None) -> list[Path]:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    if episodes:
        episode_dirs = [raw_dir / name for name in episodes]
    else:
        episode_dirs = sorted(path for path in raw_dir.iterdir() if path.is_dir())

    required_files = {"arm_ur7e.csv", "gripper_pika.csv", "images"}
    valid_episode_dirs = []
    missing = []
    for episode_dir in episode_dirs:
        names = {path.name for path in episode_dir.iterdir()} if episode_dir.exists() else set()
        if episode_dir.exists() and required_files.issubset(names):
            valid_episode_dirs.append(episode_dir)
        else:
            missing.append(str(episode_dir))

    if missing:
        raise FileNotFoundError(f"Episode directories are missing required inputs: {missing}")

    if not valid_episode_dirs:
        raise RuntimeError(f"No valid episode directories found under {raw_dir}")

    return valid_episode_dirs


def load_raw_episode(episode_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    arm_df = pd.read_csv(episode_dir / "arm_ur7e.csv", dtype={"timestamp": "string"})
    gripper_df = pd.read_csv(episode_dir / "gripper_pika.csv", dtype={"timestamp": "string"})

    image_dir = episode_dir / "images"
    color_paths = sorted(image_dir.glob("color_*.jpg"))
    depth_paths = sorted(image_dir.glob("depth_*.jpg"))

    if not color_paths:
        raise FileNotFoundError(f"No RGB images found under {image_dir}")
    if not depth_paths:
        raise FileNotFoundError(f"No depth images found under {image_dir}")

    color_df = pd.DataFrame(
        {
            "timestamp_key": [path.stem.removeprefix("color_") for path in color_paths],
            "color_path": [str(path.resolve()) for path in color_paths],
        }
    )
    depth_df = pd.DataFrame(
        {
            "timestamp_key": [path.stem.removeprefix("depth_") for path in depth_paths],
            "depth_path": [str(path.resolve()) for path in depth_paths],
        }
    )

    image_df = color_df.merge(depth_df, on="timestamp_key", how="inner", validate="one_to_one")
    dropped_color_count = len(color_df) - len(image_df)
    dropped_depth_count = len(depth_df) - len(image_df)
    if image_df.empty:
        raise ValueError(f"No RGB / depth image pairs found in {episode_dir}")
    image_df.attrs["dropped_color_count"] = dropped_color_count
    image_df.attrs["dropped_depth_count"] = dropped_depth_count

    arm_df = arm_df.rename(columns={"timestamp": "timestamp_key"}).copy()
    gripper_df = gripper_df.rename(columns={"timestamp": "timestamp_key"}).copy()

    arm_df["timestamp_s"] = arm_df["timestamp_key"].astype(float)
    gripper_df["timestamp_s"] = gripper_df["timestamp_key"].astype(float)
    image_df["timestamp_s"] = image_df["timestamp_key"].astype(float)
    return arm_df, gripper_df, image_df


def build_audit_table(
    arm_df: pd.DataFrame,
    gripper_df: pd.DataFrame,
    image_df: pd.DataFrame,
) -> pd.DataFrame:
    merged = arm_df.merge(
        gripper_df,
        on=["timestamp_key", "timestamp_s"],
        how="inner",
        validate="one_to_one",
        suffixes=("_arm", "_gripper"),
    )
    merged = merged.merge(
        image_df,
        on=["timestamp_key", "timestamp_s"],
        how="inner",
        validate="one_to_one",
    )
    merged = merged.sort_values("timestamp_s", kind="stable").reset_index(drop=True)

    if not merged["timestamp_key"].is_unique:
        raise ValueError("Merged audit table still contains duplicate timestamps.")

    return merged


def detect_pregrasp_end(
    frame_df: pd.DataFrame,
    motion_speed_threshold: float = 0.5,
    motion_jump_threshold_mm: float = 1.0,
    stable_window: int = 8,
    stationary_speed_tolerance: float = 0.01,
    stationary_distance_range_mm: float = 0.02,
) -> dict[str, float | int]:
    work_df = frame_df.copy().reset_index(drop=True)
    work_df["distance_jump_mm"] = work_df["gripper_distance_mm"].diff().fillna(0.0).abs()

    motion_mask = (
        work_df["motor_speed"].abs().gt(motion_speed_threshold)
        | work_df["distance_jump_mm"].gt(motion_jump_threshold_mm)
    )
    if not motion_mask.any():
        raise ValueError("No significant gripper motion detected.")

    first_motion_idx = int(np.flatnonzero(motion_mask.to_numpy())[0])

    for start_idx in range(first_motion_idx + 1, len(work_df) - stable_window + 1):
        window = work_df.iloc[start_idx : start_idx + stable_window]
        speed_is_stable = window["motor_speed"].abs().max() <= stationary_speed_tolerance
        distance_is_stable = (
            window["gripper_distance_mm"].max() - window["gripper_distance_mm"].min()
            <= stationary_distance_range_mm
        )
        if speed_is_stable and distance_is_stable:
            return {
                "first_motion_idx": first_motion_idx,
                "start_idx": start_idx,
                "start_timestamp_s": float(work_df.loc[start_idx, "timestamp_s"]),
            }

    raise ValueError("Unable to locate the end of the pre-grasp state.")


def load_episode_bundle(episode_dir: Path) -> EpisodeBundle:
    arm_df, gripper_df, image_df = load_raw_episode(episode_dir)
    audit_df = build_audit_table(arm_df, gripper_df, image_df)
    metadata = {
        "image_pairing": {
            "dropped_color_count": int(image_df.attrs.get("dropped_color_count", 0)),
            "dropped_depth_count": int(image_df.attrs.get("dropped_depth_count", 0)),
        }
    }
    return EpisodeBundle(
        episode_name=episode_dir.name,
        episode_dir=episode_dir,
        arm_df=arm_df,
        gripper_df=gripper_df,
        image_df=image_df,
        audit_df=audit_df,
        working_df=audit_df.copy(),
        metadata=metadata,
    )


def apply_preprocessors(bundle: EpisodeBundle, config: ProcessConfig) -> EpisodeBundle:
    for step_name in config.preprocess_steps:
        preprocessor = PREPROCESSOR_REGISTRY[step_name]()
        bundle = preprocessor.apply(bundle, config)

    if bundle.working_df.empty:
        raise RuntimeError(f"Episode {bundle.episode_name} became empty after preprocessing.")

    return bundle


def build_export_df(frame_df: pd.DataFrame, state_columns: list[str]) -> pd.DataFrame:
    if len(frame_df) < 2:
        raise ValueError("At least two frames are required after preprocessing to build next-step actions.")

    current_state = frame_df.loc[:, state_columns].copy().reset_index(drop=True)
    future_state = current_state.shift(-1)

    export_df = frame_df.iloc[:-1].copy().reset_index(drop=True)
    export_df["observation.state"] = current_state.iloc[:-1].to_numpy(dtype=np.float32).tolist()
    export_df["action"] = future_state.iloc[:-1].to_numpy(dtype=np.float32).tolist()
    return export_df


def get_image_hw(image_path: str) -> tuple[int, int, int]:
    with Image.open(image_path) as image:
        width, height = image.size
    return height, width, 3


def build_features(config: ProcessConfig, first_color_path: str) -> dict[str, Any]:
    image_h, image_w, image_c = get_image_hw(first_color_path)
    return {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(config.state_names),),
            "names": config.state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(config.state_names),),
            "names": config.state_names,
        },
        CAMERA_KEY: {
            "dtype": config.visual_dtype,
            "shape": (image_h, image_w, image_c),
            "names": ["height", "width", "channels"],
        },
    }


def create_dataset(config: ProcessConfig, first_color_path: str) -> LeRobotDataset:
    features = build_features(config, first_color_path)
    return LeRobotDataset.create(
        repo_id=str(config.output_dir),
        fps=config.dataset_fps,
        features=features,
        root=config.output_dir,
        robot_type=config.robot_type,
        use_videos=config.use_videos,
        vcodec=config.video_codec,
    )


def add_episode_to_dataset(dataset: LeRobotDataset, export_df: pd.DataFrame, task: str) -> None:
    for record in export_df.to_dict(orient="records"):
        with Image.open(record["color_path"]) as image:
            rgb = np.asarray(image)

        frame = {
            "observation.state": np.asarray(record["observation.state"], dtype=np.float32),
            "action": np.asarray(record["action"], dtype=np.float32),
            CAMERA_KEY: rgb,
            "task": task,
        }
        dataset.add_frame(frame)

    dataset.save_episode()


def write_processing_summary(
    output_dir: Path,
    config: ProcessConfig,
    summaries: list[EpisodeSummary],
) -> None:
    payload = {
        "raw_dir": str(config.raw_dir),
        "output_dir": str(config.output_dir),
        "state_mode": config.state_mode,
        "media_mode": config.media_mode,
        "task": config.task,
        "raw_fps": config.raw_fps,
        "dataset_fps": config.dataset_fps,
        "downsample_factor": config.downsample_factor,
        "preprocess_steps": config.preprocess_steps,
        "episodes": [summary.to_dict() for summary in summaries],
    }
    summary_path = output_dir / "processing_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def process_dataset(config: ProcessConfig) -> list[EpisodeSummary]:
    episode_dirs = list_episode_dirs(config.raw_dir, config.episodes)
    prepare_output_root(config.output_dir)

    dataset: LeRobotDataset | None = None
    summaries: list[EpisodeSummary] = []

    try:
        for episode_dir in episode_dirs:
            bundle = load_episode_bundle(episode_dir)
            bundle = apply_preprocessors(bundle, config)
            export_df = build_export_df(bundle.working_df, config.state_columns)

            if dataset is None:
                dataset = create_dataset(config, export_df.loc[0, "color_path"])

            add_episode_to_dataset(dataset, export_df, config.task)

            summary = EpisodeSummary(
                episode_name=bundle.episode_name,
                rows_aligned=len(bundle.audit_df),
                rows_after_preprocess=len(bundle.working_df),
                rows_exported=len(export_df),
                detected_start_timestamp_s=bundle.metadata.get("detected_start_timestamp_s"),
                image_pairing=bundle.metadata.get("image_pairing", {}),
                preprocess_trace=bundle.metadata.get("preprocess_trace", []),
            )
            summaries.append(summary)
            print(
                f"[processed] episode={summary.episode_name} "
                f"aligned={summary.rows_aligned} "
                f"after_preprocess={summary.rows_after_preprocess} "
                f"exported={summary.rows_exported} "
                f"start_ts={summary.detected_start_timestamp_s} "
                f"image_pairing={summary.image_pairing}"
            )

        if dataset is None:
            raise RuntimeError("No dataset was created.")

        dataset.finalize()
        write_processing_summary(config.output_dir, config, summaries)
        return summaries
    except Exception:
        if config.output_dir.exists():
            shutil.rmtree(config.output_dir)
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Process UR7e + Pika raw episodes into a LeRobot dataset with configurable "
            "state space, media mode, and preprocessing pipeline."
        )
    )
    parser.add_argument("--raw-dir", required=True, type=Path, help="Directory containing all raw episode folders.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Destination directory for the LeRobot dataset.")
    parser.add_argument(
        "--state-mode",
        required=True,
        choices=sorted(STATE_SPECS),
        help="Choose whether observation/action state is exported as joint+gripper or tcp+gripper.",
    )
    parser.add_argument(
        "--media-mode",
        required=True,
        choices=["image", "video"],
        help="Choose image mode (images embedded in parquet) or video mode (mp4 files under videos/).",
    )
    parser.add_argument(
        "--preprocess",
        default="[delete_ori, downsample]",
        help="Preprocessing pipeline, for example: [delete_ori, downsample] or [].",
    )
    parser.add_argument("--task", default=DEFAULT_TASK, help="Task string written into the dataset.")
    parser.add_argument("--raw-fps", type=int, default=30, help="Raw capture FPS before preprocessing.")
    parser.add_argument(
        "--downsample-factor",
        type=int,
        default=3,
        help="Keep one frame every N frames when the downsample step is enabled.",
    )
    parser.add_argument("--video-codec", default="h264", help="Codec used when media-mode=video.")
    parser.add_argument(
        "--episodes",
        nargs="*",
        help="Optional list of episode directory names to process. Defaults to all episodes under raw-dir.",
    )
    return parser


def parse_args() -> ProcessConfig:
    parser = build_arg_parser()
    args = parser.parse_args()
    preprocess_steps = parse_preprocess_steps(args.preprocess)
    return ProcessConfig(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        state_mode=args.state_mode,
        media_mode=args.media_mode,
        preprocess_steps=preprocess_steps,
        task=args.task,
        raw_fps=args.raw_fps,
        downsample_factor=args.downsample_factor,
        video_codec=args.video_codec,
        episodes=args.episodes,
    )


def main() -> None:
    config = parse_args()
    print("Configuration:")
    print(f"  raw_dir={config.raw_dir}")
    print(f"  output_dir={config.output_dir}")
    print(f"  state_mode={config.state_mode}")
    print(f"  media_mode={config.media_mode}")
    print(f"  preprocess_steps={config.preprocess_steps}")
    print(f"  dataset_fps={config.dataset_fps}")

    summaries = process_dataset(config)
    total_frames = sum(summary.rows_exported for summary in summaries)
    print("\nDone.")
    print(f"  episodes={len(summaries)}")
    print(f"  exported_frames={total_frames}")
    print(f"  dataset_root={config.output_dir}")


if __name__ == "__main__":
    main()
