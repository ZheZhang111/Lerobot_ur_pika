#!/usr/bin/env python3
"""Generate missing legacy meta/episodes_stats.jsonl for v2 datasets.

This utility is intended for legacy LeRobot v2 datasets that have:
  - meta/episodes.jsonl
  - data/chunk-xxx/episode_xxxxxx.parquet
but are missing:
  - meta/episodes_stats.jsonl

The generated file matches the structure expected by
`convert_dataset_v21_to_v30.py`:
  {"episode_index": int, "stats": {feature_name: {...}}}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

DEFAULT_QUANTILES = [0.01, 0.10, 0.50, 0.90, 0.99]
QUANTILE_KEYS = ["q01", "q10", "q50", "q90", "q99"]


def _to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _stats_for_array(arr: np.ndarray) -> dict:
    arr = np.asarray(arr, dtype=np.float64)
    n = int(arr.shape[0])
    if arr.ndim == 1:
        stats = {
            "min": [float(arr.min())],
            "max": [float(arr.max())],
            "mean": [float(arr.mean())],
            "std": [float(arr.std())],
            "count": [n],
        }
        qvals = np.quantile(arr, DEFAULT_QUANTILES)
        for key, q in zip(QUANTILE_KEYS, qvals, strict=True):
            stats[key] = [float(q)]
        return stats

    flat = arr.reshape(n, -1)
    shape = arr.shape[1:]

    def _reshape(v):
        return np.asarray(v).reshape(shape)

    stats = {
        "min": _reshape(flat.min(axis=0)),
        "max": _reshape(flat.max(axis=0)),
        "mean": _reshape(flat.mean(axis=0)),
        "std": _reshape(flat.std(axis=0)),
        "count": np.array([n], dtype=np.int64),
    }
    qvals = np.quantile(flat, DEFAULT_QUANTILES, axis=0)
    for i, key in enumerate(QUANTILE_KEYS):
        stats[key] = _reshape(qvals[i])
    return {k: _to_jsonable(v) for k, v in stats.items()}


def _stats_for_video(video_path: Path, max_frames: int = 32) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        zeros = np.zeros((3, 1, 1), dtype=np.float64)
        return {
            "min": zeros.tolist(),
            "max": zeros.tolist(),
            "mean": zeros.tolist(),
            "std": zeros.tolist(),
            "count": [1],
            "q01": zeros.tolist(),
            "q10": zeros.tolist(),
            "q50": zeros.tolist(),
            "q90": zeros.tolist(),
            "q99": zeros.tolist(),
        }

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_count = max(frame_count, 1)
    sample_indices = np.linspace(0, frame_count - 1, min(max_frames, frame_count), dtype=int)
    sample_set = set(int(i) for i in sample_indices)

    frames = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in sample_set:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
            frames.append(frame)
        i += 1
        if i > int(sample_indices[-1]):
            break
    cap.release()

    if not frames:
        zeros = np.zeros((3, 1, 1), dtype=np.float64)
        return {
            "min": zeros.tolist(),
            "max": zeros.tolist(),
            "mean": zeros.tolist(),
            "std": zeros.tolist(),
            "count": [1],
            "q01": zeros.tolist(),
            "q10": zeros.tolist(),
            "q50": zeros.tolist(),
            "q90": zeros.tolist(),
            "q99": zeros.tolist(),
        }

    # N,H,W,3 -> N,3,H,W -> 3,(N*H*W)
    x = np.stack(frames, axis=0).transpose(0, 3, 1, 2)
    ch = x.transpose(1, 0, 2, 3).reshape(3, -1)

    def _channel_stat(fn):
        return fn(ch, axis=1).reshape(3, 1, 1)

    stats = {
        "min": _channel_stat(np.min),
        "max": _channel_stat(np.max),
        "mean": _channel_stat(np.mean),
        "std": _channel_stat(np.std),
        "count": np.array([len(frames)], dtype=np.int64),
    }
    qvals = np.quantile(ch, DEFAULT_QUANTILES, axis=1)  # (5, 3)
    for qi, key in enumerate(QUANTILE_KEYS):
        stats[key] = qvals[qi].reshape(3, 1, 1)
    return {k: _to_jsonable(v) for k, v in stats.items()}


def _find_episode_video(root: Path, video_key: str, episode_index: int) -> Path | None:
    pattern = f"videos/*/{video_key}/episode_{episode_index:06d}.mp4"
    matches = sorted(root.glob(pattern))
    return matches[0] if matches else None


def generate_episodes_stats(root: Path) -> Path:
    info_path = root / "meta" / "info.json"
    episodes_path = root / "meta" / "episodes.jsonl"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing file: {info_path}")
    if not episodes_path.exists():
        raise FileNotFoundError(f"Missing file: {episodes_path}")

    info = json.load(open(info_path, encoding="utf-8"))
    features = info["features"]

    episodes = []
    with open(episodes_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                episodes.append(json.loads(line))

    output_path = root / "meta" / "episodes_stats.jsonl"
    with open(output_path, "w", encoding="utf-8") as out:
        for i, ep in enumerate(episodes, start=1):
            episode_index = int(ep["episode_index"])
            ep_parquet = root / f"data/chunk-{episode_index // 1000:03d}/episode_{episode_index:06d}.parquet"
            if not ep_parquet.exists():
                raise FileNotFoundError(f"Missing episode parquet: {ep_parquet}")
            df = pd.read_parquet(ep_parquet)

            episode_stats: dict[str, dict] = {}
            for key, meta in features.items():
                dtype = meta["dtype"]
                if dtype == "video":
                    vp = _find_episode_video(root, key, episode_index)
                    if vp is not None:
                        episode_stats[key] = _stats_for_video(vp)
                    continue

                if key not in df.columns:
                    continue
                values = df[key].tolist()
                if not values:
                    continue
                first = values[0]
                if isinstance(first, (list, tuple, np.ndarray)):
                    arr = np.stack([np.asarray(v, dtype=np.float64) for v in values], axis=0)
                else:
                    arr = np.asarray(values, dtype=np.float64)
                episode_stats[key] = _stats_for_array(arr)

            out.write(json.dumps({"episode_index": episode_index, "stats": episode_stats}, ensure_ascii=False))
            out.write("\n")
            if i % 25 == 0 or i == len(episodes):
                print(f"processed {i}/{len(episodes)} episodes", flush=True)

    return output_path


def parse_args():
    parser = argparse.ArgumentParser(description="Generate missing legacy episodes_stats.jsonl.")
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Legacy dataset root (contains meta/, data/, videos/).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output = generate_episodes_stats(args.root)
    print(f"wrote: {output}")


if __name__ == "__main__":
    main()
