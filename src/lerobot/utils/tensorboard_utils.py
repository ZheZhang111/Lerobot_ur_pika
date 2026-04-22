#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from termcolor import colored
from torch.utils.tensorboard import SummaryWriter

from lerobot.configs.train import TrainPipelineConfig


class TensorBoardLogger:
    """A helper class to log scalars and run metadata to TensorBoard."""

    def __init__(self, cfg: TrainPipelineConfig):
        self.cfg = cfg.tensorboard
        self.log_dir = Path(self.cfg.log_dir) if self.cfg.log_dir else (cfg.output_dir / "tensorboard")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(log_dir=str(self.log_dir), flush_secs=self.cfg.flush_secs)
        self._writer.add_text(
            "run/config",
            json.dumps(cfg.to_dict(), indent=2, ensure_ascii=True, default=str),
            global_step=0,
        )

        logging.info(colored("Logs will be written to TensorBoard.", "blue", attrs=["bold"]))
        logging.info("TensorBoard log dir: %s", self.log_dir)

    def _flatten_scalars(self, data: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, int | float]]:
        for key, value in data.items():
            flat_key = f"{prefix}/{key}" if prefix else key

            if isinstance(value, dict):
                yield from self._flatten_scalars(value, flat_key)
                continue

            if isinstance(value, bool):
                yield flat_key, int(value)
                continue

            if isinstance(value, torch.Tensor):
                if value.numel() == 1:
                    yield flat_key, value.item()
                continue

            if isinstance(value, (int, float)):
                yield flat_key, value

    def log_policy(self, checkpoint_dir: Path, step: int | None = None) -> None:
        self._writer.add_text("train/checkpoint_dir", str(checkpoint_dir), global_step=step)

    def log_dict(self, d: dict[str, Any], step: int, mode: str = "train") -> None:
        if mode not in {"train", "eval"}:
            raise ValueError(mode)

        for key, value in self._flatten_scalars(d):
            self._writer.add_scalar(f"{mode}/{key}", value, global_step=step)

    def log_video(self, video_path: str, step: int, mode: str = "train") -> None:
        if mode not in {"train", "eval"}:
            raise ValueError(mode)

        self._writer.add_text(f"{mode}/video_path", video_path, global_step=step)

    def close(self) -> None:
        self._writer.flush()
        self._writer.close()
