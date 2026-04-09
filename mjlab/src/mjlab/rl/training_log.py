"""Per-iteration training metrics file (JSON Lines) alongside tensorboard/wandb."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

import torch

TRAINING_LOG_JSONL = "training_log.jsonl"


def _episode_means(ep_snap: list, device: torch.device) -> dict[str, float]:
  if not ep_snap:
    return {}
  out: dict[str, float] = {}
  for key in ep_snap[0]:
    infotensor = torch.tensor([], device=device)
    for ep_info in ep_snap:
      if key not in ep_info:
        continue
      v = ep_info[key]
      if not isinstance(v, torch.Tensor):
        v = torch.tensor([v], device=device)
      else:
        v = v.to(device)
      if v.dim() == 0:
        v = v.unsqueeze(0)
      infotensor = torch.cat((infotensor, v))
    if infotensor.numel() == 0:
      continue
    safe = key.replace("/", "_")
    out[f"episode_{safe}"] = float(torch.mean(infotensor).item())
  return out


def _json_float(x: float) -> float | None:
  if isinstance(x, float) and math.isnan(x):
    return None
  return float(x)


def _scalar_to_float(v: Any) -> float:
  if isinstance(v, torch.Tensor):
    return float(v.detach().cpu().item())
  return float(v)


def append_training_iteration_jsonl(
  *,
  log_dir: str | Path,
  logger: Any,
  train_cfg: dict,
  it: int,
  total_it: int,
  start_it: int,
  collect_time: float,
  learn_time: float,
  loss_dict: dict[str, Any],
  learning_rate: float,
  action_std: torch.Tensor,
  ep_snap: list,
) -> None:
  """Append one record per learning iteration (rank-0 only; caller checks)."""
  log_dir_path = Path(log_dir)
  log_dir_path.mkdir(parents=True, exist_ok=True)
  path = log_dir_path / TRAINING_LOG_JSONL

  collection_size = train_cfg["num_steps_per_env"] * logger.num_envs * logger.gpu_world_size
  iteration_time = collect_time + learn_time
  denom = collect_time + learn_time
  fps = int(collection_size / denom) if denom > 1e-9 else 0

  row: dict[str, Any] = {
    "iteration": it,
    "start_iteration": start_it,
    "total_iteration_end": total_it,
    "total_timesteps": int(logger.tot_timesteps),
    "total_time_s": _json_float(logger.tot_time),
    "collection_time_s": _json_float(collect_time),
    "learn_time_s": _json_float(learn_time),
    "iteration_time_s": _json_float(iteration_time),
    "fps": fps,
    "learning_rate": _json_float(learning_rate),
    "policy_mean_std": _json_float(action_std.mean().item()),
  }

  for k, v in loss_dict.items():
    row[f"loss_{k}"] = _json_float(_scalar_to_float(v))

  row.update(_episode_means(ep_snap, logger.device))

  if len(logger.rewbuffer) > 0:
    row["mean_reward"] = _json_float(statistics.mean(logger.rewbuffer))
    row["mean_episode_length"] = _json_float(statistics.mean(logger.lenbuffer))
  else:
    row["mean_reward"] = None
    row["mean_episode_length"] = None

  with path.open("a", encoding="utf-8") as f:
    f.write(json.dumps(row, ensure_ascii=False) + "\n")
