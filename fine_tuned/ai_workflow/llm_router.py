"""Decide which LLM does which job.

Each job ("task") has a profile in settings.LLM_TASKS. The router looks at:
  * what the model can do (capabilities in settings: tools, json, grounding)   - hard rule
  * whether a local model fits this machine right now (model_loader._check_compatibility)
  * whether a cloud model has its API key in .env
  * the preferred size and context window of the task                         - soft rule
and returns one choice. Nothing here loads a model; model_manager.get_model_for_task does that.

Order of preference
  prefer "local":  local models meeting every rule (largest first)
                   -> cloud models
                   -> local models meeting only the hard rule (largest first, marked degraded)
  prefer "cloud":  cloud models -> local (all rules) -> local (degraded)

Overrides (environment / .env)
  LLM_MODEL_<TASK>=<model key>   pin a task to one model, e.g. LLM_MODEL_CLAIM_COMPARISON=qwen2.5-14b
  LLM_ALLOW_CLOUD=false          never use cloud models

Check your machine:  python -m ai_workflow.llm_router
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

from ai_workflow.model_loader import _check_compatibility, get_system_info
from settings import CLOUD_LLM_MODELS, LLM_TASKS, LOCAL_LLM_MODELS
from src.envController import getEnvKey


class NoModelAvailable(RuntimeError):
    """No installed or configured model can do this task."""


@dataclass(frozen=True)
class ModelChoice:
    task: str
    provider: str            # "ollama" or a cloud provider such as "gemini"
    key: str                 # key in LOCAL_LLM_MODELS or CLOUD_LLM_MODELS
    degraded: bool           # True when the task's preferred size/context could not be met
    reason: str

    @property
    def is_local(self) -> bool:
        return self.provider == "ollama"


def _cloud_allowed() -> bool:
    load_dotenv()
    return os.environ.get("LLM_ALLOW_CLOUD", "true").strip().lower() not in ("0", "false", "no", "off")


def _cloud_key(cfg: dict) -> Optional[str]:
    try:
        return getEnvKey(cfg["env_key"])
    except Exception:  # noqa: BLE001 - a missing or unknown key just means "not available"
        return None


def _pinned(task: str) -> Optional[str]:
    load_dotenv()
    value = os.environ.get(f"LLM_MODEL_{task.upper()}", "").strip()
    return value or None


def candidates(task: str, info: Optional[dict] = None) -> list[ModelChoice]:
    """Every usable model for the task, best first. Empty list if none can do it."""
    if task not in LLM_TASKS:
        raise ValueError(f"Unknown LLM task '{task}'. Known tasks: {', '.join(LLM_TASKS)}")
    spec = LLM_TASKS[task]
    needs = set(spec.get("needs", ()))
    info = info or get_system_info()

    full, degraded = [], []
    for key, cfg in LOCAL_LLM_MODELS.items():
        if not needs <= set(cfg.get("capabilities", ())):
            continue
        check = _check_compatibility(cfg, info)
        if not check["compatible"]:
            continue
        big_enough = cfg["params_billion"] >= spec.get("min_params_b", 0)
        long_enough = cfg["context_length"] >= spec.get("min_context", 0)
        target = full if (big_enough and long_enough) else degraded
        target.append((cfg["params_billion"], key, check["mode"]))
    full.sort(reverse=True)
    degraded.sort(reverse=True)
    local_full = [ModelChoice(task, "ollama", k, False, f"local {k} ({mode}), meets the task profile")
                  for _, k, mode in full]
    local_degraded = [ModelChoice(task, "ollama", k, True,
                                  f"local {k} ({mode}) is below the preferred size/context for '{task}'")
                      for _, k, mode in degraded]

    cloud = []
    if _cloud_allowed():
        for key, cfg in CLOUD_LLM_MODELS.items():
            if needs <= set(cfg.get("capabilities", ())) and _cloud_key(cfg):
                cloud.append(ModelChoice(task, cfg["provider"], key, False, f"cloud {key}, API key found"))

    if spec.get("prefer") == "cloud":
        return cloud + local_full + local_degraded
    return local_full + cloud + local_degraded


def _fallback_allowed() -> bool:
    from settings import LLM_FALLBACK_TO_CLOUD

    load_dotenv()
    value = os.environ.get("LLM_FALLBACK_TO_CLOUD")
    if value is None:
        return bool(LLM_FALLBACK_TO_CLOUD)
    return value.strip().lower() not in ("0", "false", "no", "off")


def cloud_backup(task: str) -> Optional[ModelChoice]:
    """The cloud model to use when this task's LOCAL model fails, or None.

    Needs: settings.LLM_FALLBACK_TO_CLOUD (or env LLM_FALLBACK_TO_CLOUD) on, cloud models allowed
    (LLM_ALLOW_CLOUD), and a cloud model that can do the task with its API key in .env."""
    if task not in LLM_TASKS:
        raise ValueError(f"Unknown LLM task '{task}'")
    if not (_fallback_allowed() and _cloud_allowed()):
        return None
    needs = set(LLM_TASKS[task].get("needs", ()))
    for key, cfg in CLOUD_LLM_MODELS.items():
        if needs <= set(cfg.get("capabilities", ())) and _cloud_key(cfg):
            return ModelChoice(task, cfg["provider"], key, False, f"cloud backup {key}, API key found")
    return None


def choose_model(task: str, info: Optional[dict] = None) -> ModelChoice:
    """The model the given task should use on this machine, right now."""
    pinned = _pinned(task)
    if pinned:
        if pinned in LOCAL_LLM_MODELS:
            return ModelChoice(task, "ollama", pinned, False, f"pinned by LLM_MODEL_{task.upper()}")
        if pinned in CLOUD_LLM_MODELS:
            return ModelChoice(task, CLOUD_LLM_MODELS[pinned]["provider"], pinned, False,
                               f"pinned by LLM_MODEL_{task.upper()}")
        raise NoModelAvailable(f"LLM_MODEL_{task.upper()}={pinned} is not a model in settings.py")
    options = candidates(task, info)
    if not options:
        needs = ", ".join(sorted(LLM_TASKS[task].get("needs", ()))) or "nothing"
        raise NoModelAvailable(f"No model for '{task}' (needs: {needs}). Install a local model that fits, "
                               "or add an API key for a cloud model in .env.")
    return options[0]


def describe() -> list[dict]:
    """One row per task: the chosen model or the reason there is none."""
    info = get_system_info()
    rows = []
    for task in LLM_TASKS:
        try:
            choice = choose_model(task, info)
            rows.append({"task": task, "model": choice.key, "provider": choice.provider,
                         "degraded": choice.degraded, "reason": choice.reason})
        except NoModelAvailable as exc:
            rows.append({"task": task, "model": None, "provider": None, "degraded": None, "reason": str(exc)})
    return rows


if __name__ == "__main__":
    for row in describe():
        flag = "  (degraded)" if row["degraded"] else ""
        print(f"{row['task']:<24} -> {row['model'] or '-'}{flag}\n{'':<27} {row['reason']}")
