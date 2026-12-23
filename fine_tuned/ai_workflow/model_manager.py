"""
Centralized model lifecycle manager for Patent Gap AI.

get_model(model_key)        -> a local Ollama model (auto-selected when model_key is None)
get_model_for_task(task)    -> whatever model the router chooses for the task (local or cloud)
Handles are cached, so each model is loaded once per process.
"""

import threading

from ai_workflow.model_loader import (
    load_model,
    select_best_model,
    LOCAL_LLM_MODELS,
)
from settings import CLOUD_LLM_MODELS


class ModelManager:

    def __init__(self):

        # Stores reusable model handles.
        self.loaded_models = {}

        # Prevents duplicate loading of the same model.
        self.model_locks = {
            key: threading.Lock()
            for key in list(LOCAL_LLM_MODELS) + list(CLOUD_LLM_MODELS)
        }

        # Protects registry operations.
        self.registry_lock = threading.RLock()

        # Last router decision per task (shown in the analysis result and logs).
        self.task_choices = {}

        # Which model actually answered each task, and how often the cloud backup was used.
        self.answers = {}

    def _cached(self, model_key, loader):
        with self.registry_lock:
            if model_key in self.loaded_models:
                return self.loaded_models[model_key]
        # Only one thread can initialize this model.
        with self.model_locks[model_key]:
            # Check again after acquiring the lock.
            with self.registry_lock:
                if model_key in self.loaded_models:
                    return self.loaded_models[model_key]
            print(f"Initializing model: {model_key}")
            model = loader()
            with self.registry_lock:
                self.loaded_models[model_key] = model
            return model

    def get_model(self, model_key=None):
        """A local Ollama model. With no key, the largest model that fits this machine."""

        # Automatically select a model if no model is specified.
        if model_key is None:
            choice = select_best_model()
            model_key = choice["key"]

        if model_key not in LOCAL_LLM_MODELS:
            raise ValueError(
                f"Unknown model: {model_key}"
            )

        return self._cached(model_key, lambda: load_model(model_key))

    def get_cloud_model(self, model_key):
        from ai_workflow.llm_clients import load_cloud_model
        from src.envController import getEnvKey

        cfg = CLOUD_LLM_MODELS[model_key]
        api_key = getEnvKey(cfg["env_key"])
        if not api_key:
            raise RuntimeError(f"No API key for {model_key} (set it in .env)")
        return self._cached(model_key, lambda: load_cloud_model(model_key, cfg, api_key))

    def get_model_for_task(self, task):
        """Let the router pick the model for this task, then load (or reuse) it.

        A LOCAL choice comes wrapped in a FallbackModel: when a call to it fails, the same call goes to the
        task's cloud backup (Gemini), if there is one (ai_workflow/fallback.py). No code fallback."""
        from ai_workflow.fallback import FallbackModel
        from ai_workflow.llm_router import choose_model

        choice = choose_model(task)
        with self.registry_lock:
            self.task_choices[task] = choice
        if not choice.is_local:
            return self.get_cloud_model(choice.key)
        return FallbackModel(self.get_model(choice.key), task,
                             backup_loader=lambda: self._backup_for(task),
                             on_answer=self._record_answer)

    def _backup_for(self, task):
        from ai_workflow.llm_router import cloud_backup

        choice = cloud_backup(task)
        return self.get_cloud_model(choice.key) if choice else None

    def _record_answer(self, task, model, fallback, reason):
        """Remember which model answered each task, and every switch to the cloud backup."""
        with self.registry_lock:
            entry = self.answers.setdefault(task, {"answered_by": {}, "fallbacks": 0, "last_fallback_reason": ""})
            name = getattr(model, "key", "?")
            entry["answered_by"][name] = entry["answered_by"].get(name, 0) + 1
            if fallback:
                entry["fallbacks"] += 1
                entry["last_fallback_reason"] = reason

    def get_status(self):

        with self.registry_lock:
            return {
                "loaded_models": list(
                    self.loaded_models.keys()
                ),
                "task_choices": {
                    task: {"model": c.key, "provider": c.provider, "degraded": c.degraded,
                           # which models really answered (the cloud backup shows up here when it was used)
                           **({"answered_by": dict(self.answers[task]["answered_by"]),
                               "fallbacks_to_cloud": self.answers[task]["fallbacks"],
                               "last_fallback_reason": self.answers[task]["last_fallback_reason"]}
                              if task in self.answers else {})}
                    for task, c in self.task_choices.items()
                },
            }


# One shared manager for this Python process.
model_manager = ModelManager()
