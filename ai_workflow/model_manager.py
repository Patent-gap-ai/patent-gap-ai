
"""
Centralized model lifecycle manager for Patent Gap AI.
"""

import threading

from ai_workflow.model_loader import (
    load_model,
    select_best_model,
    LOCAL_LLM_MODELS,
)


class ModelManager:

    def __init__(self):

        # Stores reusable model handles.
        self.loaded_models = {}

        # Prevents duplicate loading of the same model.
        self.model_locks = {
            key: threading.Lock()
            for key in LOCAL_LLM_MODELS
        }

        # Protects registry operations.
        self.registry_lock = threading.RLock()

    def get_model(self, model_key=None):

        # Automatically select a model if no model is specified.
        if model_key is None:
            choice = select_best_model()
            model_key = choice["key"]

        if model_key not in LOCAL_LLM_MODELS:
            raise ValueError(
                f"Unknown model: {model_key}"
            )

        # Reuse an existing model handle.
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

            model = load_model(model_key)

            with self.registry_lock:
                self.loaded_models[model_key] = model

            return model

    def get_status(self):

        with self.registry_lock:
            return {
                "loaded_models": list(
                    self.loaded_models.keys()
                )
            }


# One shared manager for this Python process.
model_manager = ModelManager()
