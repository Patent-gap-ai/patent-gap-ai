"""Local model first, Gemini when the local call fails.

Every LLM call in the project goes through model_manager.get_model_for_task(task). When the router picks a
LOCAL model, the manager returns a FallbackModel around it:

  call the local model (Ollama)
    -> it worked:  done
    -> it raised (Ollama down, timeout, model crash, ...):
         a cloud model for this task is available (settings.LLM_FALLBACK_TO_CLOUD, LLM_ALLOW_CLOUD, an API key)
           -> the SAME call is sent to the cloud model (Gemini); its answer (or its error) is the result
         no cloud model -> the local error is raised

ask_json (llm_json.py) also uses the backup when the local model returns invalid JSON on every attempt.

There is NO code fallback: when both models fail, the error goes to the caller, which reports it.
Which model answered each task is recorded in model_manager (get_status()["task_choices"]).
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Optional


class FallbackModel:
    """Same interface as LoadedModel / GeminiModel (chat, chat_message, key, tag, provider, mode)."""

    def __init__(self, primary: Any, task: str, backup_loader: Callable[[], Optional[Any]],
                 on_answer: Optional[Callable[..., None]] = None, log: Callable[[str], None] = print):
        self.primary = primary
        self.task = task
        self._backup_loader = backup_loader
        self._backup: Any = None
        self._backup_checked = False
        self._lock = threading.Lock()
        self._on_answer = on_answer or (lambda **_: None)
        self._log = log

    # -- the same attributes as the wrapped model ----------------------------------
    @property
    def key(self) -> str:
        return self.primary.key

    @property
    def tag(self) -> str:
        return getattr(self.primary, "tag", self.primary.key)

    @property
    def provider(self) -> str:
        return getattr(self.primary, "provider", "ollama")

    @property
    def mode(self) -> str:
        return getattr(self.primary, "mode", "")

    def __getattr__(self, name: str) -> Any:          # anything else: the local model's attribute
        return getattr(self.primary, name)

    # -- the backup ------------------------------------------------------------------
    def backup(self) -> Optional[Any]:
        """The cloud model to use when the local one fails, or None (no key, cloud turned off, ...)."""
        with self._lock:
            if not self._backup_checked:
                self._backup_checked = True
                try:
                    self._backup = self._backup_loader()
                except Exception as exc:  # noqa: BLE001 - no backup is a normal situation
                    self._log(f"[llm] {self.task}: no cloud backup ({type(exc).__name__}: {exc})")
                    self._backup = None
            return self._backup

    def _run(self, method: str, *args: Any, **kwargs: Any) -> Any:
        try:
            result = getattr(self.primary, method)(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - decided below: backup or raise
            backup = self.backup()
            if backup is None:
                raise
            reason = f"{type(exc).__name__}: {str(exc)[:200]}"
            self._log(f"[llm] {self.task}: local {self.primary.key} failed ({reason}); using {backup.key}")
            result = getattr(backup, method)(*args, **kwargs)      # its error, if any, goes to the caller
            self._on_answer(task=self.task, model=backup, fallback=True, reason=reason)
            return result
        self._on_answer(task=self.task, model=self.primary, fallback=False, reason="")
        return result

    def chat(self, messages: list, **kwargs: Any) -> str:
        return self._run("chat", messages, **kwargs)

    def chat_message(self, messages: list, tools: Optional[list] = None, **kwargs: Any) -> dict:
        return self._run("chat_message", messages, tools=tools, **kwargs)

    def grounded_search(self, prompt: str, **kwargs: Any) -> dict:
        """Web search is a cloud-only ability: the local model never has it, so use the backup directly."""
        if hasattr(type(self.primary), "grounded_search"):
            return self._run("grounded_search", prompt, **kwargs)
        backup = self.backup()
        if backup is None or not hasattr(backup, "grounded_search"):
            raise RuntimeError(f"{self.task}: grounded web search needs a cloud model (add GEMINI_API_KEY)")
        result = backup.grounded_search(prompt, **kwargs)
        self._on_answer(task=self.task, model=backup, fallback=True, reason="local model cannot search the web")
        return result
