"""Ask any model handle (Ollama or cloud) for JSON that matches a pydantic model.

This replaces the Backend pattern used in llm_brain/gemini.py: send the prompt with a JSON schema,
validate the reply, and on failure send it again with the error message appended (MAX attempts).
"""
from __future__ import annotations

import time
from typing import Callable, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from ai_workflow.llm_clients import inline_json_schema_refs, parse_json_reply

T = TypeVar("T", bound=BaseModel)

MAX_ATTEMPTS = 3
RETRY_DELAY_S = 1.0


class LLMJsonError(RuntimeError):
    """The model did not return usable JSON after every attempt."""


def _attempts(llm, prompt: str, schema: Type[T], json_schema: dict, system: Optional[str],
              check: Optional[Callable[[T], tuple[bool, str]]], attempts: int,
              temperature: float) -> tuple[Optional[T], str]:
    """Up to `attempts` tries with one model. Returns (result, "") or (None, last error)."""
    error = ""
    for attempt in range(1, attempts + 1):
        text = prompt
        if error:
            text += ("\n\nYour previous response failed validation with this error: " + error +
                     "\nDo not repeat the same mistake. Return only the JSON object.")
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
        try:
            reply = llm.chat(messages, format=json_schema, options={"temperature": temperature})
            result = schema.model_validate(parse_json_reply(reply))
            ok, error = check(result) if check else (True, "")
            if ok:
                return result, ""
        except (ValidationError, ValueError) as exc:   # JSONDecodeError is a ValueError
            error = f"{type(exc).__name__}: {str(exc)[:500]}"
        if attempt < attempts:
            time.sleep(RETRY_DELAY_S)
    return None, error


def ask_json(
    llm,
    prompt: str,
    schema: Type[T],
    *,
    system: Optional[str] = None,
    check: Optional[Callable[[T], tuple[bool, str]]] = None,
    attempts: int = MAX_ATTEMPTS,
    temperature: float = 0.0,
    answer_format: Optional[type] = None,
) -> T:
    """Return schema(**reply). `check(result)` may add rules the schema cannot express; it returns
    (ok, error_message), and a failed check counts as a failed attempt.

    Local first, cloud as backup: when `llm` is a FallbackModel (ai_workflow/fallback.py) and the local model
    gives no valid reply in `attempts` tries, the cloud backup (Gemini) gets the same number of tries.
    A failed call (exception) already switches to the backup inside FallbackModel. No code fallback.

    answer_format: a stricter model whose JSON schema is sent to the model instead of `schema`'s. The reply is
    still read with `schema`, so the caller can correct an answer that ignored the stricter format."""
    json_schema = inline_json_schema_refs((answer_format or schema).model_json_schema())
    result, error = _attempts(llm, prompt, schema, json_schema, system, check, attempts, temperature)
    if result is not None:
        return result
    backup_of = getattr(llm, "backup", None)
    backup = backup_of() if callable(backup_of) else None
    if backup is not None:
        print(f"[llm] {getattr(llm, 'task', '?')}: no valid {schema.__name__} from local "
              f"{getattr(llm, 'key', '?')} after {attempts} attempts ({error[:150]}); using {backup.key}", flush=True)
        result, backup_error = _attempts(backup, prompt, schema, json_schema, system, check, attempts, temperature)
        if result is not None:
            record = getattr(llm, "_on_answer", None)
            if callable(record):
                record(task=getattr(llm, "task", "?"), model=backup, fallback=True,
                       reason=f"invalid JSON from the local model: {error[:150]}")
            return result
        raise LLMJsonError(f"{schema.__name__}: no valid reply after {attempts} attempts with "
                           f"{getattr(llm, 'key', '?')} ({error}) and {attempts} with {backup.key} ({backup_error})")
    raise LLMJsonError(f"{schema.__name__}: no valid reply after {attempts} attempts ({error})")
