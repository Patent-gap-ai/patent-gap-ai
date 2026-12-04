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


def ask_json(
    llm,
    prompt: str,
    schema: Type[T],
    *,
    system: Optional[str] = None,
    check: Optional[Callable[[T], tuple[bool, str]]] = None,
    attempts: int = MAX_ATTEMPTS,
    temperature: float = 0.0,
) -> T:
    """Return schema(**reply). `check(result)` may add rules the schema cannot express; it returns
    (ok, error_message), and a failed check counts as a failed attempt."""
    json_schema = inline_json_schema_refs(schema.model_json_schema())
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
                return result
        except (ValidationError, ValueError) as exc:   # JSONDecodeError is a ValueError
            error = f"{type(exc).__name__}: {str(exc)[:500]}"
        if attempt < attempts:
            time.sleep(RETRY_DELAY_S)
    raise LLMJsonError(f"{schema.__name__}: no valid reply after {attempts} attempts ({error})")
