"""Cloud LLM clients with the same interface as model_loader.LoadedModel (the Ollama handle).

Every model handle the rest of the code receives has:
    key, tag, mode, provider
    chat(messages, format=None, options=None) -> str
    chat_message(messages, tools=None, options=None) -> {"role", "content", "tool_calls"}
So agents and tools never need to know whether a model runs in Ollama or in the cloud.

Messages use the Ollama shape that agent_builder.py already builds:
    {"role": "system" | "user" | "assistant", "content": str, "tool_calls": [...]}
    {"role": "tool", "tool_name": str, "content": str}
"""
from __future__ import annotations

import json
from typing import Any, Optional
from urllib.parse import urlparse

import requests


def inline_json_schema_refs(schema: dict) -> dict:
    """Pydantic puts nested models under $defs and points to them with $ref.
    Replace every $ref with the definition itself (Gemini and small Ollama models both cope better)."""
    defs = schema.get("$defs") or schema.get("definitions") or {}

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.split("/")[-1] in defs:
                merged = {**defs[ref.split("/")[-1]], **{k: v for k, v in node.items() if k != "$ref"}}
                return walk(merged)
            return {k: walk(v) for k, v in node.items() if k not in ("$defs", "definitions")}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


class GeminiModel:
    """Google Gemini through the google-genai SDK (pip install google-genai)."""

    provider = "gemini"
    mode = "cloud"

    def __init__(self, key: str, model_name: str, api_key: str):
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError("The 'google-genai' package is missing. Run: pip install google-genai") from exc
        self.key = key
        self.tag = model_name
        self.client = genai.Client(api_key=api_key)

    # -- message conversion -------------------------------------------------
    @staticmethod
    def _to_contents(messages: list[dict]) -> tuple[str, list]:
        """Ollama-style messages -> (system instruction, Gemini contents)."""
        from google.genai import types

        system_parts: list[str] = []
        contents: list = []
        pending_responses: list = []          # consecutive tool results go back in ONE user turn

        def flush_responses():
            if pending_responses:
                contents.append(types.Content(role="user", parts=list(pending_responses)))
                pending_responses.clear()

        for message in messages:
            role = message.get("role")
            text = message.get("content") or ""
            if role == "system":
                system_parts.append(text)
                continue
            if role == "tool":
                pending_responses.append(types.Part.from_function_response(
                    name=message.get("tool_name") or "tool", response={"result": text}))
                continue
            flush_responses()
            if role == "assistant":
                parts = [types.Part.from_text(text=text)] if text else []
                for call in message.get("tool_calls") or []:
                    fn = call.get("function", {})
                    parts.append(types.Part.from_function_call(name=fn.get("name", ""),
                                                               args=dict(fn.get("arguments") or {})))
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
            else:
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=text)]))
        flush_responses()
        return "\n\n".join(p for p in system_parts if p), contents

    @staticmethod
    def _temperature(options: Optional[dict]) -> Optional[float]:
        value = (options or {}).get("temperature")
        return float(value) if isinstance(value, (int, float)) else None

    def _config(self, system: str, options: Optional[dict], **extra):
        from google.genai import types

        return types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=self._temperature(options),
            **extra,
        )

    # -- the LoadedModel interface ------------------------------------------
    def chat(self, messages: list, format: Any = None, options: Optional[dict] = None, **_: Any) -> str:
        system, contents = self._to_contents(messages)
        extra: dict[str, Any] = {}
        if isinstance(format, dict):
            extra = {"response_mime_type": "application/json",
                     "response_json_schema": inline_json_schema_refs(format)}
        elif format == "json":
            extra = {"response_mime_type": "application/json"}
        response = self.client.models.generate_content(
            model=self.tag, contents=contents, config=self._config(system, options, **extra))
        return response.text or ""

    def chat_message(self, messages: list, tools: Optional[list] = None,
                     options: Optional[dict] = None, **_: Any) -> dict:
        from google.genai import types

        system, contents = self._to_contents(messages)
        extra: dict[str, Any] = {}
        if tools:
            declarations = [types.FunctionDeclaration(
                name=t["function"]["name"],
                description=t["function"].get("description") or "",
                parameters_json_schema=inline_json_schema_refs(t["function"].get("parameters") or
                                                               {"type": "object", "properties": {}}),
            ) for t in tools]
            extra = {"tools": [types.Tool(function_declarations=declarations)],
                     # the agent loop runs the tools itself; the SDK must not try to
                     "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True)}
        response = self.client.models.generate_content(
            model=self.tag, contents=contents, config=self._config(system, options, **extra))
        calls = [{"function": {"name": fc.name, "arguments": dict(fc.args or {})}}
                 for fc in (response.function_calls or [])]
        text = ""
        if not calls:
            try:
                text = response.text or ""
            except ValueError:            # no text part in the reply
                text = ""
        return {"role": "assistant", "content": text, "tool_calls": calls}

    # -- Gemini only: Google Search grounding ---------------------------------
    def grounded_search(self, prompt: str, options: Optional[dict] = None) -> dict:
        """Ask Gemini with the Google Search tool on. Returns
        {"text": reply text, "sources": [{"url", "title", "host"}]} where sources are the pages Google
        actually returned (the redirect links are resolved), so answers can be checked against them."""
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.tag,
            contents=prompt,
            config=self._config("", options, tools=[types.Tool(google_search=types.GoogleSearch())]),
        )
        sources: list[dict] = []
        for candidate in response.candidates or []:
            metadata = getattr(candidate, "grounding_metadata", None)
            for chunk in getattr(metadata, "grounding_chunks", None) or []:
                web = getattr(chunk, "web", None)
                if web is None or not getattr(web, "uri", None):
                    continue
                url = _resolve_redirect(web.uri)
                sources.append({"url": url, "title": getattr(web, "title", "") or "",
                                "host": (urlparse(url).hostname or "").lower().removeprefix("www.")})
        try:
            text = response.text or ""
        except ValueError:
            text = ""
        return {"text": text, "sources": sources}


def _resolve_redirect(url: str, timeout: float = 8.0) -> str:
    """Grounding links point at vertexaisearch.cloud.google.com/grounding-api-redirect/...; follow one hop."""
    if "grounding-api-redirect" not in url:
        return url
    try:
        response = requests.head(url, allow_redirects=False, timeout=timeout)
        return response.headers.get("Location") or url
    except requests.RequestException:
        return url


def load_cloud_model(key: str, cfg: dict, api_key: str):
    """Create the client for one CLOUD_LLM_MODELS entry."""
    if cfg.get("provider") == "gemini":
        return GeminiModel(key, cfg.get("model_name") or key, api_key)
    raise ValueError(f"Unknown cloud provider '{cfg.get('provider')}' for model '{key}'")


def parse_json_reply(text: str) -> Any:
    """json.loads that also accepts ```json fences and leading/trailing chatter."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.rsplit("```", 1)[0]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        for opener, closer in (("{", "}"), ("[", "]")):
            start, end = cleaned.find(opener), cleaned.rfind(closer)
            if 0 <= start < end:
                try:
                    return json.loads(cleaned[start:end + 1])
                except json.JSONDecodeError:
                    continue
        raise
