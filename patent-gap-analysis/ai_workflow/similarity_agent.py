"""Model-driven similarity analysis (POST /api/similarity-analysis-live/<case_id>).

Same pattern as the fetch-by-id agent (agent_builder.PatentAgent):
  * the orchestrator model (chosen by the router for the "orchestrator" task) decides which MCP tool to
    call next and with which arguments (which bucket, which candidates, extra keywords, fast/thorough);
  * inside each tool, the router picks the LLM for that job (claim_extraction, claim_comparison, web_search);
  * the code checks progress after the model stops and makes any required call the model skipped, so a
    small model cannot end the analysis half done;
  * saving and status flags are done by the code, never by the model.

Phases, inside ONE MCP session (the server keeps the search results in memory between calls):
  PATENT   prepare -> per bucket: search_similar_patents -> compare_candidates  -> (code) save_infringements
  PRODUCT  per bucket: search_products -> compare_products                       -> (code) save_infringements
Backend ran patents and products in two threads; with one local model they would only queue, so the
phases run one after the other.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from ai_workflow.agent_builder import PatentAgent
from ai_workflow.static_prompts import (
    SIMILARITY_AGENT_SYSTEM_PROMPT,
    SIMILARITY_AGENT_USER_PROMPT,
    SIMILARITY_PRODUCT_PHASE_PROMPT,
)
from settings import SIMILARITY

BUCKET_ORDER = ("asserted", "independent", "core", "pivotal")
MODEL_TOOLS = {
    "patent": {"prepare_case_for_analysis", "search_similar_patents", "compare_candidates", "get_analysis_progress"},
    "product": {"search_products", "compare_products", "get_analysis_progress"},
}
SEARCH_TOOL = {"patent": "search_similar_patents", "product": "search_products"}
COMPARE_TOOL = {"patent": "compare_candidates", "product": "compare_products"}
IDS_ARG = {"patent": "candidate_ids", "product": "product_ids"}
MAX_TOOL_TEXT_FOR_MODEL = 4000
MAX_SEARCH_ATTEMPTS = 2           # per bucket, counting failures (network errors) too


def _elapsed(start: float) -> str:
    seconds = time.time() - start
    return f"{int(seconds // 3600)}h {int(seconds % 3600 // 60)}m {round(seconds % 60, 2)}s"


class SimilarityAgent(PatentAgent):
    """Reuses PatentAgent's MCP helpers (_tool_text, _ollama_tools, _clean_arguments, _call_tool, _json_object)."""

    server_module = "src.mcp_tools.similarity_server"     # tests point this at a server with fakes

    def __init__(self, model: Any, log: Callable[[str], None] = print, flags: Any = None):
        super().__init__(model, log)
        self.flags = flags                  # module with update_infringement_analysis_flags (tests pass a fake)
        self.model_failed = False

    # -- status flags (Backend update_infringement_analysis_flags) ----------------
    def _flag(self, case_id: str, category: str, update_type: str, **kwargs) -> None:
        if self.flags is None:
            from src.structures import cases as case_lib
            self.flags = case_lib
        try:
            self.flags.update_infringement_analysis_flags(case_id=case_id, category=category,
                                                          update_type=update_type, **kwargs)
        except Exception as exc:  # noqa: BLE001 - a status write must not stop the analysis
            self.log(f"  could not update {category} flags: {exc}")

    # -- one tool call, by the model or by the code ------------------------------
    async def _call(self, ctx: dict, phase: str, name: str, args: dict, by: str) -> tuple[str, dict]:
        args = {**args, "case_id": ctx["case_id"]}                 # the model never chooses the case
        if name in (SEARCH_TOOL[phase], COMPARE_TOOL[phase]):
            bucket = str(args.get("bucket", "")).strip().lower()
            key = (phase, bucket, "search" if name == SEARCH_TOOL[phase] else "compare")
            ctx["attempts"][key] = ctx["attempts"].get(key, 0) + 1
        if by == "model" and name not in MODEL_TOOLS[phase]:
            text = json.dumps({"success": False, "error": f"Tool {name} is not available in the {phase} phase. "
                               f"Available: {', '.join(sorted(MODEL_TOOLS[phase]))}"})
        else:
            text = await self._call_tool(ctx["session"], ctx["schemas"], name, args)
        data = self._json_object(text) or {}
        if name == "prepare_case_for_analysis" and data.get("success"):
            ctx["buckets"] = [b for b in BUCKET_ORDER if (data.get("claims_per_bucket") or {}).get(b)]
            ctx["prepared"] = data
        if name == "search_products" and "ProductSearchUnavailable" in str(data.get("error", "")):
            ctx["products_unavailable"] = data["error"].split(":", 1)[-1].strip()
        ctx["trace"].append({"step": ctx["step"], "phase": phase, "by": by, "tool": name,
                             "arguments": args, "result": text[:2000],
                             "error": text.startswith("ERROR:") or data.get("success") is False})
        self.log(f"  [{phase}] step {ctx['step']}: {by} called {name}"
                 + (f" ({args.get('bucket')})" if args.get("bucket") else ""))
        return text, data

    async def _progress(self, ctx: dict) -> dict:
        text = await self._call_tool(ctx["session"], ctx["schemas"], "get_analysis_progress",
                                     {"case_id": ctx["case_id"]})
        return self._json_object(text) or {}

    async def _next_required(self, ctx: dict, phase: str) -> Optional[tuple[str, dict]]:
        """The call the analysis still needs, or None when this phase is complete."""
        if not ctx.get("prepared"):
            if ctx["attempts"].get(("patent", "", "prepare"), 0) >= 2:
                return None
            ctx["attempts"][("patent", "", "prepare")] = ctx["attempts"].get(("patent", "", "prepare"), 0) + 1
            return "prepare_case_for_analysis", {}
        if phase == "product" and ctx.get("products_unavailable"):
            return None
        progress = (await self._progress(ctx)).get(phase) or {}
        minimum = SIMILARITY["min_compare_per_bucket"]
        for bucket in ctx["buckets"]:
            done = progress.get(bucket) or {}
            if not done.get("searches"):
                if ctx["attempts"].get((phase, bucket, "search"), 0) < MAX_SEARCH_ATTEMPTS:
                    return SEARCH_TOOL[phase], {"bucket": bucket}
                continue
            waiting = done.get("not_compared") or []
            short = min(minimum, done.get("candidates", 0)) - done.get("compared", 0)
            if waiting and short > 0 and ctx["attempts"].get((phase, bucket, "compare"), 0) < minimum + 2:
                return COMPARE_TOOL[phase], {"bucket": bucket, IDS_ARG[phase]: waiting[:short]}
        return None

    # -- one phase of the tool loop ----------------------------------------------
    async def _run_phase(self, ctx: dict, phase: str) -> dict:
        tools = self._ollama_tools([t for t in ctx["listed"] if t.name in MODEL_TOOLS[phase]])
        final_text, capped, forced_calls = "", True, 0
        for _ in range(SIMILARITY["max_tool_steps"]):
            ctx["step"] += 1
            message = {"role": "assistant", "content": "", "tool_calls": []}
            if not self.model_failed:
                try:
                    message = await asyncio.to_thread(self.model.chat_message, ctx["messages"], tools=tools,
                                                      options={"temperature": 0})
                except Exception as exc:  # noqa: BLE001 - the code can finish the analysis on its own
                    self.model_failed = True
                    ctx["model_error"] = f"{type(exc).__name__}: {exc}"
                    self.log(f"  orchestrator model failed ({ctx['model_error']}); the code continues alone")
            calls = message.get("tool_calls") or []
            by = "model"
            if not calls:
                required = await self._next_required(ctx, phase)
                if required is None:
                    final_text = (message.get("content") or "").strip()
                    capped = False
                    break
                by = "code"
                forced_calls += 1
                calls = [{"function": {"name": required[0], "arguments": required[1]}}]
                message = {"role": "assistant", "content": "", "tool_calls": calls}
            ctx["messages"].append(message)
            for call in calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                args = self._clean_arguments(fn.get("arguments", {}), ctx["schemas"].get(name))
                text, _data = await self._call(ctx, phase, name, args, by)
                ctx["messages"].append({"role": "tool", "tool_name": name,
                                        "content": text[:MAX_TOOL_TEXT_FOR_MODEL]})
        return {"summary": final_text, "step_cap_reached": capped, "calls_made_by_code": forced_calls}

    async def _save(self, ctx: dict, category: str) -> dict:
        ctx["step"] += 1
        _text, data = await self._call(ctx, category, "save_infringements",
                                       {"category": category}, by="code")
        return data

    # -- the whole run ---------------------------------------------------------------
    async def run(self, case_id: str, user_id: str, overrides: Optional[dict] = None) -> dict:
        project_root = Path(__file__).resolve().parents[1]
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", self.server_module],
            cwd=str(project_root),
            env={**os.environ, "PATENT_GAP_USER_ID": str(user_id),
                 "PATENT_GAP_ANALYSIS_OVERRIDES": json.dumps(overrides or {}, default=str)},
        )
        result: dict[str, Any] = {"case_id": case_id, "orchestrator_model": getattr(self.model, "key", "?")}
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                listed = (await session.list_tools()).tools
                ctx: dict[str, Any] = {
                    "case_id": case_id, "session": session, "listed": listed,
                    "schemas": {t.name: t.inputSchema for t in listed}, "buckets": [], "prepared": None,
                    "attempts": {}, "trace": [], "step": 0,
                    "messages": [{"role": "system", "content": SIMILARITY_AGENT_SYSTEM_PROMPT},
                                 {"role": "user", "content": SIMILARITY_AGENT_USER_PROMPT.format(case_id=case_id)}],
                }

                # ---- PATENT phase ----
                start = time.time()
                self._flag(case_id, "patent", "started")
                result["patent"] = await self._run_phase(ctx, "patent")
                if not ctx.get("prepared"):
                    error = "the case could not be prepared (no claims found)"
                    self._flag(case_id, "patent", "error", error_message=error, time_taken=_elapsed(start))
                    self._flag(case_id, "product", "error", error_message=error)
                    result.update(status="FAILURE", error=error, trace=ctx["trace"])
                    return result
                result["prepared"] = ctx["prepared"]
                result["patent"]["saved"] = await self._save(ctx, "patent")
                self._flag(case_id, "patent", "completed", time_taken=_elapsed(start))

                # ---- PRODUCT phase ----
                start = time.time()
                if not SIMILARITY["run_products"]:
                    result["product"] = {"skipped": "run_products is False in settings.SIMILARITY"}
                else:
                    self._flag(case_id, "product", "started")
                    ctx["messages"].append({"role": "user", "content": SIMILARITY_PRODUCT_PHASE_PROMPT.format(
                        case_id=case_id, buckets=", ".join(ctx["buckets"]))})
                    result["product"] = await self._run_phase(ctx, "product")
                    if ctx.get("products_unavailable"):
                        result["product"]["skipped"] = ctx["products_unavailable"]
                    result["product"]["saved"] = await self._save(ctx, "product")
                note = result["product"].get("skipped")
                self._flag(case_id, "product", "completed",
                           time_taken=f"skipped: {note}"[:200] if note else _elapsed(start))

                result["status"] = "SUCCESS"
                result["buckets"] = ctx["buckets"]
                # models chosen inside the MCP server (each save reports them; the later save is the newer)
                result["models"] = {**(result["patent"]["saved"].get("models") or {}),
                                    **((result["product"].get("saved") or {}).get("models") or {})}
                if ctx.get("model_error"):
                    result["orchestrator_error"] = ctx["model_error"]
                result["trace"] = ctx["trace"]
        return result


def build_similarity_agent(log: Callable[[str], None] = print) -> SimilarityAgent:
    """The router picks the orchestrator model (settings.LLM_TASKS["orchestrator"])."""
    from ai_workflow.model_manager import model_manager

    return SimilarityAgent(model_manager.get_model_for_task("orchestrator"), log=log)