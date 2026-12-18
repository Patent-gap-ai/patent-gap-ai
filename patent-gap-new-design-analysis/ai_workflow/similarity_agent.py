"""Model-driven similarity analysis (POST /api/similarity-analysis-live/<case_id>).

Follows Backend's analysis steps (controller.infringement_analysis -> searchPatentSources /
searchProductSources), with this project's differences:
  * the orchestrator model (router task "orchestrator", local first, Gemini if the local call fails)
    decides which MCP tool to call next and with which arguments;
  * the code steps in only when the model stops early (it then makes the call that is still missing) or
    to keep the order and limits; if the model itself fails, the phase stops with that error (no code
    fallback that does the analysis without the model);
  * saving and status flags are done by the code, never by the model.

ONE phase per run (category "patent" or "product"); controller.py runs both phases in parallel threads,
like Backend, each with its own MCP server process. Backend steps of one phase:
  prepare (claims -> buckets, keywords, owners, country; products: retail search classes)
  for each bucket in order asserted, independent, core, pivotal (only buckets with claims):
      search (max 2 per bucket, up to 10 candidates) -> compare every candidate -> save the bucket
      (only candidates with at least one match are saved; the bucket flag becomes "Completed")
  save_infringements (scores, infringement_details), category flag "Completed" with the time taken.
Audit entries (Backend add_audit_entry): analysis_start, analysis_complete / analysis_failed.
"""
from __future__ import annotations

import asyncio
import json
import math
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
    SIMILARITY_PHASE_WORDS,
)
from settings import SIMILARITY

BUCKET_ORDER = ("asserted", "independent", "core", "pivotal")
CATEGORIES = ("patent", "product")
SEARCH_TOOL = {"patent": "search_similar_patents", "product": "search_products"}
COMPARE_TOOL = {"patent": "compare_candidates", "product": "compare_products"}
IDS_ARG = {"patent": "candidate_ids", "product": "product_ids"}
MODEL_TOOLS = {c: {"prepare_case_for_analysis", SEARCH_TOOL[c], COMPARE_TOOL[c], "get_analysis_progress"}
               for c in CATEGORIES}
CODE_TOOLS = {"save_bucket", "skip_bucket", "save_infringements"}
MAX_TOOL_TEXT_FOR_MODEL = 4000
MAX_PREPARE_ATTEMPTS = 2
MAX_SEARCH_ATTEMPTS = 2           # per bucket, failures (network errors) included; Backend: 1 search + 1 retry
MAX_CODE_CALLS_AFTER_CAP = 60     # the step cap was reached: the code finishes the minimum steps


def _elapsed(start: float) -> str:
    """Backend's time format, e.g. "0h 3m 12.5s"."""
    seconds = time.time() - start
    return f"{int(seconds // 3600)}h {int(seconds % 3600 // 60)}m {round(seconds % 60, 2)}s"


def _bucket_of(args: dict) -> str:
    return str(args.get("bucket", "")).strip().lower().removesuffix("_claims").removesuffix("_claim")


class SimilarityAgent(PatentAgent):
    """Reuses PatentAgent's MCP helpers (_tool_text, _ollama_tools, _clean_arguments, _call_tool, _json_object)."""

    server_module = "src.mcp_tools.similarity_server"     # tests point this at a server with fakes

    def __init__(self, model: Any, log: Callable[[str], None] = print, flags: Any = None, audit: Any = None):
        super().__init__(model, log)
        self.flags = flags      # module with update_infringement_analysis_flags (tests pass a fake)
        self.audit = audit      # callable like auditControllers.audit_safe (tests pass a fake)

    # -- status flags and audit (best effort: a status write must not stop the analysis) -----------
    def _cases(self):
        if self.flags is None:
            from src.structures import cases as case_lib
            self.flags = case_lib
        return self.flags

    def _flag(self, case_id: str, category: str, update_type: str, **kwargs) -> None:
        try:
            self._cases().update_infringement_analysis_flags(case_id=case_id, category=category,
                                                             update_type=update_type, **kwargs)
        except Exception as exc:  # noqa: BLE001
            self.log(f"  could not update {category} flags: {exc}")

    def _mark_error(self, case_id: str, category: str, error: str, start: float) -> None:
        """Backend on a failed phase: every bucket flag not finished becomes "Error", then the category."""
        try:
            lib = self._cases()
            case = lib.get_case_by_id(case_id) if hasattr(lib, "get_case_by_id") else None
            flags = (case or {}).get(f"{category}_status_flags") or {}
            open_buckets = {}
            for bucket in BUCKET_ORDER:
                value = str(flags.get(f"{bucket}_claims_{category}_analysis") or "")
                if not value.startswith(("Completed", "Error")):
                    open_buckets[f"{bucket}_bucket"] = "Error"
            if open_buckets and hasattr(lib, "update_infringement_analysis_status"):
                if "asserted_bucket" in open_buckets:
                    open_buckets["generic_bucket"] = "Error"
                lib.update_infringement_analysis_status(case_id, update_type=category, **open_buckets)
        except Exception as exc:  # noqa: BLE001
            self.log(f"  could not mark the {category} buckets as failed: {exc}")
        self._flag(case_id, category, "error", error_message=error[:500], time_taken=_elapsed(start))

    def _audit(self, user_id: str, case_id: str, kind: str, text: str, payload: dict, status: str) -> None:
        try:
            if self.audit is None:
                from src.dbControllers.auditControllers import audit_safe
                self.audit = audit_safe
            self.audit(user_id=user_id, case_id=case_id, kind=kind, text=text, payload=payload,
                       status=status, source="similarity_agent")
        except Exception as exc:  # noqa: BLE001
            self.log(f"  audit write skipped: {exc}")

    # -- one tool call, by the model or by the code ------------------------------
    async def _call(self, ctx: dict, name: str, args: dict, by: str) -> tuple[str, dict]:
        phase = ctx["category"]
        args = {**args, "case_id": ctx["case_id"]}                 # the model never chooses the case
        if name in CODE_TOOLS or name in (SEARCH_TOOL[phase], COMPARE_TOOL[phase]):
            if "category" in (ctx["schemas"].get(name) or {}).get("properties", {}):
                args["category"] = phase                          # nor the category
        if name == "prepare_case_for_analysis":
            ctx["attempts"]["prepare"] = ctx["attempts"].get("prepare", 0) + 1
        elif name in (SEARCH_TOOL[phase], COMPARE_TOOL[phase]):
            key = (_bucket_of(args), "search" if name == SEARCH_TOOL[phase] else "compare")
            ctx["attempts"][key] = ctx["attempts"].get(key, 0) + 1

        if by == "model" and name not in MODEL_TOOLS[phase]:
            hint = " (the system saves the buckets itself)" if name in CODE_TOOLS else ""
            text = json.dumps({"success": False, "error": f"Tool {name} is not available to you in the {phase} "
                               f"analysis{hint}. Available: {', '.join(sorted(MODEL_TOOLS[phase]))}"})
        else:
            text = await self._call_tool(ctx["session"], ctx["schemas"], name, args)
        data = self._json_object(text) or {}
        failed = text.startswith("ERROR:") or data.get("success") is False

        if name == "prepare_case_for_analysis":
            if data.get("success"):
                ctx["buckets"] = list(data.get("buckets_to_analyse") or [])
                ctx["prepared"] = data
            else:
                ctx["prepare_error"] = data.get("error") or text[:300]
        elif name == SEARCH_TOOL[phase] and failed:
            ctx["search_errors"][_bucket_of(args)] = str(data.get("error") or text)[:300]
            if "ProductSearchUnavailable" in str(data.get("error", "")):
                ctx["products_unavailable"] = data["error"].split(":", 1)[-1].strip()
        elif name in ("save_bucket", "skip_bucket") and not failed:
            ctx["saved_buckets"][_bucket_of(args)] = data

        ctx["trace"].append({"step": ctx["step"], "phase": phase, "by": by, "tool": name, "arguments": args,
                             "result": text[:2000], "error": failed})
        self.log(f"  [{phase}] step {ctx['step']}: {by} called {name}"
                 + (f" ({args.get('bucket')})" if args.get("bucket") else ""))
        return text, data

    async def _progress(self, ctx: dict) -> dict:
        text = await self._call_tool(ctx["session"], ctx["schemas"], "get_analysis_progress",
                                     {"case_id": ctx["case_id"]})
        return (self._json_object(text) or {}).get(ctx["category"]) or {}

    @staticmethod
    def _bucket_finished(ctx: dict, bucket: str, done: dict) -> bool:
        """Searched and every candidate compared, or no search left to try."""
        if not done.get("searches"):
            return ctx["attempts"].get((bucket, "search"), 0) >= MAX_SEARCH_ATTEMPTS
        return not done.get("not_compared")

    async def _close_bucket(self, ctx: dict, bucket: str, done: dict) -> None:
        """Code-only step after a finished bucket (Backend saves each bucket before the next)."""
        ctx["step"] += 1
        phase = ctx["category"]
        if done.get("searches"):
            _text, data = await self._call(ctx, "save_bucket", {"bucket": bucket}, by="code")
            note = (f"The system saved the {bucket} bucket: {data.get('saved', 0)} {SIMILARITY_PHASE_WORDS[phase]['item']}"
                    f"(s) with matches saved, {data.get('without_matches', 0)} without matches not saved.")
        else:
            reason = ctx["search_errors"].get(bucket) or "the search failed"
            await self._call(ctx, "skip_bucket", {"bucket": bucket, "reason": reason}, by="code")
            note = f"The {bucket} bucket could not be searched ({reason}); the system marked it as failed."
        following = [b for b in ctx["buckets"] if b not in ctx["saved_buckets"]]
        note += f" Next bucket: {following[0]}." if following else " Every bucket is done: reply with a short summary."
        ctx["messages"].append({"role": "user", "content": note})

    async def _before_model_call(self, ctx: dict, name: str, args: dict) -> None:
        """The model moved on to the next bucket: save the finished current bucket first (code only)."""
        phase = ctx["category"]
        if name not in (SEARCH_TOOL[phase], COMPARE_TOOL[phase]) or not ctx.get("prepared"):
            return
        bucket = _bucket_of(args)
        progress = await self._progress(ctx)
        current = progress.get("current_bucket")
        if current and bucket != current and bucket in ctx["buckets"]:
            done = progress.get(current) or {}
            if self._bucket_finished(ctx, current, done):
                await self._close_bucket(ctx, current, done)

    async def _next_required(self, ctx: dict) -> Optional[tuple[str, dict]]:
        """The call the analysis still needs (Backend order), or None when this phase is complete or cannot
        go on. ("close", ...) means the current bucket is finished and the code saves it."""
        phase = ctx["category"]
        if not ctx.get("prepared"):
            if ctx["attempts"].get("prepare", 0) < MAX_PREPARE_ATTEMPTS:
                return "prepare_case_for_analysis", {}
            return None
        if ctx.get("products_unavailable"):
            return None
        progress = await self._progress(ctx)
        current = progress.get("current_bucket")
        if not current:
            return None
        done = progress.get(current) or {}
        if not done.get("searches"):
            if ctx["attempts"].get((current, "search"), 0) < MAX_SEARCH_ATTEMPTS:
                return SEARCH_TOOL[phase], {"bucket": current}
            return "close", {"bucket": current, "done": done}
        waiting = done.get("not_compared") or []
        per_call = SIMILARITY["max_compare_per_call"]
        limit = math.ceil(done.get("candidates", 0) / per_call) + 2
        if waiting and ctx["attempts"].get((current, "compare"), 0) < limit:
            return COMPARE_TOOL[phase], {"bucket": current, IDS_ARG[phase]: waiting[:per_call]}
        return "close", {"bucket": current, "done": done}

    async def _do_required(self, ctx: dict, required: tuple[str, dict]) -> None:
        name, args = required
        if name == "close":
            await self._close_bucket(ctx, args["bucket"], args["done"])
            return
        calls = [{"function": {"name": name, "arguments": args}}]
        ctx["messages"].append({"role": "assistant", "content": "", "tool_calls": calls})
        text, _data = await self._call(ctx, name, args, by="code")
        ctx["messages"].append({"role": "tool", "tool_name": name, "content": text[:MAX_TOOL_TEXT_FOR_MODEL]})

    # -- the tool loop of one phase ----------------------------------------------------
    async def _run_phase(self, ctx: dict) -> dict:
        phase = ctx["category"]
        tools = self._ollama_tools([t for t in ctx["listed"] if t.name in MODEL_TOOLS[phase]])
        final_text, capped, forced = "", True, 0
        for _ in range(SIMILARITY["max_tool_steps"]):
            ctx["step"] += 1
            try:
                # local model first; if the call fails, FallbackModel repeats it with Gemini (if a key exists)
                message = await asyncio.to_thread(self.model.chat_message, ctx["messages"], tools=tools,
                                                  options={"temperature": 0})
            except Exception as exc:  # noqa: BLE001 - no code fallback: the phase stops with the error
                error = f"orchestrator model failed: {type(exc).__name__}: {exc}"
                self.log(f"  {error}; the {phase} analysis stops")
                return {"summary": "", "step_cap_reached": False, "calls_made_by_code": forced, "error": error}
            calls = message.get("tool_calls") or []
            if not calls:
                required = await self._next_required(ctx)
                if required is None:
                    final_text, capped = (message.get("content") or "").strip(), False
                    break
                forced += 1
                await self._do_required(ctx, required)
                continue
            ctx["messages"].append(message)
            for call in calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                args = self._clean_arguments(fn.get("arguments", {}), ctx["schemas"].get(name))
                await self._before_model_call(ctx, name, args)
                text, _data = await self._call(ctx, name, args, by="model")
                ctx["messages"].append({"role": "tool", "tool_name": name,
                                        "content": text[:MAX_TOOL_TEXT_FOR_MODEL]})
        if capped:          # step cap: the code finishes the minimum Backend steps
            self.log(f"  [{phase}] step cap reached; the code finishes the remaining required steps")
            for _ in range(MAX_CODE_CALLS_AFTER_CAP):
                required = await self._next_required(ctx)
                if required is None:
                    break
                forced += 1
                ctx["step"] += 1
                await self._do_required(ctx, required)
        return {"summary": final_text, "step_cap_reached": capped, "calls_made_by_code": forced}

    @staticmethod
    def _check_outcome(result: dict, ctx: dict, saved: dict) -> None:
        """Decide if the phase really worked. Every bucket failed, or nothing could be saved: an error.
        Only a part failed: the phase is completed, but with a warning."""
        failed = saved.get("failed_buckets") or {}
        if result.get("error"):
            return
        if not saved.get("success"):
            result["error"] = f"the results could not be saved: {saved.get('error') or 'unknown error'}"
        elif failed and len(failed) >= len(ctx["buckets"]):
            result["error"] = "no bucket could be analysed: " + "; ".join(f"{b}: {r}" for b, r in failed.items())
        else:
            notes = [f"{b}: {r}" for b, r in failed.items()] + list(saved.get("warnings") or [])
            if notes:
                result["warning"] = "Incomplete analysis: " + "; ".join(notes)

    # -- one whole phase ---------------------------------------------------------------
    async def run(self, case_id: str, user_id: str, category: str = "patent",
                  overrides: Optional[dict] = None) -> dict:
        category = (category or "patent").strip().lower()
        if category not in CATEGORIES:
            raise ValueError("category must be patent or product")
        project_root = Path(__file__).resolve().parents[1]
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", self.server_module],
            cwd=str(project_root),
            env={**os.environ, "PATENT_GAP_USER_ID": str(user_id), "PATENT_GAP_ANALYSIS_CATEGORY": category,
                 "PATENT_GAP_ANALYSIS_OVERRIDES": json.dumps(overrides or {}, default=str)},
        )
        result: dict[str, Any] = {"case_id": case_id, "category": category,
                                  "orchestrator_model": getattr(self.model, "key", "?")}
        start = time.time()
        self._flag(case_id, category, "started")
        self._audit(user_id, case_id, "analysis_start", f"{category} analysis started",
                    {"category": category, "orchestrator_model": result["orchestrator_model"]}, "started")
        ctx: dict[str, Any] = {"case_id": case_id, "category": category, "trace": []}
        try:
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    listed = (await session.list_tools()).tools
                    words = SIMILARITY_PHASE_WORDS[category]
                    ctx.update({
                        "session": session, "listed": listed, "schemas": {t.name: t.inputSchema for t in listed},
                        "buckets": [], "prepared": None, "attempts": {}, "step": 0, "search_errors": {},
                        "saved_buckets": {},
                        "messages": [
                            {"role": "system", "content": SIMILARITY_AGENT_SYSTEM_PROMPT.format(phase=category, **words)},
                            {"role": "user", "content": SIMILARITY_AGENT_USER_PROMPT.format(phase=category,
                                                                                           case_id=case_id)}],
                    })
                    result.update(await self._run_phase(ctx))
                    if not result.get("error") and not ctx.get("prepared"):
                        result["error"] = f"the case could not be prepared: {ctx.get('prepare_error') or 'unknown error'}"
                    if not result.get("error") and ctx.get("products_unavailable"):
                        result["unavailable"] = ctx["products_unavailable"]
                        result["error"] = f"product search unavailable: {ctx['products_unavailable']}"
                    if ctx.get("prepared"):
                        # Backend, after the last bucket (also after an error: what was compared is kept)
                        ctx["step"] += 1
                        _text, saved = await self._call(ctx, "save_infringements", {}, by="code")
                        result["saved"] = saved
                        result["models"] = saved.get("models") or {}
                        self._check_outcome(result, ctx, saved)
        except Exception as exc:  # noqa: BLE001 - the server could not start or the session broke
            result["error"] = result.get("error") or f"{type(exc).__name__}: {exc}"

        result.update(prepared=ctx.get("prepared"), buckets=ctx.get("buckets", []),
                      buckets_saved=ctx.get("saved_buckets", {}), trace=ctx["trace"],
                      time_taken=_elapsed(start))
        if result.get("error"):
            result["status"] = "FAILURE"
            self._mark_error(case_id, category, result["error"], start)
            self._audit(user_id, case_id, "analysis_failed", f"{category} analysis failed: {result['error'][:300]}",
                        {"category": category, "error": result["error"][:1000], "time_taken": result["time_taken"]},
                        "failed")
        else:
            result["status"] = "SUCCESS"
            self._flag(case_id, category, "completed", time_taken=result["time_taken"])
            saved = result.get("saved") or {}
            self._audit(user_id, case_id, "analysis_complete", f"{category} analysis completed",
                        {"category": category, "saved": saved.get("saved", 0),
                         "saved_per_bucket": saved.get("saved_per_bucket", {}),
                         "match_labels": saved.get("match_labels", {}), "time_taken": result["time_taken"],
                         "orchestrator_model": result["orchestrator_model"]}, "completed")
        return result


def build_similarity_agent(log: Callable[[str], None] = print) -> SimilarityAgent:
    """The router picks the orchestrator model (settings.LLM_TASKS["orchestrator"]). Each phase thread builds
    its own agent, so the two phases do not share a message history."""
    from ai_workflow.model_manager import model_manager

    return SimilarityAgent(model_manager.get_model_for_task("orchestrator"), log=log)