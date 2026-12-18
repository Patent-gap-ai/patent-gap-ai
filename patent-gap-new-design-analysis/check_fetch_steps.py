"""Run:  python check_fetch_steps.py PATENT_ID        (from the project root, with Ollama running)

Does the steps of fetch-by-id one by one and times each one, to find the slow or stuck step.
It saves NOTHING to the database. A step that takes longer than LIMIT_S is reported as STUCK and the script stops.
"""
import asyncio
import contextlib
import io
import json
import os
import sys
import threading
import time

LIMIT_S = 240
PID = (sys.argv[1] if len(sys.argv) > 1 else "US5443036A").strip().upper()
out = sys.stdout                                   # our own lines; the project's prints are hidden


def say(text: str) -> None:
    print(text, file=out, flush=True)


def step(name: str, fn):
    """Run fn in a thread. Returns its result; stops the script when it fails or takes too long."""
    say(f"\n>> {name} ...")
    box, start = {}, time.time()

    def work():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - shown below
            box["error"] = f"{type(exc).__name__}: {str(exc)[:600]}"
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(LIMIT_S)
    took = time.time() - start
    if thread.is_alive():
        say(f"   STUCK: no answer after {LIMIT_S} seconds. This is the step to fix.")
        finish(1)
    if "error" in box:
        say(f"   FAILED after {took:.1f}s: {box['error']}")
        finish(1)
    say(f"   ok, {took:.1f}s")
    return box["value"]


def finish(code: int) -> None:
    out.flush()
    os._exit(code)                                 # also ends a stuck thread


def watch_ollama() -> None:
    """Print one line for every Ollama call: time, tokens read, tokens written and why it stopped."""
    import ollama
    real = ollama.Client.chat

    def chat(self, *args, **kwargs):
        start = time.time()
        reply = real(self, *args, **kwargs)

        def get(key):
            return reply.get(key) if hasattr(reply, "get") else getattr(reply, key, None)
        say(f"      AI call: {time.time() - start:6.1f}s | read {get('prompt_eval_count')} tokens, "
            f"wrote {get('eval_count')} tokens | stopped: {get('done_reason')}")
        return reply
    ollama.Client.chat = chat


def main() -> None:
    say(f"Checking the fetch steps of {PID} (nothing is saved)")
    watch_ollama()
    from ai_workflow.agent_builder import CODE_ONLY_TOOLS, PatentAgent
    from ai_workflow.model_manager import model_manager
    from ai_workflow.static_prompts import TOOL_AGENT_SYSTEM_PROMPT, TOOL_AGENT_USER_PROMPT
    from src.analysis.isolation import isolate_fetch
    from src.mcp_tools import cases

    model = step("1. load the orchestrator model", lambda: model_manager.get_model_for_task("orchestrator"))
    say(f"   model: {model.key} ({model.mode})")

    tools = PatentAgent._ollama_tools([t for t in asyncio.run(cases.mcp.list_tools()) if t.name not in CODE_ONLY_TOOLS])
    messages = [{"role": "system", "content": TOOL_AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": TOOL_AGENT_USER_PROMPT.format(patent_id=PID)}]
    ask = lambda: model.chat_message(messages, tools=tools, options={"temperature": 0})  # noqa: E731
    step("2. ask the model which tool to call first", ask)

    sources, errors = {}, {}
    for number, (name, fetch) in enumerate((("uspto", cases._fetch_uspto), ("google_patents", cases._fetch_google_patents),
                                            ("free_patents_online", cases._fetch_free_patents_online)), 3):
        data, error = step(f"{number}. download from {name}", lambda fetch=fetch: fetch(PID))
        sources[name] = data
        if error:
            errors[name] = error
        say(f"   {'data found' if data else 'no data: ' + ' '.join(str(error).split())[:150]}")

    fetched = {"patent_id": PID, "fetched_at": "check", "sources": sources, "source_errors": errors}
    text = json.dumps(fetched, default=str, ensure_ascii=False)
    messages += [{"role": "assistant", "content": "",
                  "tool_calls": [{"function": {"name": "fetch_by_id", "arguments": {"patent_id": PID}}}]},
                 {"role": "tool", "tool_name": "fetch_by_id", "content": PatentAgent._fetch_summary(text)[0]}]
    step("6. ask the model for the next tool", ask)

    verdict = json.loads(step("7. validate the data", lambda: cases.validate_patent_information(text)))
    say(f"   {verdict.get('message')}")
    if not verdict.get("valid"):
        say(f"   not valid: {verdict.get('errors')}")
        finish(1)

    result = step("8. AI claim isolation (types, features, keywords)", lambda: isolate_fetch(fetched))
    if not result["success"]:
        say(f"   isolation failed: {result['error']}")
        finish(1)
    say(f"   claims: {result['claims_total']}, types: {result['claim_types']}")
    say("\nALL STEPS WORK.")
    finish(0)


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            main()
        except Exception as exc:  # noqa: BLE001
            say(f"\nFAILED: {type(exc).__name__}: {exc}")
            finish(1)
