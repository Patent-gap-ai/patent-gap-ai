"""Test doubles: an in-memory MongoDB, a scripted LLM and offline patent/product search.

Nothing here touches the network, Ollama, Gemini or your real database.
The reference patent and most candidate patents are the real fetched patents in output/*.json.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_ID = "US9710058B2"            # "Portable eye tracking device" (output/US9710058B2.json)
USER_ID = "user1"

# A made-up competitor patent that re-uses the reference's claim 1 elements, so a real match exists.
SYNTHETIC_PATENTS = {
    "EP3999999A1": {
        "title": "Head-mounted gaze tracking glasses",
        "abstract": "Glasses with an illuminator, an image sensor and a controller that determines a gaze target area.",
        "claims": [
            "A head-mounted eye tracking device comprising: a frame adapted for wearing by a user; an illuminator "
            "configured to selectively illuminate at least a portion of an eye of the user; an image sensor "
            "configured to capture image data representing images of the eye; and a control device configured "
            "to calibrate the illuminator and determine a gaze target area for the user based on the image data.",
            "The device of claim 1, further comprising a scene camera facing away from the user.",
        ],
    },
}
PRODUCT_PAGES = {
    "https://acme-optics.example/products/gazeglass-pro": (
        "GazeGlass Pro eye tracking glasses\n"
        "Lightweight frame adapted for wearing by a user all day.\n"
        "Infrared illuminator that selectively illuminates the eye of the user.\n"
        "Image sensor captures image data of the eye at 120 Hz.\n"
        "Control unit calibrates the illuminator and determines the gaze target area of the user.\n"
        "Scene camera facing away from the user records the field of view.\n" + "Specifications. " * 40),
    "https://bigstore.example/search?q=eye+tracker": "Search results for eye tracker\n" + "Item. " * 80,
    "https://www.amazon.com/dp/B000TEST": "Amazon product page " * 40,
}


def _fetched(patent_id: str) -> dict | None:
    for folder in ("output", "results"):
        path = ROOT / folder / f"{patent_id}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data
    return None


# ---------------------------------------------------------------------------
# Scripted LLM with the LoadedModel interface (chat / chat_message)
# ---------------------------------------------------------------------------
def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", (text or "").lower())} - {
        "comprising", "configured", "wherein", "least", "portion", "claim", "further", "user"}


class FakeLLM:
    provider = "fake"
    mode = "cpu"

    def __init__(self, key: str = "fake-model", orchestrator: str = "active"):
        self.key = self.tag = key
        self.orchestrator = orchestrator        # "active": calls tools itself; "lazy": never calls tools
        self.calls: list[str] = []
        self._buckets: list[str] = []
        self._done: set[tuple[str, str]] = set()   # (phase, bucket) the model already searched
        self._wrong_tool_sent = False

    # -- JSON tasks ---------------------------------------------------------
    def chat(self, messages, format=None, options=None, **_):
        prompt = messages[-1]["content"]
        title = (format or {}).get("title", "") if isinstance(format, dict) else ""
        self.calls.append(title)
        if title == "ProductSimilarityClaimList":
            return json.dumps(self._compare(prompt))
        if title == "ProductFeatures":
            return json.dumps(self._features(prompt))
        if title == "ClaimTypeSelection":
            return json.dumps(self._types(prompt))
        if title == "IsolatedClaimBatch":
            return json.dumps(self._isolate(prompt))
        if title == "RetailSearchParams":
            return json.dumps({"params": [{"retail_title": "Eye tracking glasses",
                                           "retail_keywords": ["eye tracking", "smart glasses", "gaze tracker"],
                                           "sites_to_search": ["https://acme-optics.example"]}]})
        if title == "PatentKeywords":
            return json.dumps({"keywords": ["eye tracking", "gaze target", "illuminator", "image sensor",
                                            "wearable frame"]})
        raise AssertionError(f"unexpected schema {title!r}")

    @staticmethod
    def _types(prompt: str) -> dict:
        """Step 1: claim 1 asserted, other independent claims independent, dependent claims core or pivotal."""
        types = []
        claims_part = prompt.split("Claims (each", 1)[-1].split("Return JSON", 1)[0]
        for number, kind in re.findall(r"^(\d+)\. (\(depends on claim \d+\) )?", claims_part, re.M):
            number = int(number)
            if not kind:
                claim_type = "asserted_claim" if number == 1 else "independent_claim"
            else:
                claim_type = "core_claim" if number % 2 == 0 else "pivotal_claim"
            types.append((f"claim_{number}", claim_type))
        return dict(types)

    @staticmethod
    def _isolate(prompt: str) -> dict:
        """Step 2: market language and features of the batch; the claim type shown is copied."""
        batch = prompt.split("Claims to process now", 1)[1]
        claims = []
        for number, kind, text, claim_type in re.findall(
                r"^(\d+)\. (\(depends on claim \d+\) )?(.*)\n   claim_type: (\w+)$", batch, re.M):
            number = int(number)
            parts = [p.strip(" ,.") for p in re.split(r"[;:]", text) if len(p.strip(" ,.")) > 3]
            claims.append((f"claim_{number}", {
                "market_language_claim": re.sub(r"\b(wherein|said|comprising:?)\b", "", text).strip(),
                "features": parts[:6] or [text[:120]]}))
        return dict(claims)

    @staticmethod
    def _compare(prompt: str) -> dict:
        flag = re.search(r"flag=(market|original)", prompt).group(1)
        source = re.search(r'source must be exactly "([^"]*)"', prompt).group(1)
        url = re.search(r'url_to_claim exactly "([^"]*)"', prompt).group(1)
        refs = re.findall(r"^\[index=(\d+)\] (.+)$", prompt, re.M)
        candidates = re.findall(r"^- (.+)$", prompt.split("Infringing Claims :", 1)[1], re.M)
        items = []
        for idx, ref in refs:
            ref_words = _words(ref)
            for cand in candidates:
                score = len(ref_words & _words(cand)) / max(1, min(len(ref_words), len(_words(cand))))
                if score >= 0.3:
                    items.append({"claim": cand, "similarity_score": round(min(score, 1.0), 2), "source": source,
                                  "url_to_claim": url, "justification": "shared elements: " +
                                  ", ".join(sorted(ref_words & _words(cand))[:6]),
                                  "ref_claim_index": int(idx), "ref_claim_flag": flag})
        return {"items": items}

    @staticmethod
    def _features(prompt: str) -> dict:
        text = prompt.split("Page text:", 1)[1].strip()
        lines = [l for l in text.split("\n") if l.strip()]
        if lines[0].lower().startswith("search results"):
            return {"product_name": "", "is_single_product_page": False, "features": []}
        return {"product_name": lines[0], "is_single_product_page": True,
                "features": [l for l in lines[1:6] if not l.startswith("Specifications")]}

    # -- orchestrator ---------------------------------------------------------
    def chat_message(self, messages, tools=None, options=None, **_):
        names = {t["function"]["name"] for t in tools or []}
        if self.orchestrator == "lazy" or not names:
            return {"role": "assistant", "content": "Done.", "tool_calls": []}
        last = messages[-1]
        if "fetch_by_id" in names:                     # the fetch-by-id loop: fetch -> validate -> isolate
            done = [m.get("tool_name") for m in messages if m.get("role") == "tool"]
            patent_id = re.search(r"id (\S+)\.", messages[1]["content"]).group(1)
            step = ("fetch_by_id", {"patent_id": patent_id}) if not done else \
                   ("validate_patent_information", {"patent_json": "{}"}) if done[-1] == "fetch_by_id" else \
                   ("isolate_claims", {"patent_id": "WRONG"}) if done[-1] == "validate_patent_information" else None
            if step is None:
                return {"role": "assistant", "content": "SUCCESS", "tool_calls": []}
            return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": step[0], "arguments": step[1]}}]}
        result = {}
        if last["role"] == "tool":
            try:
                result = json.loads(last["content"])
            except json.JSONDecodeError:
                result = {}
            if last.get("tool_name") == "prepare_case_for_analysis":
                self._buckets = list(result.get("buckets_to_analyse") or [])
        phase = "product" if "search_products" in names else "patent"
        search = "search_similar_patents" if phase == "patent" else "search_products"
        compare = "compare_candidates" if phase == "patent" else "compare_products"
        arg = "candidate_ids" if phase == "patent" else "product_ids"

        def call(name, **args):
            return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}

        if phase == "product" and not self._wrong_tool_sent:
            self._wrong_tool_sent = True               # exercise the phase guard once
            return call("search_similar_patents", bucket="asserted")
        if not self._buckets:
            return call("prepare_case_for_analysis", case_id="WRONG-ID")   # the agent must replace the id
        tool = last.get("tool_name")
        if tool in (search, compare) and result.get("success"):
            bucket = result["bucket"]
            if tool == search:
                waiting = [c["id"] for c in (result.get("candidates") or result.get("products") or [])]
            else:
                waiting = result.get("not_compared_yet") or []
            # "core": the model compares only 2 and moves on; the code must finish the bucket
            if waiting and not (bucket == "core" and tool == compare):
                ids = waiting[:2] if bucket == "core" else waiting[:5]
                return call(compare, bucket=bucket, **{arg: ",".join(ids)})   # a string, not a list
        for bucket in self._buckets:
            if (phase, bucket) not in self._done:
                self._done.add((phase, bucket))
                return call(search, bucket=bucket)
        return {"role": "assistant", "content": f"{phase} phase finished.", "tool_calls": []}


# ---------------------------------------------------------------------------
# Install the fakes (in the test process, or in the MCP server subprocess)
# ---------------------------------------------------------------------------
def install(llm: FakeLLM | None = None, seed: bool = True):
    os.environ["PYTHON_MONGODB_CONNECT_STRING"] = "mongodb://fake-for-tests"   # never the real database
    os.environ["LLM_ALLOW_CLOUD"] = "false"
    os.environ["EMBEDDINGS_ENABLED"] = "0"     # TF-IDF scores: tests must not depend on a local Ollama
                                               # (tests/test_embeddings.py switches embeddings on with a fake)
    import mongomock

    import memory.mongoDb as mongo
    if mongo._mongodb_db is None:
        mongo._mongodb_client = mongomock.MongoClient()
        mongo._mongodb_db = mongo._mongodb_client["patent_gap"]
    db = mongo._mongodb_db

    llm = llm or FakeLLM()
    from ai_workflow.llm_router import NoModelAvailable
    from ai_workflow.model_manager import model_manager
    from ai_workflow.llm_router import ModelChoice

    def get_model_for_task(task):
        if task == "web_search":
            raise NoModelAvailable("no grounded model in tests")
        model_manager.task_choices[task] = ModelChoice(task, "fake", llm.key, False, "test fake")
        return llm
    model_manager.get_model_for_task = get_model_for_task

    import src.analysis.patent_search as ps
    import src.analysis.product_search as prod
    from src.analysis.claims import reference_from_fetched
    ps.REQUEST_DELAY_S = 0

    def fake_google(session, group, country=""):
        ids = ["EP3999999A1", "US4683202", "US20240016356A1", "US9710058B2", "US6368227"]
        return [{"_id": i, "title": SYNTHETIC_PATENTS.get(i, {}).get("title", ""), "source": "google_patents",
                 "owners": []} for i in ids]

    def fake_fpo(group):
        return [{"_id": "US20230350060A1", "title": "", "source": "free_patents_online", "url": ""},
                {"_id": "US20240012345A1", "title": "", "source": "free_patents_online", "url": ""}]

    def fake_details(patent_id):
        if patent_id in SYNTHETIC_PATENTS:
            p = SYNTHETIC_PATENTS[patent_id]
            return {**p, "url": f"https://patents.google.com/patent/{patent_id}/en"}
        data = _fetched(patent_id)
        if not data:
            return None
        ref = reference_from_fetched({"_id": patent_id, "fetched_data": data})
        if not ref["claims"]:
            return None
        return {"title": ref["title"], "abstract": ref["abstract"], "claims": [t for _, t in ref["claims"]],
                "url": f"https://patents.google.com/patent/{patent_id}/en"}

    ps.search_google_patents, ps.search_free_patents_online, ps.fetch_patent_claims = fake_google, fake_fpo, fake_details
    prod.google_cse_configured = lambda: True
    prod.cse_search = lambda query, num=10: [{"name": u, "url": u, "seller": "", "found_by": "google_custom_search"}
                                             for u in PRODUCT_PAGES]
    prod.fetch_page_text = lambda url: PRODUCT_PAGES.get(url)

    if seed and db["patents"].find_one({"_id": REFERENCE_ID}) is None:
        db["patents"].insert_one(seeded_case(REFERENCE_ID))
    return db, llm


def seeded_case(patent_id: str, isolated: bool = True) -> dict:
    """A stored case as fetch-by-id writes it: claims isolated by the (fake) LLM, keywords, owners."""
    import contextlib
    import sys

    from src.analysis.isolation import isolate_fetch
    from src.structures.patent_case import build_case_document

    fetched = dict(_fetched(patent_id))
    fetched.pop("validation", None)
    if isolated:
        with contextlib.redirect_stdout(sys.stderr):
            fetched["isolation"] = isolate_fetch(fetched)
        assert fetched["isolation"]["success"], fetched["isolation"]
    doc = build_case_document(patent_id, fetched, USER_ID)
    doc.update(fetch_status="fetched", analysis_status="not_started",
               fetched_data={k: v for k, v in fetched.items() if k != "isolation"})
    if not isolated:
        doc["claims_labelled_by"] = "rules"
    if not doc.get("current_assignee"):          # the saved example fetch has no assignee
        doc["current_assignee"] = ["Tobii AB"]
    return doc
