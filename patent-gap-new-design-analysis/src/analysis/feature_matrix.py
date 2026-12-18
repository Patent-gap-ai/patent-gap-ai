"""Feature matrix: which features of our patent claims does each matched product have?

Port of Backend feature_matrix.py for local models. It runs after the product phase (controller.py) and writes
case["feature_matrix"], one row per claim feature and product, with Backend's row fields:
  ref_claim_index, feature, inf_claim, product_id, possible_infringement,
  possible_infringement_percentage, possible_infringement_justification

Differences from Backend, on purpose:
  * one LLM call checks up to FEATURES_PER_CALL claim features against ALL features of one product. Backend made
    one call per product feature, which is far too many calls for a local model;
  * so there is one row per claim feature and product, with the best supporting product feature in inf_claim
    ("" when the product does not show the feature);
  * the model answers with the NUMBER of the product feature, so it cannot invent product text;
  * by default only the claims that matched the product are checked (CLAIMS_TO_CHECK).

Finished claim/product pairs are saved after each product and not computed again in the next run.
Like the rest of the project there is no code fallback: a pair the LLM cannot answer is reported as failed.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from ai_workflow.llm_json import ask_json

ENABLED = True
CLAIMS_TO_CHECK = "matched"        # "matched": claims that matched the product; "all": every claim (Backend, slow)
FEATURES_PER_CALL = 8              # claim features per LLM call (small answers suit local models)
MAX_PRODUCT_FEATURES = 20          # product features shown to the model
MAX_TEXT_CHARS = 400               # one feature in a prompt
PRESENT_FROM = 50                  # percentage from which a feature counts as present
MAX_FAILURES_IN_A_ROW = 3          # then stop: the model is down or cannot do this
TASK = "claim_comparison"          # uses the model of LLM_MODEL_CLAIM_COMPARISON

FEATURE_MATRIX_PROMPT = """
You compare features of one patent claim with the features of one product.

For EVERY claim feature, decide whether the product has it.

Product: <product_replacement>
Product features (numbered):
<product_features_replacement>

Claim features:
<claim_features_replacement>

Return JSON in this shape, one key per claim feature and no other keys:
<shape_replacement>

Rules:
- "product_feature": the NUMBER of the product feature that best shows the claim feature, or 0 if none does.
- "percentage": integer 0-100, how confident you are that the product has the claim feature.
  Use less than 50 when product_feature is 0.
- "justification": one sentence that names the product feature, or says what is missing.
- Use only the product features listed above. Do not assume features that are not listed.
- Do not include any other text or comments.
""".strip()

CLAIM_FEATURE_PROMPT = """
Split the patent claim below into its technical features (limitations / elements).
Return JSON: {"features": ["<string>", "..."]}

Rules:
- One feature for every element of the claim, in the claim's own wording.
- Do not invent features and do not merge unrelated elements.
- Do not include any other text or comments.

Patent claim:
<claim_replacement>
""".strip()


class FeatureAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product_feature: int = Field(ge=0)
    percentage: int = Field(ge=0, le=100)
    justification: str = Field(min_length=1)


class ClaimFeatures(BaseModel):
    features: list[str] = Field(min_length=1)


def log(message: str) -> None:
    print(f"[feature-matrix] {message}", flush=True)


def _clean(text: Any) -> str:
    return " ".join(text.split()) if isinstance(text, str) else ""


def _key(text: Any) -> str:
    return _clean(text).lower()


def _cut(text: str) -> str:
    return text if len(text) <= MAX_TEXT_CHARS else text[:MAX_TEXT_CHARS].rstrip() + " ..."


def _unique(values: Any) -> list[str]:
    found: dict[str, str] = {}
    for value in values if isinstance(values, list) else []:
        if _clean(value):
            found.setdefault(_key(value), _clean(value))
    return list(found.values())


# ---------------------------------------------------------------------------
# the LLM calls
# ---------------------------------------------------------------------------
def check_features(llm, features: list[str], product_name: str, product_features: list[str]) -> list[FeatureAnswer]:
    """One LLM call: an answer for every claim feature, in order. Raises when there is no valid answer."""
    names = [f"feature_{n}" for n in range(1, len(features) + 1)]
    schema = create_model("FeatureMatrixAnswer", __config__=ConfigDict(extra="forbid"),
                          **{name: (FeatureAnswer, ...) for name in names})
    shape = "{" + ", ".join(f'"{n}": {{"product_feature": 0, "percentage": 0, "justification": "<string>"}}'
                            for n in names) + "}"
    # the texts from the web page go in last, so a placeholder inside them is never replaced
    prompt = (FEATURE_MATRIX_PROMPT
              .replace("<shape_replacement>", shape)
              .replace("<claim_features_replacement>",
                       "\n".join(f"{name}: {_cut(f)}" for name, f in zip(names, features)))
              .replace("<product_replacement>", _cut(product_name or "unknown"))
              .replace("<product_features_replacement>",
                       "\n".join(f"{n}. {_cut(f)}" for n, f in enumerate(product_features, 1))))

    def check(reply) -> tuple[bool, str]:
        for name in names:
            answer = getattr(reply, name)
            if answer.product_feature > len(product_features):
                return False, f"{name}: product_feature must be between 0 and {len(product_features)}"
            if answer.product_feature == 0 and answer.percentage >= PRESENT_FROM:
                return False, (f"{name}: percentage is {answer.percentage} but product_feature is 0. Give the number "
                               f"of the product feature, or a percentage below {PRESENT_FROM}")
            if not answer.justification.strip():
                return False, f"{name}: justification is empty"
        return True, ""

    reply = ask_json(llm, prompt, schema, check=check)
    return [getattr(reply, name) for name in names]


def _features_of_claim(llm, case: dict, index: int, claim: dict) -> tuple[list[str], bool]:
    """(features, newly extracted). The claim isolation at fetch already wrote them; claims sent in a request
    body have none, so the LLM extracts them once."""
    stored = _unique(claim.get("features")) or _unique((case.get("claim_features") or {}).get(str(index)))
    if stored:
        return stored, False
    text = _clean(claim.get("documented_claim")) or _clean(claim.get("market_language_claim"))
    if not text:
        return [], False
    found = ask_json(llm, CLAIM_FEATURE_PROMPT.replace("<claim_replacement>", text), ClaimFeatures,
                     check=lambda r: (bool(_unique(r.features)), "Return at least one feature"))
    return _unique(found.features), True


# ---------------------------------------------------------------------------
# building the matrix
# ---------------------------------------------------------------------------
def _claims(case: dict) -> dict[int, dict]:
    claims = case.get("claims")
    if isinstance(claims, list):
        claims = {str(i): (c if isinstance(c, dict) else {"documented_claim": c}) for i, c in enumerate(claims)}
    out = {}
    for key, claim in (claims or {}).items():
        if isinstance(claim, dict) and str(key).isdigit():
            out[int(key)] = claim
    return dict(sorted(out.items()))


def _matched_claims(product: dict) -> set[int]:
    found = set()
    for match in product.get("similar_claims") or []:
        try:
            found.add(int(match.get("ref_claim_index")))
        except (AttributeError, TypeError, ValueError):
            continue
    return found


def _stored_rows(case: dict) -> dict[tuple[int, str], list[dict]]:
    rows: dict[tuple[int, str], list[dict]] = {}
    for row in case.get("feature_matrix") or []:
        try:
            rows.setdefault((int(row["ref_claim_index"]), str(row["product_id"])), []).append(row)
        except (KeyError, TypeError, ValueError):
            continue
    return rows


def _still_valid(rows: list[dict], features: list[str], product_features: list[str]) -> bool:
    """Earlier rows are reused when the claim features and the quoted product features are unchanged."""
    known = {_key(f) for f in product_features} | {""}
    return (bool(rows) and {_key(r.get("feature")) for r in rows} == {_key(f) for f in features}
            and all(_key(r.get("inf_claim")) in known for r in rows))


def _pair_rows(llm, index: int, features: list[str], product: dict, product_features: list[str]) -> list[dict]:
    rows = []
    for start in range(0, len(features), FEATURES_PER_CALL):
        batch = features[start:start + FEATURES_PER_CALL]
        answers = check_features(llm, batch, _clean(product.get("product_name")), product_features)
        for feature, answer in zip(batch, answers):
            rows.append({
                "ref_claim_index": index, "feature": feature,
                "inf_claim": product_features[answer.product_feature - 1] if answer.product_feature else "",
                "product_id": str(product["product_id"]),
                "possible_infringement": answer.percentage >= PRESENT_FROM,
                "possible_infringement_percentage": answer.percentage,
                "possible_infringement_justification": answer.justification.strip()})
    return rows


def build_feature_matrix(case: dict, llm: Any = None, save: Optional[Callable[[dict], Any]] = None) -> dict:
    """Build the rows for every product match of the case. `save(fields)` is called after each product.

    Returns {"status", "error", "pairs", "reused", "failed", "rows"}; status is "completed", "partial" (some pairs
    failed), "error" (no pair worked) or "skipped" (no product matches)."""
    products = [p for p in case.get("infringements") or [] if isinstance(p, dict) and p.get("product_id")
                and _unique(p.get("claims"))]
    claims = _claims(case)
    jobs = [(p, i) for p in products for i in claims if CLAIMS_TO_CHECK == "all" or i in _matched_claims(p)]
    if not jobs:
        return {"status": "skipped", "error": "", "pairs": 0, "reused": 0, "failed": 0, "rows": 0}
    if llm is None:
        from ai_workflow.model_manager import model_manager
        llm = model_manager.get_model_for_task(TASK)

    stored, features_of = _stored_rows(case), {}
    claim_features = dict(case.get("claim_features") or {})
    rows: list[dict] = []
    errors: list[str] = []
    done = reused = in_a_row = 0
    log(f"{len(products)} product(s), {len(jobs)} claim/product pairs to check")
    for number, (product, index) in enumerate(jobs, 1):
        pid = str(product["product_id"])
        product_features = _unique(product.get("claims"))[:MAX_PRODUCT_FEATURES]
        if in_a_row >= MAX_FAILURES_IN_A_ROW:
            rows += stored.get((index, pid)) or []        # keep what an earlier run found
            errors.append(f"claim {index + 1} / {pid}: not checked (stopped after {in_a_row} failures in a row)")
            continue
        try:
            if index not in features_of:
                features_of[index], new = _features_of_claim(llm, case, index, claims[index])
                if new:
                    claim_features[str(index)] = features_of[index]
            features = features_of[index]
            if not features:
                raise ValueError("the claim has no text")
            old = stored.get((index, pid)) or []
            if _still_valid(old, features, product_features):
                rows += old
                reused += 1
            else:
                rows += _pair_rows(llm, index, features, product, product_features)
                in_a_row = 0
            done += 1
            log(f"{number}/{len(jobs)} claim {index + 1} / {pid}: ok")
        except Exception as exc:  # noqa: BLE001 - one failed pair must not stop the others; it is reported
            in_a_row += 1
            errors.append(f"claim {index + 1} / {pid}: {type(exc).__name__}: {str(exc)[:200]}")
            log(f"{number}/{len(jobs)} {errors[-1]}")
        last_of_product = number == len(jobs) or jobs[number][0] is not product
        if save and last_of_product and number < len(jobs):
            # products not reached yet keep their earlier rows, so a stopped run loses nothing
            seen = {(i, str(p["product_id"])) for p, i in jobs[:number]}
            save({"feature_matrix": rows + [r for k, v in stored.items() if k not in seen for r in v]})

    status = "completed" if not errors else "partial" if done else "error"
    error = "" if not errors else f"{len(errors)} of {len(jobs)} claim/product pairs failed; first: {errors[0]}"
    if save:
        save({"feature_matrix": rows, "claim_features": claim_features})
    return {"status": status, "error": error, "pairs": len(jobs), "reused": reused, "failed": len(errors),
            "rows": len(rows)}


def run_for_case(case_id: str) -> dict:
    """Build and store the matrix of one case. Never raises: the analysis itself must not fail because of it.
    Stored on the case: feature_matrix, feature_matrix_status, feature_matrix_error, feature_matrix_updated_at."""
    if not ENABLED:
        return {"status": "skipped", "error": ""}
    from src.dbControllers.caseControllers import get_case, update_case
    try:
        result = build_feature_matrix(get_case(case_id) or {}, save=lambda fields: update_case(case_id, fields))
    except Exception as exc:  # noqa: BLE001 - reported on the case
        result = {"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    try:
        update_case(case_id, {"feature_matrix_status": result["status"], "feature_matrix_error": result["error"],
                              "feature_matrix_updated_at": datetime.now()})
    except Exception as exc:  # noqa: BLE001
        result = {**result, "status": "error", "error": f"could not save: {type(exc).__name__}: {str(exc)[:300]}"}
    log(f"{case_id}: {result['status']}" + (f" ({result['error']})" if result["error"] else ""))
    return result


if __name__ == "__main__":     # build it for a case that was already analysed
    import sys
    if len(sys.argv) < 2:
        sys.exit("Run:  python -m src.analysis.feature_matrix PATENT_ID")
    print(run_for_case(sys.argv[1].strip().upper()))