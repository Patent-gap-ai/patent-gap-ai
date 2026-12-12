#Reshma
"""After an analysis finishes: save each match as a finding in vector memory, so it can be searched later.

Reads the case from Mongo (case["infringements"], written by the team's analysis) and calls chromaDb.add_finding.
Safe to run twice: findings of this case that came from the analysis are replaced, not duplicated.
"""
from memory import chromaDb
from src.dbControllers.caseControllers import get_case


def save_findings(case_id: str) -> dict:
    case_id = case_id.strip().upper()
    case = get_case(case_id)
    if not case:
        return {"saved": 0, "reason": "case missing"}
    owner = case.get("created_by", "")
    old = chromaDb.collection().get(where={"$and": [{"case_id": case_id}, {"kind": "finding"}, {"origin": "analysis"}]})
    if old["ids"]:
        chromaDb.collection().delete(ids=old["ids"])
    saved = 0
    for entry in case.get("infringements") or []:
        if not isinstance(entry, dict):
            continue
        who = entry.get("product_id") or entry.get("_id") or entry.get("id") or "unknown"
        text = (f"{who} {entry.get('title', '')}: match {entry.get('match_label') or 'unlabelled'}, "
                f"best score {entry.get('best_similarity_score', '')}. ").strip()
        for sc in (entry.get("similar_claims") or [])[:5]:
            text += f" Their claim {sc.get('claim_no', '')} vs ours: {str(sc.get('reason') or sc.get('claim') or '')[:300]}"
        saved += bool(chromaDb._add_text(owner, case_id, "finding", text, {"status": "open", "origin": "analysis"})["saved"])
    return {"saved": saved}
