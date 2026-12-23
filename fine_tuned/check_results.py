"""Run:  python check_results.py PATENT_ID        (from the project root)

Shows whether fetch-by-id and the similarity analysis of one patent worked. It only READS the database:
no AI model, no internet search, no Flask server.   PASS = good, WARN = look at it, FAIL = not working
"""
import sys

from src.dbControllers.caseControllers import get_case

TYPES = {"asserted_claim", "independent_claim", "core_claim", "pivotal_claim"}
results = []


def show(level: str, name: str, detail="") -> None:
    results.append(level)
    print(f"  {level:4}  {name:24} {str(detail)[:400]}")


def check_fetch(case: dict) -> None:
    print("\n1. FETCH BY ID")
    ok = case.get("fetch_status") == "fetched"
    show("PASS" if ok else "FAIL", "fetch status", case.get("fetch_error") or case.get("fetch_status"))
    for field in ("title", "filingDate"):
        show("PASS" if case.get(field) else "FAIL", field, case.get(field) or "empty")
    show("PASS" if case.get("sources_used") else "WARN", "sources", ", ".join(case.get("sources_used") or []) or "none")
    claims = [c for c in (case.get("claims") or {}).values() if isinstance(c, dict)] \
        if isinstance(case.get("claims"), dict) else []
    typed = [c for c in claims if c.get("claim_type") in TYPES and c.get("features")]
    show("PASS" if claims and len(typed) == len(claims) else "FAIL", "claims with type+features",
         f"{len(typed)} of {len(claims)}")
    show("PASS" if case.get("keywords") else "FAIL", "keywords", ", ".join(case.get("keywords") or []) or "none")
    show("PASS" if str(case.get("claims_labelled_by") or "").startswith("llm") else "WARN", "claims labelled by",
         case.get("claims_labelled_by") or "unknown")


def check_phase(case: dict, category: str) -> None:
    flags = {k.split("_claims_")[0]: str(v) for k, v in (case.get(f"{category}_status_flags") or {}).items()
             if "generic" not in k}
    for bucket, value in flags.items():
        # a bucket without claims is normal: the patent simply has no claim of that type
        level = "PASS" if value == "Completed" or "claims provided" in value else "FAIL"
        show(level, f"{category} {bucket}", "no claims of this type (normal)" if "claims provided" in value else value)
    if not flags:
        show("FAIL", f"{category} buckets", "this phase never ran")


def check_analysis(case: dict) -> None:
    print("\n2. SIMILARITY ANALYSIS")
    status = case.get("analysis_status")
    if status in (None, "not_started"):
        show("WARN", "analysis status", "not run yet")
        return
    show({"completed": "PASS", "running": "WARN"}.get(status, "FAIL"), "analysis status",
         case.get("analysis_error") if status == "error" else status)
    if case.get("analysis_warning"):
        show("WARN", "analysis warning", case["analysis_warning"])
    check_phase(case, "patent")
    check_phase(case, "product")
    if case.get("product_analysis_error"):
        show("FAIL", "product error", case["product_analysis_error"])
    found = [i for i in case.get("infringements") or [] if isinstance(i, dict)]
    products = [i for i in found if i.get("product_id")]
    for name, items in (("similar patents", [i for i in found if not i.get("product_id")]), ("products", products)):
        show("PASS" if items else "WARN", name, f"{len(items)} saved" if items else "0 saved (can be a real result)")
        for i in items[:5]:
            print(f"           - {i.get('match_label') or '-'}: {(i.get('title') or i.get('product_name') or '')[:60]}")

    print("\n3. FEATURE MATRIX")
    status, rows = case.get("feature_matrix_status"), case.get("feature_matrix") or []
    level = {"completed": "PASS", "partial": "WARN", "error": "FAIL"}.get(status)
    if status == "skipped" or (status is None and not products):
        show("WARN", "status", "skipped: no product matches")
        return
    show(level or "FAIL", "status", case.get("feature_matrix_error") or status or "never built")
    show("PASS" if rows else "FAIL", "rows", len(rows))
    for r in rows[:5]:
        print(f"           - claim {r['ref_claim_index'] + 1}: {r['feature'][:45]} -> "
              f"{'yes' if r['possible_infringement'] else 'no'} ({r['possible_infringement_percentage']}%)")


def main() -> int:
    if len(sys.argv) < 2:
        print("Run:  python check_results.py PATENT_ID")
        return 1
    case = get_case(sys.argv[1])
    if not case:
        print(f"{sys.argv[1].upper()} is not in the database: fetch it first.")
        return 1
    print(f"{case['_id']}  {case.get('title') or ''}")
    check_fetch(case)
    check_analysis(case)
    print(f"\n{results.count('PASS')} PASS, {results.count('WARN')} WARN, {results.count('FAIL')} FAIL")
    return 1 if "FAIL" in results else 0


if __name__ == "__main__":
    sys.exit(main())