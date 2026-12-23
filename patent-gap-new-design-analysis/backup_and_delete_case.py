"""Back up one patent case to a JSON file, then (only if you confirm) delete it, so it can be fetched again.

Run from the project root, with app.py and any analysis stopped:
    python backup_and_delete_case.py US5443036A                  back up, then ask before deleting
    python backup_and_delete_case.py US5443036A --backup-only    only write the backup
    python backup_and_delete_case.py --restore backups/FILE.json put a backup back (case + infringements)

Backed up and deleted:
  * the case in the patents collection
  * its infringement documents (infringements collection, parent_case_id = the case)
  * its items in the Chroma memory (claims, info, findings)
Kept: alerts and the audit log (they are history), and the files in output/.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

from memory.mongoDb import connect_to_database
from src.dbControllers.caseControllers import _collection as case_collection
from src.structures.infringements import _collection_name as infringement_collection

BACKUP_DIR = Path("backups")


def _chroma():
    from memory import chromaDb
    return chromaDb


def backup(case_id: str) -> Path:
    db = connect_to_database()
    case = db[case_collection()].find_one({"_id": case_id})
    if not case:
        sys.exit(f"{case_id} is not in the database. Nothing to back up.")
    infringements = list(db[infringement_collection()].find({"parent_case_id": case_id}))
    try:
        memory = _chroma().collection().get(where={"case_id": case_id})
        chroma = [{"id": i, "document": d, "metadata": m}
                  for i, d, m in zip(memory["ids"], memory["documents"], memory["metadatas"])]
    except Exception as exc:  # noqa: BLE001 - the memory is optional; the case can be indexed again
        chroma, note = [], f"not read: {type(exc).__name__}: {exc}"
    else:
        note = "ok"
    BACKUP_DIR.mkdir(exist_ok=True)
    path = BACKUP_DIR / f"{case_id}_{datetime.now():%Y%m%d_%H%M%S}.json"
    data = {"case_id": case_id, "saved_at": datetime.now().isoformat(), "case": case,
            "infringements": infringements, "chroma_items": chroma, "chroma_note": note}
    path.write_text(json.dumps(data, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    json.loads(path.read_text(encoding="utf-8"))           # the file can be read back
    print(f"Backup written: {path}")
    print(f"  case: 1 | infringement documents: {len(infringements)} | memory items: {len(chroma)} ({note})")
    print(f"  matches in the case: {len(case.get('infringements') or [])} | "
          f"feature matrix rows: {len(case.get('feature_matrix') or [])}")
    return path


def delete(case_id: str) -> None:
    db = connect_to_database()
    cases = db[case_collection()].delete_one({"_id": case_id}).deleted_count
    infringements = db[infringement_collection()].delete_many({"parent_case_id": case_id}).deleted_count
    try:
        _chroma().delete_case_index(case_id)
        memory = "deleted"
    except Exception as exc:  # noqa: BLE001
        memory = f"NOT deleted ({type(exc).__name__}: {exc})"
    print(f"Deleted: case {cases} | infringement documents {infringements} | memory {memory}")


def restore(path: str) -> None:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    case_id = data["case_id"]
    db = connect_to_database()
    if db[case_collection()].find_one({"_id": case_id}):
        sys.exit(f"{case_id} is in the database already. Run this script without --restore to remove it first.")
    case = data["case"]
    for key in ("last_updated", "analysis_started_at", "analysis_heartbeat_at"):   # dates were saved as text
        if isinstance(case.get(key), str):
            try:
                case[key] = datetime.fromisoformat(case[key])
            except ValueError:
                pass
    db[case_collection()].insert_one(case)
    if data["infringements"]:
        db[infringement_collection()].insert_many(data["infringements"])
    print(f"Restored {case_id}: case + {len(data['infringements'])} infringement documents.")
    print("Memory: run  python -c \"from memory import chromaDb; print(chromaDb.index_case('" + case_id + "'))\"")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--restore" in sys.argv:
        return restore(args[0]) if args else sys.exit("Give the backup file: --restore backups/FILE.json")
    if not args:
        sys.exit(__doc__)
    case_id = args[0].strip().upper()
    backup(case_id)
    if "--backup-only" in sys.argv:
        return
    answer = input(f"\nDelete {case_id} for good? It can only come back from the backup. Type the patent id: ")
    if answer.strip().upper() != case_id:
        print("Not deleted.")
        return
    delete(case_id)
    print(f"\nDone. Fetch it again with:  python test_controller.py {case_id}")


if __name__ == "__main__":
    main()
