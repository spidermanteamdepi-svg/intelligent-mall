"""Controlled CLI for knowledge-base indexing, status, and removal."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from mall_system import rag

def main():
    parser = argparse.ArgumentParser(description="Manage curated Intelligent Mall knowledge documents")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Index/update the approved source manifest")
    group.add_argument("--status", action="store_true", help="Show vector index health and document counts")
    group.add_argument("--file", help="Index one source-relative path already present in the approved manifest")
    group.add_argument("--remove", help="Remove indexed chunks by source-relative path; original file stays untouched")
    parser.add_argument("--reindex", action="store_true", help="Regenerate embeddings even when a file is unchanged")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(rag.status(), indent=2, ensure_ascii=False)); return
    if args.remove:
        candidate = Path(args.remove).as_posix().lstrip("/")
        allowed = {path for paths in rag.APPROVED_DOCUMENTS.values() for path in paths}
        if candidate not in allowed:
            parser.error("Only an approved source path in rag.APPROVED_DOCUMENTS can be removed.")
        collection = rag._client().get_collection(rag.COLLECTION_NAME)
        existing = collection.get(where={"source": candidate}, include=[])
        if existing["ids"]: collection.delete(ids=existing["ids"])
        print(json.dumps({"removed_chunks": len(existing["ids"]), "source_file_preserved": True}, indent=2)); return
    if args.file:
        relative = Path(args.file).as_posix().lstrip("/")
        category = next((name for name, paths in rag.APPROVED_DOCUMENTS.items() if relative in paths), None)
        if category is None:
            parser.error("Add the exact source-relative path to APPROVED_DOCUMENTS before indexing it.")
        results = [rag.ingest_document(rag.SOURCE_ROOT / relative, category, force=args.reindex)]
        rag._write_status(results)
        print(json.dumps(results, indent=2, ensure_ascii=False)); return
    results = rag.ingest_all(force=args.reindex)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    if any(row["status"] == "failed" for row in results): raise SystemExit(1)

if __name__ == "__main__": main()
