"""Run the committed bilingual retrieval set against the live Gemini+Chroma index."""
import json
import sys
from pathlib import Path
from mall_system.rag import search

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
questions = json.loads((Path(__file__).parent / "rag_eval_questions.json").read_text(encoding="utf-8"))
hits = 0
rows = []
for item in questions:
    expected = item.get("sources", item.get("source"))
    if expected is None:
        rows.append({"question": item["question"], "expected": None, "route": "database_or_agent", "retrieved": [], "hit": True, "status": "RAG_not_used_for_live_state"})
        continue
    result = search(item["question"], top_k=5)
    sources = [source["file"] for source in result.get("sources", [])]
    expected_sources = expected if isinstance(expected, list) else [expected]
    hit = any(source in sources for source in expected_sources)
    hits += int(hit)
    rows.append({"question": item["question"], "expected_any_of": expected_sources, "retrieved": sources, "hit": hit, "status": result["status"]})
retrieval_questions = sum(item.get("sources", item.get("source")) is not None for item in questions)
report = {"questions": len(rows), "retrieval_questions": retrieval_questions, "database_routing_cases": len(rows) - retrieval_questions, "hit_rate_at_5": round(hits / retrieval_questions, 4), "results": rows}
target = Path(__file__).parent / "knowledge_base" / "processed_documents" / "retrieval_evaluation.json"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(report, indent=2, ensure_ascii=False))
