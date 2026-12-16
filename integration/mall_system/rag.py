"""Curated, persistent bilingual document retrieval for the mall assistant."""
from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
KB = HERE / "knowledge_base"
SOURCE_ROOT = KB / "source_documents"
load_dotenv(HERE / ".env")
_vector_setting = Path(os.getenv("CHROMA_PERSIST_DIRECTORY", str(KB / "chroma")))
VECTOR_DIR = _vector_setting if _vector_setting.is_absolute() else (HERE / _vector_setting).resolve()
COLLECTION_NAME = "intelligent_mall_knowledge_v1"
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
MAX_FILE_BYTES = 20 * 1024 * 1024
SUPPORTED = {".md", ".txt", ".pdf", ".docx"}
log = logging.getLogger("intelligent_mall.rag")

# Only these curated project reports are trusted knowledge. Never recursively index the repo.
APPROVED_DOCUMENTS = {
    "technical_documentation": ["technical_documentation/PROJECT_INSPECTION.md", "technical_documentation/DATABASE.md", "technical_documentation/AGENT.md", "technical_documentation/README.md", "technical_documentation/README.command-center.md", "technical_documentation/RUN_DEMO.md"],
    "evaluation_reports": ["evaluation_reports/EVALUATION.md", "evaluation_reports/FINAL_IMPLEMENTATION_REPORT.md", "evaluation_reports/smart_parking_final_report.md", "evaluation_reports/smart_parking_v2_test_report.md", "evaluation_reports/smart_parking_v2_error_analysis.md", "evaluation_reports/crowd_evaluation_report.md", "evaluation_reports/recommendation_evaluation_report.md", "evaluation_reports/customer_sentiment_trainer_validation.md"],
    "model_documentation": ["model_documentation/smart_parking_readme.md", "model_documentation/crowd_readme.md", "model_documentation/recommendation_readme.md", "model_documentation/sales_prediction_readme.md", "model_documentation/waste_how_to_use.txt", "model_documentation/customer_sentiment_readme.md"],
}

@dataclass
class Chunk:
    text: str
    metadata: dict

def _extract(path: Path) -> list[tuple[str, int | None]]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported document format: {suffix or '(none)'}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("Document exceeds the 20 MB ingestion limit.")
    if suffix in {".md", ".txt"}:
        return [(path.read_text(encoding="utf-8", errors="replace"), None)]
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path), strict=True)
        return [(page.extract_text() or "", index + 1) for index, page in enumerate(reader.pages)]
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    doc = Document(str(path))
    # Iterate document body blocks so table rows stay in their position among paragraphs.
    items = []
    for block in doc.element.body.iterchildren():
        if block.tag.endswith("}p"):
            value = Paragraph(block, doc).text
            if value.strip(): items.append(value)
        elif block.tag.endswith("}tbl"):
            table = Table(block, doc)
            for row in table.rows:
                items.append(" | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells))
    return [("\n".join(items), None)]

def _document_title(path: Path, text_pages: list[tuple[str, int | None]]) -> str:
    fallback = path.stem.replace("_", " ").replace("-", " ").strip()
    if path.suffix.lower() == ".docx":
        try:
            from docx import Document
            document = Document(str(path))
            if document.core_properties.title.strip(): return document.core_properties.title.strip()
        except Exception:
            pass
    for text, _ in text_pages:
        for line in text.splitlines():
            line = re.sub(r"^#{1,6}\s*", "", line).strip()
            if line: return line[:240]
    return fallback

def _chunks(path: Path, category: str, text_pages: list[tuple[str, int | None]], title: str | None = None) -> list[Chunk]:
    result: list[Chunk] = []
    title = title or path.stem.replace("_", " ").replace("-", " ").strip()
    for text, page in text_pages:
        clean = re.sub(r"[ \t]+", " ", text.replace("\x00", " "))
        clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
        if len(clean) < 40: continue
        section = title
        # First split by markdown headings; keep heading context attached to each block.
        blocks = re.split(r"(?m)^(#{1,6} .+)$", clean)
        current = title
        paragraphs: list[str] = []
        for block in blocks:
            block = block.strip()
            if not block: continue
            if re.match(r"^#{1,6} ", block):
                if paragraphs:
                    result.extend(_pack(paragraphs, current, title, category, path, page))
                    paragraphs = []
                current = re.sub(r"^#+\s*", "", block).strip()
            else:
                paragraphs.extend(re.split(r"\n\s*\n", block))
        if paragraphs: result.extend(_pack(paragraphs, current, title, category, path, page))
    return result

def _pack(paragraphs, section, title, category, path, page):
    # About 600-900 tokens for typical English documentation; word count is conservative for Arabic.
    cap, overlap = 650, 80
    groups, words = [], []
    for para in paragraphs:
        para_words = para.split()
        if not para_words: continue
        if len(para_words) > cap:
            if words: groups.append(words); words = []
            step = cap - overlap
            for start in range(0, len(para_words), step):
                groups.append(para_words[start:start + cap])
            continue
        if words and len(words) + len(para_words) > cap:
            groups.append(words)
            words = words[-overlap:] + para_words
        else: words.extend(para_words)
    if words: groups.append(words)
    relative = path.relative_to(SOURCE_ROOT).as_posix()
    out = []
    for index, group in enumerate(groups):
        content = f"Document: {title}\nSection: {section}\n\n{' '.join(group)}"
        if len(content) < 80: continue
        out.append(Chunk(content, {"source": relative, "title": title, "section": section or title,
                                   "category": category, "page": int(page or 0), "chunk": int(index)}))
    return out

def _client():
    import chromadb
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(VECTOR_DIR))

def _embed(texts: list[str], mode: str) -> list[list[float]]:
    # Gemini Embedding 2 aggregates a list of inputs into one vector. Send one content per call.
    key = os.getenv("GEMINI_API_KEY")
    if not key: raise RuntimeError("Set GEMINI_API_KEY in integration/.env before indexing or searching.")
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=key)
    vectors: list[list[float]] = []
    for item in texts:
        if mode == "RETRIEVAL_DOCUMENT":
            title, _, body = item.partition("\n")
            content = f"{title} | text: {body.strip()}"
        else:
            content = f"task: search result | query: {item}"
        response = client.models.embed_content(model=EMBEDDING_MODEL, contents=content,
            config=types.EmbedContentConfig(output_dimensionality=768))
        if not response.embeddings or not response.embeddings[0].values:
            raise RuntimeError("Embedding API returned an empty embedding.")
        vectors.append(list(response.embeddings[0].values))
    return vectors

def ingest_document(path: Path, category: str, force: bool = False) -> dict:
    path = path.resolve()
    if not path.is_relative_to(SOURCE_ROOT.resolve()): raise ValueError("Only files inside the approved knowledge source directory may be indexed.")
    if path.suffix.lower() not in SUPPORTED: raise ValueError(f"Unsupported document format: {path.suffix}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rel = path.relative_to(SOURCE_ROOT.resolve()).as_posix()
    client = _client()
    collection = client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    existing = collection.get(where={"source": rel}, include=["metadatas"])
    if existing["ids"] and not force and existing["metadatas"] and existing["metadatas"][0].get("content_hash") == digest:
        return {"source": rel, "status": "unchanged", "chunks": len(existing["ids"])}
    text_pages = _extract(path)
    chunks = _chunks(path, category, text_pages, _document_title(path, text_pages))
    if not chunks: raise ValueError("No readable text was extracted from the document.")
    vectors = _embed([chunk.text for chunk in chunks], "RETRIEVAL_DOCUMENT")
    ids = [hashlib.sha256(f"{rel}\0{digest}\0{index}".encode()).hexdigest() for index in range(len(chunks))]
    metas = [{**chunk.metadata, "content_hash": digest, "indexed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} for chunk in chunks]
    # Stage new version first. Old vectors remain usable unless the full embed+upsert succeeded.
    collection.upsert(ids=ids, documents=[c.text for c in chunks], metadatas=metas, embeddings=vectors)
    stale = [item for item in existing["ids"] if item not in set(ids)]
    if stale: collection.delete(ids=stale)
    return {"source": rel, "status": "indexed", "chunks": len(ids), "content_hash": digest}

def ingest_all(force: bool = False) -> list[dict]:
    results = []
    for category, names in APPROVED_DOCUMENTS.items():
        for name in names:
            path = SOURCE_ROOT / name
            try:
                results.append(ingest_document(path, category, force))
            except Exception as exc:
                results.append({"source": name, "status": "failed", "error": str(exc)[:500]})
    _write_status(results)
    return results

def _write_status(results: list[dict]) -> None:
    target = KB / "processed_documents" / "ingestion_status.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    import json
    target.write_text(json.dumps({"updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "results": results}, indent=2), encoding="utf-8")

def status() -> dict:
    try:
        collection = _client().get_collection(COLLECTION_NAME)
        count = collection.count()
        docs = collection.get(include=["metadatas"])
        sources = {}
        for item in docs.get("metadatas") or []:
            source = item.get("source", "unknown")
            sources[source] = {"category": item.get("category"), "title": item.get("title"), "content_hash": item.get("content_hash"), "indexed_at": item.get("indexed_at"), "chunks": sources.get(source, {}).get("chunks", 0) + 1}
        state_file = KB / "processed_documents" / "ingestion_status.json"
        state = {}
        if state_file.is_file():
            try:
                import json
                state = json.loads(state_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                state = {}
        results = state.get("results", [])
        return {"vector_status": "connected", "retrieval_status": "ready" if count else "empty", "indexed_documents": len(sources), "indexed_chunks": count, "embedding_model": EMBEDDING_MODEL, "last_ingestion": state.get("updated_at"), "failed_ingestions": sum(1 for row in results if row.get("status") == "failed"), "documents": list(sources.values())}
    except Exception as exc:
        return {"vector_status": "unavailable", "retrieval_status": "unavailable", "indexed_documents": 0, "indexed_chunks": 0, "embedding_model": EMBEDDING_MODEL, "error": str(exc)[:300]}

def search(query: str, category: str | None = None, model_name: str | None = None, top_k: int | None = None) -> dict:
    query = query.strip()
    if not query: return {"results": [], "sources": [], "status": "empty_query"}
    started = time.perf_counter()
    try:
        collection = _client().get_collection(COLLECTION_NAME)
    except Exception:
        return {"results": [], "sources": [], "status": "knowledge_base_empty"}
    if collection.count() == 0: return {"results": [], "sources": [], "status": "knowledge_base_empty"}
    vector = _embed([query], "RETRIEVAL_QUERY")[0]
    where = None
    if category in {"model_documentation", "evaluation_reports", "technical_documentation", "operational_procedures", "mall_information"}:
        where = {"category": category}
    if model_name:
        model_terms = {"smart parking": "parking", "parking": "parking", "fire": "fire", "crowd": "crowd", "sales": "sales", "recommendation": "recommendation", "waste": "waste"}
        term = model_terms.get(model_name.lower())
        if term:
            # Search embeds the model name too; source-level filters are applied below to avoid false claims.
            pass
    k = max(1, min(int(top_k or os.getenv("RAG_TOP_K", "5")), 10))
    candidate_k = min(max(k * 4, 12), collection.count())
    raw = collection.query(query_embeddings=[vector], n_results=candidate_k, where=where,
                           include=["documents", "metadatas", "distances"])
    candidates, seen_files = [], set()
    threshold = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.55"))
    stopwords = {"the", "and", "for", "does", "what", "with", "from", "about", "does", "have", "this", "that", "are", "how", "which", "tell", "please", "explain", "يعني", "ايه", "إيه", "هل", "من", "في", "على", "عن", "ده", "دي", "بيعمل", "اي", "ما", "هي", "هو", "و", "ال", "موديل", "نموذج", "اشرح"}
    query_terms = {term.casefold() for term in re.findall(r"[\w]+", query, flags=re.UNICODE) if len(term) > 2 and term.casefold() not in stopwords}
    for doc, meta, distance in zip(raw["documents"][0], raw["metadatas"][0], raw["distances"][0]):
        similarity = 1.0 - float(distance)
        if similarity < threshold: continue
        if model_name and model_name.lower() not in (meta.get("title", "") + " " + meta.get("source", "") + " " + meta.get("section", "") + " " + doc).lower():
            # Let related generic project docs through only for broad architecture questions.
            continue
        lexical_terms = {term.casefold() for term in re.findall(r"[\w]+", doc, flags=re.UNICODE)}
        lexical = len(query_terms & lexical_terms) / max(1, len(query_terms))
        fused = 0.82 * similarity + 0.18 * lexical
        source = {"document": meta.get("title"), "file": meta.get("source"), "section": meta.get("section"), "page": meta.get("page") or None}
        candidates.append((fused, {"text": doc, "source": source, "similarity": round(similarity, 4)}))
    # Return the best passage per source file so duplicate chunks cannot crowd out other evidence.
    rows = []
    for _, row in sorted(candidates, key=lambda item: item[0], reverse=True):
        source_file = row["source"]["file"]
        if source_file in seen_files: continue
        seen_files.add(source_file)
        rows.append(row)
        if len(rows) >= k: break
    citations = [row["source"] for row in rows]
    elapsed = round((time.perf_counter() - started) * 1000)
    log.info("knowledge retrieval complete: elapsed_ms=%s hits=%s category=%s", elapsed, len(rows), category or "all")
    return {"status": "ok" if rows else "no_relevant_documents", "results": rows, "sources": citations, "elapsed_ms": elapsed}
