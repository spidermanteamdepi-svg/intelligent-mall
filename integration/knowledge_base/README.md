# Intelligent Mall Knowledge Base

This is a curated project-document index. Only files explicitly named in `mall_system/rag.py:APPROVED_DOCUMENTS` are copied here and indexed. Training datasets, raw images/video, operational prediction rows, and arbitrary repository files are excluded.

## Layout

- `source_documents/`: reviewed source documents grouped by technical, model, and evaluation topic.
- `processed_documents/ingestion_status.json`: most recent indexing results; contains file references and errors, not credentials.
- `chroma/`: persistent local ChromaDB vector data, generated at ingestion time and excluded from source control.

## Commands

From `integration/` with its virtual environment active:

```powershell
python ingest_knowledge.py --all
python ingest_knowledge.py --status
python ingest_knowledge.py --file model_documentation/smart_parking_readme.md
python ingest_knowledge.py --all --reindex
python evaluate_rag.py
```

Set `GEMINI_API_KEY` in `integration/.env`. Embeddings use the configurable official Gemini Embedding 2 model. Ingestion is separate from chat requests. Changed files are versioned by SHA-256; new chunks are embedded and stored before old chunks are removed.

To add a source, review/copy it into the appropriate folder and add its exact relative path to `APPROVED_DOCUMENTS`. `--file` indexes one approved source; `--reindex` forces embedding regeneration. `--remove` only removes indexed chunks for approved paths and never deletes originals.

The assistant uses RAG for verified documentation and existing read-only backend tools for saved live/system records. RAG citations are saved with chat messages and displayed under **Sources Used**. Retrieved passages are treated as untrusted quoted content.
