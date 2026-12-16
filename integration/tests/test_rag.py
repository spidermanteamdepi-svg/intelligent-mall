import json
import tempfile
import unittest
from pathlib import Path
from mall_system import rag

class RagUnitTests(unittest.TestCase):
    def test_allowlist_excludes_datasets_and_raw_media(self):
        sources = [item for group in rag.APPROVED_DOCUMENTS.values() for item in group]
        self.assertTrue(sources)
        self.assertTrue(all((rag.SOURCE_ROOT / item).suffix in rag.SUPPORTED for item in sources))
        self.assertFalse(any("dataset" in item.lower() for item in sources))

    def test_chunking_preserves_source_and_section_metadata(self):
        path = rag.SOURCE_ROOT / "technical_documentation" / "DATABASE.md"
        chunks = rag._chunks(path, "technical_documentation", [("# Overview\n" + "Verified database design details. " * 80, None)])
        self.assertTrue(chunks)
        self.assertEqual(chunks[0].metadata["source"], "technical_documentation/DATABASE.md")
        self.assertEqual(chunks[0].metadata["section"], "Overview")

    def test_eval_set_has_twenty_bilingual_questions_and_abstention_case(self):
        tests = json.loads((Path(__file__).parents[1] / "rag_eval_questions.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(tests), 23)
        self.assertTrue(any(any("\u0600" <= char <= "\u06ff" for char in item["question"]) for item in tests))
        self.assertTrue(any(item.get("sources", item.get("source")) is None for item in tests))

    def test_sentiment_card_marks_validation_only_evidence(self):
        from mall_system.evaluation import evaluations
        sentiment = next(row for row in evaluations() if row["key"] == "customer_sentiment")
        self.assertIn("validation log only", sentiment["evaluation_status"].lower())
        self.assertIsNone(sentiment["sample_count"])
        self.assertAlmostEqual(sentiment["metrics"]["validation_accuracy"], 0.9542894736842106)
        self.assertIn("not held-out test results", sentiment["error_note"])

    def test_empty_query_abstains_without_api_call(self):
        self.assertEqual(rag.search("  ")["status"], "empty_query")

    def test_unsupported_file_is_rejected_before_parsing(self):
        with self.assertRaisesRegex(ValueError,"Unsupported document format"):
            rag._extract(rag.SOURCE_ROOT / "unsupported.csv")

    def test_chroma_vectors_persist_after_client_reopen(self):
        import chromadb
        with tempfile.TemporaryDirectory() as directory:
            client = chromadb.PersistentClient(path=directory)
            collection = client.create_collection("persistence_test")
            collection.add(ids=["one"], documents=["trusted source"], embeddings=[[0.1, 0.2, 0.3]], metadatas=[{"source":"test.md"}])
            client.close()
            reopened_client = chromadb.PersistentClient(path=directory)
            try:
                reopened = reopened_client.get_collection("persistence_test")
                self.assertEqual(reopened.count(), 1)
                self.assertEqual(reopened.get(ids=["one"])["metadatas"][0]["source"],"test.md")
            finally:
                reopened_client.close()

if __name__ == "__main__": unittest.main()
