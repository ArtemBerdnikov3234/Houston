import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.api import main as api_main
from src.api import pipeline
from src.rag.chain import HoustonRAG


class ApiPipelineTests(unittest.TestCase):
    def test_lifespan_avoids_duplicate_models_when_rag_chain_is_available(self):
        async def run_lifespan():
            async with api_main.lifespan(api_main.app):
                pass

        with (
            patch("src.api.main.pipeline.get_chain", return_value=object()),
            patch("src.api.main.pipeline.get_store") as get_store,
        ):
            asyncio.run(run_lifespan())

        get_store.assert_not_called()

    def test_lifespan_loads_fallback_store_without_rag_chain(self):
        async def run_lifespan():
            async with api_main.lifespan(api_main.app):
                pass

        with (
            patch("src.api.main.pipeline.get_chain", return_value=None),
            patch("src.api.main.pipeline.get_store") as get_store,
        ):
            asyncio.run(run_lifespan())

        get_store.assert_called_once_with()

    def test_ask_passes_filters_and_returns_rag_contexts(self):
        contexts = [{"text": "lesson text", "title": "Lesson"}]
        result = SimpleNamespace(
            answer="Grounded answer",
            context_documents=contexts,
            sources=[SimpleNamespace(url="https://example.test/lesson")],
        )
        chain = Mock()
        chain.ask.return_value = result

        with patch("src.api.pipeline.get_chain", return_value=chain):
            response = pipeline.ask("question", k=1, filters={"org_code": "JPL"})

        chain.ask.assert_called_once_with("question", filters={"org_code": "JPL"})
        self.assertEqual(response, {
            "mode": "rag",
            "answer": "Grounded answer",
            "contexts": contexts,
            "sources": ["https://example.test/lesson"],
        })

    def test_rag_response_keeps_retrieved_text_for_api_but_excludes_it_from_json(self):
        rag = object.__new__(HoustonRAG)
        rag.model = "test-model"
        document = SimpleNamespace(
            page_content="NASA lesson text",
            metadata={
                "lesson_id": 42,
                "title": "Lesson",
                "org_code": "JPL",
                "matched_sections": ["Recommendation"],
                "year": 2024,
                "url": "https://example.test/lesson",
            },
        )
        state = {
            "raw_answer": "Grounded answer",
            "documents": [document],
            "condense": {"condense_ms": 1, "usage": {}},
            "retrieval_timings": {"retrieval_ms": 2},
            "llm_ms": 3,
            "answer_usage": {},
            "context": "NASA lesson text",
            "question": "question",
            "standalone_question": "question",
        }
        checked = {
            "answer": "Grounded answer",
            "found": True,
            "sources": [],
            "context_sources": [],
            "invalid_citations": [],
        }

        with patch("src.rag.chain.process_answer", return_value=checked):
            response = rag._finalize(state)

        self.assertEqual(response.context_documents[0]["text"], "NASA lesson text")
        self.assertNotIn("context_documents", response.model_dump())


if __name__ == "__main__":
    unittest.main()
