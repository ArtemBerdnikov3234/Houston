import os
import unittest
from unittest.mock import patch

from src.retrieval import qdrant_store


class QdrantCloudTests(unittest.TestCase):
    def test_qdrant_client_receives_cloud_api_key(self):
        with (
            patch.dict(os.environ, {"QDRANT_API_KEY": " \ttest-key \r\n"}),
            patch("src.retrieval.qdrant_store.QdrantClient") as client,
        ):
            qdrant_store.get_client()

        client.assert_called_once_with(
            url=qdrant_store.QDRANT_URL,
            api_key="test-key",
            timeout=60,
        )

    def test_qdrant_client_ignores_whitespace_only_api_key(self):
        with (
            patch.dict(os.environ, {"QDRANT_API_KEY": " \t\r\n"}),
            patch("src.retrieval.qdrant_store.QdrantClient") as client,
        ):
            qdrant_store.get_client()

        client.assert_called_once_with(
            url=qdrant_store.QDRANT_URL,
            api_key=None,
            timeout=60,
        )

    def test_fastembed_models_use_single_thread(self):
        with (
            patch("src.retrieval.qdrant_store.TextEmbedding") as text_embedding,
            patch("src.retrieval.qdrant_store.FastEmbedSparse") as sparse_embedding,
            patch("src.retrieval.qdrant_store.QdrantVectorStore"),
            patch("src.retrieval.qdrant_store.get_client"),
        ):
            qdrant_store.get_vector_store()

        text_embedding.assert_called_once_with(
            model_name=qdrant_store.DENSE_MODEL,
            cache_dir=qdrant_store.CACHE_DIR,
            threads=1,
        )
        sparse_embedding.assert_called_once_with(
            model_name=qdrant_store.SPARSE_MODEL,
            cache_dir=qdrant_store.CACHE_DIR,
            threads=1,
        )


if __name__ == "__main__":
    unittest.main()
