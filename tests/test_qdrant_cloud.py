import os
import unittest
from unittest.mock import patch

from src.retrieval import qdrant_store


class QdrantCloudTests(unittest.TestCase):
    def test_qdrant_client_receives_cloud_api_key(self):
        with (
            patch.dict(os.environ, {"QDRANT_API_KEY": "test-key"}),
            patch("src.retrieval.qdrant_store.QdrantClient") as client,
        ):
            qdrant_store.get_client()

        client.assert_called_once_with(
            url=qdrant_store.QDRANT_URL,
            api_key="test-key",
            timeout=60,
        )


if __name__ == "__main__":
    unittest.main()
