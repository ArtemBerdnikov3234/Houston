import os
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from src.api.main import require_api_access


class ApiAuthTests(unittest.TestCase):
    def test_api_access_token_accepts_matching_bearer_token(self):
        with patch.dict(os.environ, {"API_ACCESS_TOKEN": "expected"}):
            require_api_access("Bearer expected")

    def test_api_access_token_rejects_missing_or_invalid_token(self):
        with patch.dict(os.environ, {"API_ACCESS_TOKEN": "expected"}):
            for authorization in (None, "Bearer wrong", "Basic expected"):
                with self.subTest(authorization=authorization):
                    with self.assertRaises(HTTPException) as error:
                        require_api_access(authorization)
                    self.assertEqual(error.exception.status_code, 401)

    def test_api_access_token_is_optional_for_local_development(self):
        with patch.dict(os.environ, {}, clear=True):
            require_api_access(None)


if __name__ == "__main__":
    unittest.main()
