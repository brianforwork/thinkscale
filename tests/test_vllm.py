import unittest
from io import BytesIO
from unittest.mock import Mock, patch

from thinkscale.backend_http import RemoteBackendError
from thinkscale.backend_vllm import VLLMBackend


class VLLMBackendTests(unittest.TestCase):
    def test_non_object_backend_reply_is_a_transport_error(self):
        with patch("thinkscale.backend_http.urlopen", return_value=BytesIO(b"[]")):
            with self.assertRaisesRegex(RemoteBackendError, "Expected a JSON object"):
                VLLMBackend("http://unused", "model").tokenize([])

    def setUp(self):
        self.backend = VLLMBackend("http://unused", "model")
        self.backend._call = Mock()

    def test_sends_exact_ids_and_preserves_billed_eos(self):
        self.backend._call.return_value = {
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            "choices": [{"prompt_token_ids": [8, 0, 9], "token_ids": [151645], "text": "", "finish_reason": "stop"}],
        }
        result = self.backend.generate([8, 0, 9], 5, 19)
        self.assertEqual(result["generated_tokens"], 1)
        self.assertFalse(result["backend_contract_violation"])
        self.backend._call.assert_called_once_with(
            "/v1/completions", prompt=[8, 0, 9], max_tokens=5, seed=19, n=1, stream=False,
            add_special_tokens=False, return_token_ids=True, temperature=0.7, top_p=0.95,
        )

    def test_flags_different_prompt_ids_even_when_counts_match(self):
        self.backend._call.return_value = {
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            "choices": [{"prompt_token_ids": [8, 7], "token_ids": [4], "text": "4", "finish_reason": "length"}],
        }
        result = self.backend.generate([8, 9], 1, 19)
        self.assertTrue(result["backend_contract_violation"])
        self.assertEqual((result["input_tokens"], result["generated_tokens"]), (2, 1))

    def test_missing_receipt_does_not_fabricate_usage(self):
        self.backend._call.return_value = {"choices": [{"text": "4", "finish_reason": "stop"}]}
        with self.assertRaisesRegex(RemoteBackendError, "terminal usage receipt"):
            self.backend.generate([8, 9], 1, 19)
        self.backend._call.assert_called_once()
