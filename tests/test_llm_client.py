
import unittest
from unittest.mock import patch, MagicMock

from industrial_ai.llm_client import (
    BatteryLLMClient,
    LLMClientError,
)


class TestBatteryLLMClient(unittest.TestCase):

    @patch("industrial_ai.llm_client.ChatOllama")
    def test_client_initialization(self, mock_chat_ollama):
        client = BatteryLLMClient()

        mock_chat_ollama.assert_called_once_with(
            model="qwen2.5:1.5b",
            temperature=0.0,
        )

        self.assertEqual(client.model_name, "qwen2.5:1.5b")

    @patch("industrial_ai.llm_client.ChatOllama")
    def test_successful_response(self, mock_chat_ollama):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = " Battery SOH explanation. "

        mock_chat_ollama.return_value = mock_llm

        client = BatteryLLMClient()

        result = client.generate(["Test prompt"])

        self.assertEqual(result, "Battery SOH explanation.")
        mock_llm.invoke.assert_called_once_with(["Test prompt"])

    @patch("industrial_ai.llm_client.ChatOllama")
    def test_empty_response_is_rejected(self, mock_chat_ollama):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = "   "

        mock_chat_ollama.return_value = mock_llm

        client = BatteryLLMClient()

        with self.assertRaises(LLMClientError):
            client.generate(["Test prompt"])

    @patch("industrial_ai.llm_client.ChatOllama")
    def test_model_invocation_failure(self, mock_chat_ollama):
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = ConnectionError("Ollama unavailable")

        mock_chat_ollama.return_value = mock_llm

        client = BatteryLLMClient()

        with self.assertRaises(LLMClientError):
            client.generate(["Test prompt"])


if __name__ == "__main__":
    unittest.main()
