
from langchain_ollama import ChatOllama  #ChatOllama : Creates a chat model that talks to a local Ollama server


class LLMClientError(RuntimeError):
    """Raised when the local LLM cannot generate a response."""


class BatteryLLMClient:
    """Client for communicating with the local Ollama model."""

    def __init__(
        self,
        model: str = "qwen2.5:1.5b",
        temperature: float = 0.0,
    ):
        self.model_name = model

        try:
            self.llm = ChatOllama(
                model=model,
                temperature=temperature,
            )
        except Exception as exc:
            raise LLMClientError(
                f"Could not initialize Ollama model '{model}'."
            ) from exc

    def generate(self, messages) -> str:
        """
        Send prepared prompt messages to Ollama.

        Returns the generated response as plain text.
        """

        try:
            response = self.llm.invoke(messages)

            content = response.content

            if not isinstance(content, str) or not content.strip():
                raise LLMClientError(
                    "The LLM returned an empty or invalid response."
                )

            return content.strip()

        except LLMClientError:
            raise

        except Exception as exc:
            raise LLMClientError(
                f"Failed to generate response using '{self.model_name}'."
            ) from exc
