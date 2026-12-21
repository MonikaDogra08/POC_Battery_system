#This file has just one responsibility: deciding whether a question belongs to the application.


from industrial_ai.prompts import SCOPE_CLASSIFICATION_PROMPT


OUT_OF_SCOPE_MESSAGE = (
    "This question is outside my scope. I'm designed to help with "
    "battery health, battery performance, degradation, SOH, RUL, "
    "impedance, charging, discharging and related industrial battery "
    "topics. Please ask me a battery-related question, and I'll be "
    "happy to help!"
)


class BatteryScopeClassifier:
    """Classifies whether a user question belongs to battery intelligence."""

    def __init__(self, llm_client):
        self.llm_client = llm_client

    def is_in_scope(self, user_question: str) -> bool:
        """Return True for battery-related questions, otherwise False."""

        prompt = SCOPE_CLASSIFICATION_PROMPT.format(
            user_question=user_question
        )

        result = self.llm_client.generate(prompt).strip().upper()
        print(f"Scope classification for '{user_question}': {result}")

        if result == "IN_SCOPE":
            return True

        if result == "OUT_OF_SCOPE":
            return False

        raise ValueError(
            f"Unexpected scope classification: {result!r}"
        )
