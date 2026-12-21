import unittest

from industrial_ai.prompts import (
    SYSTEM_PROMPT,
    HUMAN_PROMPT,
    build_battery_prompt,
)


class TestBatteryPrompt(unittest.TestCase):

    def test_prompt_template_is_created(self):
        prompt = build_battery_prompt()
        self.assertIsNotNone(prompt)

    def test_system_prompt_contains_critical_rules(self):
        prompt = SYSTEM_PROMPT.lower()

        self.assertIn("never calculate", prompt)
        self.assertIn(
            "do not claim that the battery is safe or unsafe",
            prompt,
        )
        self.assertIn("limitations", prompt)
        self.assertIn("insufficient_evidence", prompt)
        
    def test_human_prompt_accepts_report_context(self):
        self.assertIn("{report_context}", HUMAN_PROMPT)

    def test_prompt_contains_system_and_human_messages(self):
        prompt = build_battery_prompt()

        messages = prompt.format_messages(user_question="What does SOH mean?",report_context='{"battery_id": "B0006"}')

        self.assertEqual(len(messages), 2)
        self.assertIn("industrial battery", messages[0].content)
        self.assertIn("B0006", messages[1].content)


if __name__ == "__main__":
    unittest.main()
    
# python -m unittest tests.test_prompts -v