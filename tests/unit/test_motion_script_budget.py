import unittest
from unittest.mock import Mock

from reelforge.engine.motion import (
    generate_script,
)


class TestScriptBudget(unittest.TestCase):
    def _call(self, target_seconds):
        llm = Mock()
        generate_script("test prompt", llm, target_seconds=target_seconds)
        return llm.json.call_args.args[0]

    def test_8s_scene_count_and_char_target(self):
        msgs = self._call(8.0)
        user = msgs[-1]["content"]
        self.assertIn("exactly 3 scenes", user)
        self.assertIn("90 characters", user)

    def test_30s_scene_count_and_char_target(self):
        msgs = self._call(30.0)
        user = msgs[-1]["content"]
        self.assertIn("exactly 8 scenes", user)
        self.assertIn("394 characters", user)

    def test_system_prompt_no_mandatory_word_constraint(self):
        msgs = self._call(30.0)
        self.assertNotIn("8-18 words", msgs[0]["content"])


if __name__ == "__main__":
    unittest.main()


class TestThemeInjection(unittest.TestCase):
    def test_theme_reaches_user_prompt(self):
        llm = Mock()
        generate_script("tides", llm, target_seconds=30.0, theme="hand-drawn desert")
        user = llm.json.call_args.args[0][-1]["content"]
        self.assertIn("Theme and design direction: hand-drawn desert", user)

    def test_no_theme_no_line(self):
        llm = Mock()
        generate_script("tides", llm, target_seconds=30.0)
        user = llm.json.call_args.args[0][-1]["content"]
        self.assertNotIn("Theme and design direction", user)
