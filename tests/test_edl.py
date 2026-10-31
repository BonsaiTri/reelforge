"""EDL validation and LLM JSON resilience.

These are the two places where a bad value is cheap to catch and expensive to miss:
the timeline that drives the render, and the parsing of whatever the model replied.
"""

from __future__ import annotations

import json
import unittest

from reelforge.edl import from_obj, outline
from reelforge.engine.llm import LLM, Provider, extract_json

SOURCE = {"path": "x.mp4", "duration": 600.0, "width": 1920, "height": 1080, "fps": 30.0}


def edl_obj(clips) -> dict:
    return {"source": SOURCE, "clips": clips}


class EdlValidation(unittest.TestCase):
    def test_accepts_a_sane_timeline(self) -> None:
        edl = from_obj(edl_obj([{"start": 10, "end": 20}, {"start": 100, "end": 115}]))
        self.assertEqual(len(edl.clips), 2)
        self.assertAlmostEqual(edl.duration, 25.0)

    def test_rejects_empty(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            from_obj(edl_obj([]))

    def test_rejects_overlap(self) -> None:
        with self.assertRaisesRegex(ValueError, "overlap"):
            from_obj(edl_obj([{"start": 10, "end": 20}, {"start": 15, "end": 25}]))

    def test_allows_touching_clips(self) -> None:
        edl = from_obj(edl_obj([{"start": 10, "end": 20}, {"start": 20, "end": 30}]))
        self.assertEqual(edl.duration, 20.0)

    def test_rejects_past_end_of_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "past the end"):
            from_obj(edl_obj([{"start": 590, "end": 700}]))

    def test_rejects_backwards_clip(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be after start"):
            from_obj(edl_obj([{"start": 30, "end": 20}]))

    def test_rejects_too_short(self) -> None:
        with self.assertRaisesRegex(ValueError, "shorter than"):
            from_obj(edl_obj([{"start": 10, "end": 10.3}]))

    def test_rejects_too_long(self) -> None:
        with self.assertRaisesRegex(ValueError, "longer than"):
            from_obj(edl_obj([{"start": 10, "end": 200}]))

    def test_rejects_missing_timestamps(self) -> None:
        with self.assertRaisesRegex(ValueError, "numeric"):
            from_obj(edl_obj([{"start": 10}]))

    def test_string_numbers_are_coerced(self) -> None:
        edl = from_obj(edl_obj([{"start": "10.5", "end": "20.25"}]))
        self.assertAlmostEqual(edl.clips[0].start, 10.5)

    def test_preserves_narrative_order(self) -> None:
        """The edit order is intentional; validation must not silently re-sort it."""
        edl = from_obj(edl_obj([{"start": 300, "end": 310}, {"start": 50, "end": 60}]))
        self.assertEqual([c.start for c in edl.clips], [300.0, 50.0])

    def test_roundtrip(self) -> None:
        edl = from_obj(edl_obj([{"start": 10, "end": 20, "why": "hook"}]))
        again = from_obj(json.loads(edl.to_json()))
        self.assertEqual(again.clips[0].why, "hook")

    def test_outline_renders(self) -> None:
        edl = from_obj(edl_obj([{"start": 10, "end": 20, "why": "hook"}]))
        self.assertIn("total (1 clips, 0 chapters)", outline(edl))


class JsonExtraction(unittest.TestCase):
    def test_bare_object(self) -> None:
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_fenced_block(self) -> None:
        self.assertEqual(extract_json('sure:\n```json\n{"a": 2}\n```\ndone'), {"a": 2})

    def test_chatty_preamble(self) -> None:
        self.assertEqual(extract_json('Here you go! {"a": 3} Hope that helps.'), {"a": 3})

    def test_array(self) -> None:
        self.assertEqual(extract_json("noise [1, 2, 3] tail"), [1, 2, 3])

    def test_braces_inside_strings(self) -> None:
        text = '{"quote": "he said } then {", "n": 1}'
        self.assertEqual(extract_json(text)["n"], 1)

    def test_escaped_quote(self) -> None:
        text = r'{"quote": "a \" brace } here", "n": 2}'
        self.assertEqual(extract_json(text)["n"], 2)

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            extract_json("   ")

    def test_no_json_raises(self) -> None:
        with self.assertRaises(ValueError):
            extract_json("I cannot help with that.")


class RepairLoop(unittest.TestCase):
    """A model that answers badly once must be corrected, not trusted."""

    def test_invalid_then_valid(self) -> None:
        replies = ["not json at all", '```json\n{"ok": true}\n```']
        llm = LLM(providers=[Provider("fake", "http://127.0.0.1:9", model="m")])

        calls = {"n": 0}

        def fake_chat(messages, **kw):
            from reelforge.engine.llm import Result

            i = calls["n"]
            calls["n"] += 1
            return Result(text=replies[i], provider="fake", model="m")

        llm.chat = fake_chat  # type: ignore[assignment]
        out = llm.json([{"role": "user", "content": "give me json"}], attempts=3)
        self.assertTrue(out["ok"])
        self.assertEqual(calls["n"], 2)

    def test_validator_rejection_is_retried(self) -> None:
        replies = ['{"clips": []}', '{"clips": [{"start": 1, "end": 5}]}']
        llm = LLM(providers=[Provider("fake", "http://127.0.0.1:9", model="m")])
        calls = {"n": 0}

        def fake_chat(messages, **kw):
            from reelforge.engine.llm import Result

            i = calls["n"]
            calls["n"] += 1
            return Result(text=replies[i], provider="fake", model="m")

        def validate(obj):
            if not obj.get("clips"):
                raise ValueError("EDL needs a non-empty 'clips' array")
            return obj

        llm.chat = fake_chat  # type: ignore[assignment]
        out = llm.json([{"role": "user", "content": "x"}], validate=validate, attempts=3)
        self.assertEqual(len(out["clips"]), 1)
        self.assertEqual(calls["n"], 2)

    def test_truncated_reply_retries_with_a_bigger_budget(self) -> None:
        """finish_reason="length" is a budget problem, not a bad answer.

        Regression: a real run cut the JSON off mid-string, `extract_json`
        failed, and the repair loop spent an entire extra ~2 minute generation
        telling the model to "fix" JSON that was never malformed.
        """
        from reelforge.engine.llm import Result

        llm = LLM(providers=[Provider("fake", "http://127.0.0.1:9", model="m")])
        budgets: list[int] = []

        def fake_chat(messages, **kw):
            budgets.append(kw.get("max_tokens"))
            if len(budgets) == 1:
                return Result(
                    text='{"hook": "abc", "clips": [{"start": 0,',
                    provider="fake",
                    model="m",
                    finish_reason="length",
                )
            return Result(
                text='{"hook": "abc", "clips": [{"start": 0, "end": 3}]}',
                provider="fake",
                model="m",
                finish_reason="stop",
            )

        llm.chat = fake_chat  # type: ignore[assignment]
        out = llm.json([{"role": "user", "content": "x"}], attempts=3, max_tokens=4096)
        self.assertEqual(out["hook"], "abc")
        self.assertEqual(budgets, [4096, 8192])

    def test_malformed_reply_still_repairs(self) -> None:
        """finish_reason "stop" with bad JSON must NOT be treated as truncation."""
        from reelforge.engine.llm import Result

        llm = LLM(providers=[Provider("fake", "http://127.0.0.1:9", model="m")])
        replies = ["not json", '{"ok": true}']
        budgets: list[int] = []

        def fake_chat(messages, **kw):
            budgets.append(kw.get("max_tokens"))
            return Result(
                text=replies[len(budgets) - 1], provider="fake", model="m", finish_reason="stop"
            )

        llm.chat = fake_chat  # type: ignore[assignment]
        out = llm.json([{"role": "user", "content": "x"}], attempts=3, max_tokens=4096)
        self.assertTrue(out["ok"])
        self.assertEqual(budgets, [4096, 4096])

    def test_gives_up_loudly(self) -> None:
        from reelforge.engine.llm import LLMError, Result

        llm = LLM(providers=[Provider("fake", "http://127.0.0.1:9", model="m")])
        llm.chat = lambda messages, **kw: Result(text="nope", provider="fake", model="m")  # type: ignore[assignment]
        with self.assertRaises(LLMError):
            llm.json([{"role": "user", "content": "x"}], attempts=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
