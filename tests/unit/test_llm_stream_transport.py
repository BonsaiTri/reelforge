import io
import json
import unittest
from unittest.mock import patch

from reelforge.engine.llm import LLM, LLMError, Provider


class FakeResponse(io.BytesIO):
    def __init__(self, data, ct="text/event-stream"):
        super().__init__(data)
        self.headers = {"Content-Type": ct}

def _sse(*lines):
    return b"".join(ln.encode() + b"\n\n" for ln in lines)

class TestStreamTransport(unittest.TestCase):
    def setUp(self):
        self.p = Provider(name="t", base_url="http://fake:1234", model="demo")
        self.llm = LLM(providers=[self.p], stream=True, discover=False)
        self.msgs = [{"role": "user", "content": "hi"}]

    def test_success_sse(self):
        body = _sse('data: {"choices":[{"delta":{"content":"hello"}}]}',
                     'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
                     "data: [DONE]")
        with patch("urllib.request.urlopen", return_value=FakeResponse(body)) as m:
            r = self.llm.chat(self.msgs, attempt_provider=self.p)
        self.assertEqual(r.text, "hello")
        req = m.call_args[0][0]
        self.assertTrue(json.loads(req.data)["stream"])
        self.assertIn("text/event-stream", req.get_header("Accept"))

    def test_success_json_with_mime(self):
        d = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        with patch("urllib.request.urlopen",
                   return_value=FakeResponse(json.dumps(d).encode(),
                                             "application/json; charset=utf-8")):
            r = self.llm.chat(self.msgs, attempt_provider=self.p)
        self.assertEqual(r.text, "ok")

    def test_success_json_no_mime_non_stream(self):
        llm = LLM(providers=[self.p], stream=False, discover=False)
        d = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        with patch("urllib.request.urlopen", return_value=FakeResponse(json.dumps(d).encode(), "")):
            r = llm.chat(self.msgs, attempt_provider=self.p)
        self.assertEqual(r.text, "ok")

    def test_error_envelope_with_choices(self):
        d = {"error": {"message": "fail"}, "choices": [{"message": {"content": "x"}}]}
        with patch("urllib.request.urlopen",
                   return_value=FakeResponse(json.dumps(d).encode(), "application/json")):
            with self.assertRaises(LLMError):
                self.llm.chat(self.msgs, attempt_provider=self.p)

    def test_non_dict_first_choice(self):
        d = {"choices": ["bad"]}
        with patch("urllib.request.urlopen",
                   return_value=FakeResponse(json.dumps(d).encode(), "application/json")):
            with self.assertRaises(LLMError):
                self.llm.chat(self.msgs, attempt_provider=self.p)

    def test_partial_sse_no_done(self):
        body = _sse('data: {"choices":[{"delta":{"content":"PRIVATE-NOT-FOR-LOG"}}]}')
        with patch("urllib.request.urlopen", return_value=FakeResponse(body)) as m:
            with self.assertRaises(LLMError) as ctx:
                self.llm.chat(self.msgs, attempt_provider=self.p)
            self.assertNotIn("PRIVATE-NOT-FOR-LOG", str(ctx.exception))
            self.assertEqual(m.call_count, 1)

    def test_mid_read_oserror(self):
        body = _sse('data: {"choices":[{"delta":{"content":"partial"}}]}')
        resp = FakeResponse(body)
        resp.readline = lambda *a, **k: (_ for _ in ()).throw(OSError("conn reset"))
        with patch("urllib.request.urlopen", return_value=resp) as m:
            with self.assertRaises(LLMError):
                self.llm.chat(self.msgs, attempt_provider=self.p)
            self.assertEqual(m.call_count, 1)

if __name__ == "__main__":
    unittest.main()
