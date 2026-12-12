"""Opt-in long prefill events for Strata Metal. No GPU needed."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from serve.server import anthropic_events, openai_chunks
from strata_cli.launch.harness import Target, codex_file


class Reading:
    stream_progress_events = True
    engine = SimpleNamespace(progress=(4096, 400000), reused=1024, progress_ms=15320)

    def model_for(self, req):
        return "local"

    def run(self, *args, **kwargs):
        for _ in range(4):
            yield "ping", None
        yield "done", {"finish": "stop", "completion_tokens": 0}


class TestProgress(unittest.TestCase):
    def chat(self, svc=None, **options):
        with patch("serve.server.time.monotonic", side_effect=[0, 10, 16, 16, 17, 32, 32]):
            return list(openai_chunks(svc or Reading(), {"stream": True, **options}, [1], True, None, 16, None))

    def test_paced_progress_with_one_role(self):
        chunks = [c for c in self.chat() if c]
        self.assertEqual(sum("role" in c["choices"][0]["delta"] for c in chunks), 1)
        pp = [c for c in chunks if "prompt_progress" in c]
        self.assertEqual(len(pp), 2)
        self.assertTrue(all(c["choices"][0]["delta"] == {} for c in pp))

    def test_comments_when_disabled(self):
        svc = Reading()
        svc.stream_progress_events = False
        for items in (self.chat(svc), self.chat(return_progress=False), self.chat(stream=False)):
            self.assertFalse(any(c for c in items if c and "prompt_progress" in c))

    def test_anthropic_ping(self):
        with patch("serve.server.time.monotonic", side_effect=[0, 10, 16, 16, 17, 32, 32]):
            stream = anthropic_events(Reading(), {"stream": True}, [1], True, None, 16, None)
            self.assertEqual(next(stream)[0], "message_start")
            self.assertEqual([next(stream) for _ in range(4)], [None, ("ping", {"type": "ping"})] * 2)

    def test_client_template(self):
        for model, context, ms in [("Qwen4-35B", 524288, 2400000), ("Qwen4", 32768, 600000),
                                   ("Other", 524288, 600000)]:
            self.assertIn(f"stream_idle_timeout_ms = {ms}\n", codex_file(Target("http://localhost", "", model, context)))
