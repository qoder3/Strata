"""Shared document prefix selection without a GPU, network or weights."""
import unittest
from pathlib import Path
from serve.server import ByteTokenizer, MockEngine, Service, ChatTemplate, StrataEngine


class DocumentPrefix(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok", max_context=32768), tok,
                           ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        self.svc.set_family("qwen4")
        self.doc = "record 123\n" * 1024

    def encode(self, texts, req):
        msgs = [{"role": "user", "content": t} for t in texts]
        ids, *_ = self.svc.prepare(msgs, None, {}, 128, req=req)
        return ids, (req.get("strata_prefix") or {}).get("tokens", 0)

    def test_joined(self):
        for tag in ("Question:", "Вопрос:"):
            text = self.doc + "\n\n" + tag
            req = {"strata_prefix": {"auto": True}}
            a, n = self.encode([text + " test?"], req)
            b, m = self.encode([text + " other?"], {"strata_prefix": {"auto": True}})
            self.assertGreaterEqual(n, 8192)
            self.assertEqual((n, a[:n]), (m, b[:m]))
            self.assertEqual(a, self.encode([text + " test?"], {})[0])
            self.assertIn(f"pin={n}", StrataEngine.sampling_keys(req).split())

    def test_config_and_override(self):
        texts = [self.doc, "new?"]
        self.assertEqual(self.encode(texts, {})[1], 0)
        self.svc.document_prefix = True
        self.assertGreater(self.encode(texts, {})[1], 8192)
        self.assertEqual(self.encode(texts, {"strata_prefix": None})[1], 0)
        self.assertEqual(self.encode(texts, {"strata_prefix": {"tokens": 99}})[1], 99)

    def test_fallback(self):
        self.svc.document_prefix = True
        req = {}
        for _ in range(2):
            self.assertEqual(self.encode(["small"], req)[1], 0)
        for texts in (["short","Q"], [self.doc], [self.doc+" paragraph\n\nplain text"],
                      [self.doc,"a","b"], [self.doc,"x"*2500], [self.doc,""]):
            self.assertEqual(self.encode(texts, {})[1], 0)
        with self.assertRaises(ValueError):
            self.encode(["test"], {"strata_prefix": {"auto": 1}})
        msgs = [{"role":"user", "content":self.doc}, {"role":"user","content":"?"}]
        ids = list(range(12000))
        for tools, img in [([{}], False), (None, True)]:
            self.assertEqual(self.svc.resolve_prefix({"auto":True}, msgs, tools, {}, ids, img), {})
        msgs[0]["role"] = "assistant"
        self.assertEqual(self.svc.resolve_prefix({"auto":True}, msgs, None, {}, ids), {})
        self.svc.set_family(None)
        self.assertEqual(self.encode([self.doc,"?"], {})[1], 0)
