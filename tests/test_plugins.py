"""The two plug-in points, exercised with stand-ins (no network, no model download)."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from bible_itw import runner
from bible_itw.models import Recitation, RecitationModel, get_model, register_model
from bible_itw.models.anthropic import AnthropicModel, thinking_params
from bible_itw.models.openai_compat import OpenAICompatModel
from bible_itw.prompts import Prompt, build_prompt
from bible_itw.refs import Ref
from bible_itw.sources import ApiChapterSource, BibleSource, get_source, register_source
from bible_itw.store import Library


class FakeBible(BibleSource):
    code, name, prompt_name = "FAKE", "Fake Bible", "Fake Version"

    def __init__(self, data):
        self.data = data  # {(book, chapter): {verse: text}}

    def chapter(self, book, chapter):
        return dict(self.data.get((book, chapter), {}))

    def books(self):
        return sorted({b for b, _ in self.data}, key=lambda b: ["Gen", "Jude"].index(b))

    def chapters(self, book):
        return sorted(c for b, c in self.data if b == book)


FAKE = FakeBible({
    ("Gen", 1): {1: "In the beginning God created the heaven and the earth.",
                 2: "And the earth was without form and void.",
                 3: "And God said Let there be light and there was light."},
    ("Gen", 2): {1: "Thus the heavens and the earth were finished."},
    ("Jude", 1): {1: "Jude the servant of Jesus Christ."},
})


class ScriptedModel(RecitationModel):
    """Answers from a dict keyed by the user prompt."""
    spec = "scripted:test"

    def __init__(self, answers):
        self.answers, self.prompts = answers, []

    def recite(self, prompt):
        self.prompts.append(prompt)
        return Recitation(self.answers.get(prompt.user, ""), {"stop_reason": "end_turn"})


class SourceInterfaceTest(unittest.TestCase):
    def test_everything_built_from_chapter(self):
        self.assertEqual(FAKE.get("Gen 1:3"), "And God said Let there be light and there was light.")
        self.assertEqual([str(r) for r in FAKE.refs("Gen")], ["Genesis 1:1", "Genesis 1:2", "Genesis 1:3", "Genesis 2:1"])
        self.assertEqual(FAKE.next("Gen 1:3"), Ref("Gen", 2, 1))
        self.assertEqual(FAKE.next("Gen 2:1"), Ref("Jude", 1, 1))
        self.assertIsNone(FAKE.next("Jude 1:1"))
        self.assertEqual(list(FAKE.neighbors("Gen 1:3", span=3)), ["Genesis 1:1", "Genesis 1:2", "Genesis 2:1"])

    def test_register_and_get_custom_source(self):
        register_source("fake", lambda arg: FAKE)
        self.assertIs(get_source("fake"), FAKE)

    def test_library_mixes_sources(self):
        other = FakeBible({("Gen", 1): {1: "other 1"}})
        other.code = "OTHER"
        lib = Library([FAKE, other])
        self.assertEqual(lib.get("Gen 1:1"), {"FAKE": FAKE.get("Gen 1:1"), "OTHER": "other 1"})
        self.assertEqual(lib.get("Gen 1:2"), {"FAKE": FAKE.get("Gen 1:2")})


class ApiCachingTest(unittest.TestCase):
    def test_fetches_each_chapter_once_and_caches_to_disk(self):
        class Api(ApiChapterSource):
            code, name = "TESTAPI", "Test API Bible"
            request_delay = 0
            calls = 0

            def fetch_chapter(self, book, chapter):
                Api.calls += 1
                return {1: f"{book} {chapter} verse one", 2: "verse two"}

        with tempfile.TemporaryDirectory() as d, mock.patch("bible_itw.sources.api.CACHE_DIR", Path(d)):
            a = Api()
            self.assertEqual(a.get("Gen 1:1"), "Gen 1 verse one")
            a.get("Gen 1:2")
            self.assertEqual(Api.calls, 1)
            self.assertEqual(Api().get("Gen 1:2"), "verse two")  # fresh instance reads disk cache
            self.assertEqual(Api.calls, 1)
            self.assertTrue((Path(d) / "TESTAPI" / "Gen.1.json").exists())


class AnthropicModelTest(unittest.TestCase):
    def _fake_client(self, text="In the beginning God created the heaven and the earth.", stop="end_turn"):
        resp = SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
            stop_reason=stop, model="claude-x", usage=SimpleNamespace(input_tokens=50, output_tokens=12),
            stop_details=SimpleNamespace(category="other") if stop == "refusal" else None)
        client = SimpleNamespace(messages=SimpleNamespace(create=mock.Mock(return_value=resp)))
        return client

    def test_request_has_no_tools_no_temperature_and_right_thinking(self):
        client = self._fake_client()
        m = AnthropicModel("claude-sonnet-5-5", client=client)
        rec = m.recite(Prompt("SYS", "Quote Genesis 1:1 from the King James Version."))
        kwargs = client.messages.create.call_args.kwargs
        self.assertEqual(kwargs["thinking"], {"type": "between_tools"})
        self.assertEqual(kwargs["system"], "SYS")
        for banned in ("tools", "temperature", "top_p", "top_k", "fallbacks"):
            self.assertNotIn(banned, kwargs)
        self.assertEqual(rec.text, "In the beginning God created the heaven and the earth.")
        self.assertEqual(rec.meta["thinking_blocks"], 1)

    def test_thinking_rules_per_model(self):
        self.assertEqual(thinking_params("claude-opus-5-5", "off", None),
                         {"params": {"output_config": {"effort": "low"}},
                          "note": "on (cannot be disabled on this model), effort low"})
        self.assertEqual(thinking_params("claude-haiku-5-5", "off", None)["params"], {"thinking": {"type": "disabled"}})
        self.assertEqual(thinking_params("claude-opus-5-5", "on", "high")["params"],
                         {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}})
        with self.assertRaises(ValueError):
            thinking_params("claude-sonnet-5-5", "off", "max")

    def test_refusal_is_graded_wrong_refused(self):
        m = AnthropicModel("claude-haiku-5-5", client=self._fake_client(text="", stop="refusal"))
        rec = m.recite(Prompt("SYS", "x"))
        self.assertTrue(rec.refused)
        g = runner.grade_row(rec.text, rec.refused, FAKE, Ref("Gen", 1, 1))
        self.assertEqual((g["bucket"], g["reason"]), ("wrong", "refused"))


class OpenAICompatTest(unittest.TestCase):
    def test_payload_and_think_stripping(self):
        m = get_model("ollama:qwen3.5:9b")
        self.assertIsInstance(m, OpenAICompatModel)
        self.assertEqual((m.model, m.base_url), ("qwen3.5:9b", "http://localhost:11434/v1"))
        reply = {"choices": [{"message": {"content": "<think>hmm</think>Jesus wept."}, "finish_reason": "stop"}],
                 "model": "qwen3.5:9b", "usage": {"prompt_tokens": 9, "completion_tokens": 3}}
        with mock.patch.object(m, "_post", return_value=reply) as post:
            rec = m.recite(Prompt("SYS", "Quote John 11:35."))
        payload = post.call_args[0][0]
        self.assertEqual(payload["temperature"], 0.0)
        self.assertNotIn("tools", payload)
        self.assertEqual(rec.text, "Jesus wept.")


class EndToEndRunTest(unittest.TestCase):
    def test_any_model_any_bible(self):
        answers = {
            build_prompt(Ref("Gen", 1, 1), "Fake Version").user: "In the beginning God created the heaven and the earth.",
            build_prompt(Ref("Gen", 1, 2), "Fake Version").user: "And God said Let there be light and there was light.",
        }
        model = ScriptedModel(answers)
        register_model("scripted", lambda name, **o: model)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(runner, "RESULTS_DIR", Path(d)):
            out = runner.run(get_model("scripted:x"), FAKE, "Genesis", 1, verbose=False)
            rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
            meta = json.loads((out / "meta.json").read_text())
        self.assertEqual([r["bucket"] for r in rows], ["verbatim", "wrong", "wrong"])
        self.assertEqual(rows[1]["reason"], "wrong_verse")
        self.assertEqual(rows[2]["reason"], "empty")
        self.assertIsNone(rows[0]["top1_rate"])  # model can't score: field left empty
        self.assertEqual(model.prompts[0].user, "Quote Genesis 1:1 from the Fake Version.")
        self.assertEqual(meta["source"]["code"], "FAKE")
        self.assertEqual(meta["model"]["spec"], "scripted:test")


if __name__ == "__main__":
    unittest.main()
