"""Verify native probe accounting without importing Basalt or loading weights."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch


@skipUnless(find_spec("PIL"), "optional benchmark dependency")
class NativeProbe(TestCase):
    def setUp(self):
        from tools import basalt_native
        self.probe = basalt_native

    def test_only_latest_rendered_user_segment_is_appended(self):
        def encode(text, parse_special):
            self.assertTrue(parse_special)
            return {"<|im_start|>user\n": [2, 3], "</think><|im_end|>\n": [6, 7, 8]}[text]

        tok = SimpleNamespace(encode=encode)
        self.assertEqual(self.probe.suffix(tok, [9, 2, 3, 4, 5, 2, 3, 1, 1, 1, 5]),
                         [6, 7, 8, 2, 3, 1, 1, 1, 5])
        with self.assertRaises(ValueError):
            self.probe.suffix(tok, [9, 2, 3, 4])

    def test_partial_or_inconsistent_reuse_does_not_count(self):
        stats = dict(reused=596, resume=596, prompt_read=558, prompt_tokens=1154)
        self.assertTrue(self.probe.cache_match(stats, 564, 33, 557))
        for change in (dict(reused=564, resume=564, prompt_read=590),
                       dict(prompt_read=557), dict(resume=0), dict(prompt_tokens=1155)):
            self.assertFalse(self.probe.cache_match(stats | change, 564, 33, 557))

    def test_soft_stop_keeps_the_verified_tail_and_cleans_media(self):
        def generate(ids, cap, sampling, cancel, embeddings, stop_soon):
            yield None
            yield 10
            yield 11
            self.assertTrue(stop_soon.is_set())
            self.assertFalse(cancel.is_set())
            yield 12
            yield tail

        srv = Mock()
        srv.engine.max_context = 1024
        srv.engine.last = {"finish": "cancel", "generated": 4}
        srv.engine.generate = generate
        srv.tok.encode.return_value = [99]
        tail = 13
        output, stats, _ = self.probe.generate(srv, [1, 2], 16, cut=2)
        self.assertEqual(output, [10, 11, 12, 13])
        self.assertEqual(stats["extra"], 2)
        tail = 99
        with self.assertRaisesRegex(ValueError, "ended before"):
            self.probe.generate(srv, [1, 2], 16, cut=2)
        self.assertEqual(srv.drop_embeddings.call_count, 2)

    def test_tracking_pairs_only_change_the_first_image(self):
        with patch.object(self.probe, "sequence", return_value=(1, True)) as run, \
                patch.object(self.probe, "report"):
            self.probe.tracking(None)
        self.assertEqual(run.call_count, 12)
        for a, b in zip(run.call_args_list[::2], run.call_args_list[1::2]):
            before, after = a.args[3], b.args[3]
            self.assertEqual(before[1], after[1])
            self.assertEqual(before[0]["content"][1], after[0]["content"][1])
            self.assertNotEqual(before[0]["content"][0], after[0]["content"][0])
            self.assertEqual({a.args[4], b.args[4]}, {"LEFT", "RIGHT"})
