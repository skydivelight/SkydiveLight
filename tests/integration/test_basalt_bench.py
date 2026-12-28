"""Check the single-click benchmark without a server, GPU or input device."""

from importlib.util import find_spec
import json
import unittest

from inference.api import RGB
from server.actions.desktop import Desktop
from server.observation.display import Display
from shared.events import FrameRef


@unittest.skipUnless(find_spec("PIL"), "optional benchmark dependency")
class BasaltBench(unittest.TestCase):
    def setUp(self):
        from tools import basalt_bench as bench

        self.bench = bench
        display = Display(((0, 0, *bench.SOURCE),), "auto")
        ref = FrameRef(bench.GRANT.scope, 1, "test", 1, *bench.SOURCE)
        w, h = display.grid
        self.view = display.bind(ref, RGB(1, w, h, bytes(w * h * 3)))

    def plan(self, code, mode="tool", finish=None):
        if mode == "tool":
            call = {"id": "call", "type": "function", "function": {
                "name": "js", "arguments": json.dumps({"code": code})}}
            message = {"tool_calls": [call]}
        else:
            message = {"content": code}
        reason = finish or ("tool_calls" if mode == "tool" else "stop")
        reply = {"id": "req", "choices": [{"finish_reason": reason, "message": message}]}
        desktop = Desktop(self.bench.GRANT.scope, profile=self.bench.PROFILE)
        return self.bench.planned_click(reply, desktop, self.view, mode)

    def test_all_modes_map_through_the_padded_grid(self):
        self.assertEqual(self.plan("click(640,368)"), (1921, 1105))
        self.assertEqual(self.plan("click(500,500)", "point"), (1921, 1105))
        self.assertEqual(self.plan('{"action":"click","x":500,"y":500}', "json"), (1921, 1105))
        self.assertEqual(self.plan("```\nclick(379, 745)\n```", "point"),
                         self.plan("click(379,745)", "point"))

    def test_rejects_ambiguous_json_and_abstentions(self):
        for code in ('{"action":"wait","x":500,"y":500}',
                     '{"action":"click","x":1,"x":2,"y":3}',
                     '{"action":"click","x":true,"y":500}',
                     '{"action":"click","x":1001,"y":500}',
                     '{"action":"click","x":500,"y":1000}',
                     '{"action":"click","x":500,"y":500,"next":"key"}',
                     '[{"action":"click","x":500,"y":500}]'):
            with self.subTest(code=code), self.assertRaises(ValueError):
                self.plan(code, "json")
        with self.assertRaises(ValueError):
            self.plan('{"action":"click","x":1,"y":2}', "json", finish="length")

    def test_rejects_padding_multiple_actions_and_partial_replies(self):
        for mode, code in (("tool", "click(10,720)"), ("point", "click(500,1000)"),
                           ("point", "click(1001,0)"), ("tool", "move(2,2)"),
                           ("point", "```\nclick(1,2)\n```\nclick(3,4)"),
                           ("point", "```\nclick(1,2)\nkey('a')\n```"),
                           ("tool", "click(2,2); click(3,3)"), ("point", "click(2,2); key('a')")):
            with self.subTest(mode=mode, code=code), self.assertRaises(ValueError):
                self.plan(code, mode)
        for mode in ("tool", "point"):
            with self.assertRaises(ValueError):
                self.plan("click(1,2)", mode, finish="length")

    def test_stream_only_returns_a_complete_call_on_a_live_frame(self):
        from tools.basalt_stream import read_call

        def chunk(*parts, finish=None):
            data = {"choices": [{"delta": {"tool_calls": parts}, "finish_reason": finish}]}
            return b"data: " + json.dumps(data).encode()

        header = chunk({"index": 0, "id": "call", "type": "function", "function": {"name": "js"}})
        args = [chunk({"index": 0, "function": {"arguments": part}})
                for part in ['{"code":"click(', '640,368)"}']]
        end = [chunk(finish="tool_calls"), b"data: [DONE]"]
        call, count, _ = read_call([header, *args, *end])
        self.assertEqual(count, 2)
        self.assertEqual(call["function"]["arguments"], '{"code":"click(640,368)"}')
        self.assertIsNone(read_call([header, args[0]], supersede=True)[0])
        for lines in ([header, *args], [header, *args, end[1]], [*args, *end],
                      [header, header, *args, *end], [header, *args, chunk(finish="length"), end[1]]):
            with self.assertRaises(ValueError):
                read_call(lines)
