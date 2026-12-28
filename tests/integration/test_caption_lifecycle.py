"""Exercise both model envelopes through IPC, Harness and the display reducer."""
from dataclasses import replace
import json
from unittest import TestCase
from unittest.mock import Mock

from client.app._display import Display
from inference.api import Delta, StreamPolicy
from inference.ipc.wire import unpack_event, write_event
from inference.models import Model
from inference.models.output import Output
from server.actions.desktop import Desktop
from shared.protocol.captions import merge_caption
from shared.wire import decode, encode
from tests.engine.public_fixtures import reader, tokens, wire
from tests.server.fakes import GRANT, SCOPE, view
from tests.server.test_actions import command, TIMED_PROFILE, EXTENDED


class CaptionLifecycle(TestCase):
    def deliver(self, fragment):
        link = Mock()
        write_event(link, fragment)
        event = unpack_event(link.write.call_args.kwargs)
        self.assertEqual(event, fragment)
        try:
            routes = self.desk.routes(event, view(10), GRANT)
        except ValueError as error:
            result = self.desk.reject_program(event, error=error)
        else:
            result = [cmd for route in routes for cmd in self.desk.plan(route, view(10), GRANT, 0)]
        overlay, = result
        self.assertEqual(overlay.kind, "caption")
        return decode(encode(overlay))

    def preview(self, model):
        self.desk = Desktop(SCOPE, options=EXTENDED, profile=TIMED_PROFILE)
        self.parser = Output(reader(model, streams=StreamPolicy(("js",))), {"js"}, None)
        head, _ = wire(model, "js", "code", "say('Sent")
        first, = self.parser.feed(Delta("req", 0, 10, (99, *tokens(head)), 0, None))
        self.first = first
        self.display = Display(GRANT, clock=lambda: 0.)
        self.prefix = self.deliver(first)
        self.display.post(self.prefix)
        self.assertEqual(self.display.read().captions, ("Sent",))

    def test_only_matching_observation_cuts_freeze_the_prefix(self):
        for model in Model:
            for cut, finish in (("say", None), ("discarded", None), ("type", None),
                                (None, "stop"), (None, "length")):
                with self.subTest(model=model, cut=cut, finish=finish):
                    self.preview(model)
                    end, = self.parser.feed(Delta("req", 0, 10, (), 1, finish, cut))
                    self.assertEqual(end.phase, "interrupted")
                    event = self.deliver(end)
                    kept = cut == "say"
                    data = json.loads(event.payload_json)
                    self.assertEqual(data["phase"], "interrupted" if kept else "cancel")
                    self.assertEqual((data["snapshot"], data["text"]), ("", ""))
                    self.display.post(event)
                    self.assertEqual(self.display.read().captions, ("Sent",) if kept else ())
                    # Coalescing must not replay an unseen prefix or reopen the call.
                    queued = merge_caption(self.prefix, event)
                    unseen = Display(GRANT)
                    unseen.post(merge_caption(queued, self.prefix))
                    self.assertFalse(unseen.read().captions)

    def test_invalid_suffix_or_inconsistent_commit_retracts_the_preview(self):
        for model in Model:
            for case in ("invalid", "mismatch", "wrong_offset"):
                with self.subTest(model=model, case=case):
                    self.preview(model)
                    if case == "invalid":
                        end = replace(self.first, text="\r", offset=4)
                    elif case == "mismatch":
                        end = replace(command("say('Failed')"), call_id=self.first.call_id,
                                      stream="say", offset=4)
                    else:
                        end = replace(self.first, phase="interrupted", observation_cut=True,
                                      text="", offset=1)
                    event = self.deliver(end)
                    self.assertEqual(json.loads(event.payload_json)["phase"], "cancel")
                    self.display.post(event)
                    self.assertFalse(self.display.read().captions)
