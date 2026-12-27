"""The fake base owns scheduling mechanics. Our hooks must call it, not reimplement it."""

from collections import deque
from dataclasses import dataclass, replace
from enum import Enum, auto
from types import SimpleNamespace as NS
from unittest import TestCase

from inference.vllm_backend.scheduler import Interleave


class Status(Enum):
    RUNNING = auto()
    WAITING_FOR_STREAMING_REQ = auto()
    FINISHED_STOPPED = auto()


@dataclass
class Position:
    offset: int
    length: int


@dataclass
class Feature:
    mm_position: Position


@dataclass
class Chunk:
    prompt_token_ids: list
    mm_features: list
    sampling_params: object
    max_tokens: int


class Request:
    def __init__(self, revision=0, *, image=True, key="a", salt="salt"):
        self.request_id = "id"
        self.cache_salt = salt
        self.status = Status.RUNNING
        self.resumable = True
        self.sampling_params = NS(
            extra_args=dict(skydivelight_id=key, revision=revision, close=99),
            thinking_token_budget=8, max_tokens=24
        )
        self.max_tokens = 24
        self.streaming_queue = deque()
        self.output_token_ids = []
        self.prompt_token_ids = [1, 2] if not revision else [99, 80, 81, 82, 83]
        self.mm_features = [Feature(Position(2, 2))] if image and revision else []
        self.num_computed_tokens = len(self.prompt_token_ids) - 1
        self.num_in_flight_tokens = 0
        self.stop_reason = None

    @property
    def num_tokens(self):
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    def get_max_cache_hit_length(self, cap):
        return min(cap, self.num_tokens - 1)


class Base:
    has_mamba_layers = False
    max_model_len = 50

    def __init__(self):
        self.requests = {}

    def add_request(self, request):
        if request.request_id in self.requests:
            self.requests[request.request_id].streaming_queue.append(
                Chunk(request.prompt_token_ids, request.mm_features,
                      request.sampling_params, request.max_tokens) if request.resumable else None
            )
        else:
            self.requests[request.request_id] = request

    def _update_request_with_output(self, req, ids, is_stale=False):
        if is_stale:
            return [], False
        req.output_token_ids.extend(ids)
        req.num_computed_tokens += len(ids)
        return ids, 0 in ids or len(req.output_token_ids) >= req.max_tokens

    def _update_request_as_session(self, req, update):
        req.prompt_token_ids.extend(req.output_token_ids[:-1])
        req.output_token_ids.clear()
        for item in update.mm_features:
            pos = item.mm_position
            req.mm_features.append(Feature(replace(pos, offset=req.num_tokens + pos.offset)))
        req.prompt_token_ids.extend(update.prompt_token_ids)
        req.sampling_params = update.sampling_params
        req.max_tokens = update.max_tokens
        return True


class FakeScheduler(Interleave, Base):
    num_sampled_tokens_per_step = 1


class InterleaveTests(TestCase):
    def setUp(self):
        self.scheduler = FakeScheduler()
        self.req = Request()
        self.scheduler.add_request(self.req)

    def emit(self, ids, *, stop, stale=False):
        actual, stopped = self.scheduler._update_request_with_output(self.req, ids, is_stale=stale)
        self.assertEqual(actual, [] if stale else ids)
        self.assertEqual(stop, stopped)

    def resume(self):
        chunk = self.req.streaming_queue.popleft()
        self.assertTrue(self.scheduler._update_request_as_session(self.req, chunk))
        self.req.status = Status.RUNNING
        return chunk

    def test_full_accepted_batch_and_offset_across_two_cuts(self):
        self.emit([7], stop=False)
        self.scheduler.add_request(Request(1))
        self.emit([8, 9, 10, 11], stop=True)
        first = self.resume()
        self.assertEqual(self.req.prompt_token_ids, [1, 2, 7, 8, 9, 10, 11, 99, 80, 81, 82, 83])
        self.assertEqual(self.req.mm_features[0].mm_position, Position(9, 2))
        self.assertEqual(first.mm_features[0].mm_position.offset, 2)
        self.assertEqual(self.req.max_tokens, 19)
        self.assertEqual(self.req.sampling_params.thinking_token_budget, 3)
        self.assertEqual(self.req.stop_reason, "skydivelight:continue:1")
        self.scheduler.add_request(Request(2))
        self.emit([14, 15], stop=True)
        self.resume()
        self.assertEqual(self.req.stop_reason, "skydivelight:continue:2")
        self.assertEqual(self.req.mm_features[1].mm_position, Position(16, 2))
        self.assertEqual(self.req.max_tokens, 17)
        self.assertEqual(self.req.sampling_params.thinking_token_budget, 1)
        self.emit([0], stop=True)
        self.assertIsNone(self.req.stop_reason)

    def test_text_and_frames_share_one_budget_even_after_exhaustion(self):
        for revision, (image, count, left) in enumerate((
            (False, 2, 6), (True, 1, 5), (True, 5, 0), (True, 1, 0),
        ), 1):
            self.scheduler.add_request(Request(revision, image=image))
            self.emit([4] * count, stop=True)
            self.resume()
            self.assertEqual(self.req.sampling_params.thinking_token_budget, left)
        self.assertEqual(self.req.max_tokens, 15)

    def test_no_mid_action_cut_even_across_speculative_close(self):
        self.scheduler.add_request(Request(1))
        self.emit([11, 99, 41], stop=False)
        self.emit([42, 43], stop=False)
        self.emit([0], stop=True)
        self.assertFalse(self.req.streaming_queue)
        self.assertIsNone(self.req.stop_reason)

    def test_eos_wins_over_pending_input(self):
        self.scheduler.add_request(Request(1))
        self.emit([11, 0], stop=True)
        self.assertFalse(self.req.streaming_queue)
        self.assertIsNone(self.req.stop_reason)

    def test_orphan_duplicate_out_of_order_cross_scope_and_late(self):
        other = FakeScheduler()
        other.add_request(Request(1))
        self.assertFalse(other.requests)
        for bad in (Request(0), Request(2), Request(1, key="b"), Request(1, salt="other")):
            self.scheduler.add_request(bad)
            self.assertFalse(self.req.streaming_queue)
        self.req.status = Status.WAITING_FOR_STREAMING_REQ
        self.scheduler.add_request(Request(1))
        self.assertFalse(self.req.streaming_queue)
        self.req.status = Status.RUNNING
        self.scheduler.add_request(Request(1))
        self.scheduler.add_request(Request(1))
        self.assertEqual(len(self.req.streaming_queue), 1)

    def test_native_untagged_and_sentinel(self):
        other = FakeScheduler()
        req = Request(key=None)
        other.add_request(req)
        other.add_request(Request(1, key=None))
        self.assertFalse(hasattr(req, "skydivelight"))
        self.assertEqual(other._update_request_with_output(req, [1]), ([1], False))
        end = Request()
        end.resumable = False
        self.scheduler.add_request(end)
        self.assertEqual(list(self.req.streaming_queue), [None])
        self.emit([1], stop=False)

    def test_capacity_checked_after_image_expansion(self):
        self.scheduler.max_model_len = 8
        self.scheduler.add_request(Request(1))
        self.emit([6], stop=False)
        self.emit([0], stop=True)
        self.assertIsNone(self.req.stop_reason)

    def test_deepseek_reserve_after_expansion_preserves_previous_revision(self):
        for reserve, limit, accepted in ((256, 264, False), (256, 265, True),
                                          (0, 9, True), (0, 8, False)):
            s = FakeScheduler()
            s.max_model_len = limit
            req = Request()
            req.sampling_params.extra_args["append_reserve_tokens"] = reserve
            s.add_request(req)
            s.add_request(Request(1))
            self.assertEqual(s._update_request_with_output(req, [4]), ([4], accepted))
            self.assertEqual(req.skydivelight.cutting, accepted)
            self.assertEqual(req.skydivelight.revision, 0)
            if not accepted:
                self.assertEqual(s._update_request_with_output(req, [0]), ([0], True))
                self.assertFalse(req.streaming_queue)
                self.assertIsNone(req.stop_reason)

    def test_stale_prefill_and_exhaustion(self):
        self.scheduler.add_request(Request(1))
        self.emit([14], stale=True, stop=False)
        self.emit([], stop=False)
        self.assertEqual(self.req.skydivelight.remaining, 24)
        self.emit([1] * 24, stop=True)
        self.assertIsNone(self.req.stop_reason)

    def test_recurrent_model_uses_only_fenced_prefix(self):
        s = self.scheduler
        s.has_mamba_layers = True
        freed = []
        s._free_request_blocks = lambda req: freed.append("blocks")
        s.encoder_cache_manager = NS(free=lambda req: freed.append("encoder"))
        s._pending_encoder_input_ids = {"id": {2}}
        s._inflight_prefills = {self.req}
        s._refresh_queued_workload = lambda req: freed.append("refresh")
        self.req.num_in_flight_tokens = 1
        s.add_request(Request(1))
        self.emit([4, 5, 6], stop=True)
        self.resume()
        self.assertEqual(freed, ["blocks", "encoder", "refresh"])
        self.assertEqual(self.req.num_computed_tokens, 0)
        self.assertEqual(self.req.prefix_cache_hit_limit, 3)
        self.assertFalse(s._inflight_prefills)
        self.assertFalse(s._pending_encoder_input_ids)
