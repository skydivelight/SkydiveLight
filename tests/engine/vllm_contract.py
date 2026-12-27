"""Optional CPU-side V1 contract check. Use a Linux environment with vLLM installed.

Exercise the real request handlers without allocating a model or a KV pool.
The request and its multimodal features are intentionally small stand-ins.
"""

from dataclasses import dataclass
from types import SimpleNamespace as NS
import unittest

from vllm.v1.request import RequestStatus

from inference.vllm_backend.native import StreamingScheduler
from inference.models import Model
from inference.vllm_backend.boundary import unpack
from tests.engine.public_fixtures import Bytes, tokens, wire


class ProbeScheduler(StreamingScheduler):
    def __init__(self):
        self.requests = {}
        self.spec_decode_metrics_level = "none"
        self.max_model_len = 128
        self.has_mamba_layers = False
        self.hash_block_size = 16
        self.collect_stats = False
        self.connector = self.ec_connector = self.queued_workload_tally = None
        self.num_waiting_for_streaming_input = 0
        self.dropped_streaming_updates = []

    def _enqueue_waiting_request(self, request):
        pass

    def _tokenizer(self):
        return Bytes()

    @property
    def num_sampled_tokens_per_step(self):
        return 1


@dataclass
class Pos:
    offset: int
    length: int


@dataclass
class Feature:
    mm_position: Pos


class Request:
    def __init__(self, rev, *, reset=False, image=False):
        self.request_id = "probe"
        self.resumable = True
        self.arrival_time = 0.0
        self.cache_salt = "one"
        self.status = RequestStatus.RUNNING
        self.prompt_token_ids = [1, 2] if rev == 0 else [90, 91, 92, 93]
        self.num_prompt_tokens = len(self.prompt_token_ids)
        self._all_token_ids = self.prompt_token_ids.copy()
        self._output_token_ids = []
        self.output_token_ids = self._output_token_ids
        self.mm_features = [Feature(Pos(1, 2))] if image else []
        self.max_tokens = 16
        self.stop_reason = None
        self.num_computed_tokens = self.num_prompt_tokens
        self.num_output_placeholders = self.num_in_flight_tokens = 0
        self.block_hashes = []
        self.pooling_params = None
        self.sampling_params = NS(
            extra_args=dict(skydivelight_id="id", revision=rev, close=90, reset_on_frame=reset),
            thinking_token_budget=8, max_tokens=16, min_tokens=0, eos_token_id=0,
            repetition_detection=None, stop_token_ids_set=set()
        )

    @property
    def num_tokens(self):
        return len(self._all_token_ids)

    @property
    def num_output_tokens(self):
        return len(self._output_token_ids)

    def append_output_token_ids(self, token):
        self._output_token_ids.append(token)
        self._all_token_ids.append(token)

    def update_block_hashes(self):
        pass

    def get_prefix_cache_hit_limit(self):
        return None


class NativeContract(unittest.TestCase):
    def test_qwen_pending_before_first_output_preserves_prompt_and_inflight(self):
        for size in (1, 4):
            s, r = ProbeScheduler(), Request(0)
            r.sampling_params.extra_args["qwen_tool_end"] = 96
            s.add_request(r)
            s.add_request(Request(1, image=True))
            r.num_output_placeholders = size + 2
            r.num_in_flight_tokens = 2
            r.num_computed_tokens += size - 1 + 2
            self.assertEqual(s._update_request_with_output(r, [10] * size), ([], True))
            self.assertEqual(r.num_output_placeholders, 2)
            self.assertFalse(s._handle_stopped_request(r))
            self.assertEqual(r._all_token_ids, [1, 2, 90, 91, 92, 93])
            self.assertEqual(r.prompt_token_ids, r._all_token_ids)
            self.assertEqual((r.num_computed_tokens, r.num_stale_output_tokens), (1, 2))
            self.assertEqual((r.sampling_params.thinking_token_budget, r.max_tokens), (8, 16))
            self.assertEqual(r.mm_features[0].mm_position.offset, 3)

    def test_qwen_close_in_middle_keeps_one_action_and_drops_speculative_tail(self):
        s, r = ProbeScheduler(), Request(0)
        s.max_model_len = 4096
        r.max_tokens = r.sampling_params.max_tokens = 512
        r.sampling_params.extra_args.update(profile=Model.QWEN.value, begin=98, close=99, eos=95,
                                           opens=[97], qwen_tool_end=96, stream_names=[], end_user=94)
        s.add_request(r)
        head, _ = wire(Model.QWEN, "click", "x", "1")
        previous = [21, 99, *tokens(head)]
        r.num_computed_tokens += len(previous) - 1
        self.assertFalse(s._update_request_with_output(r, previous)[1])
        s.add_request(Request(1, image=True))
        r.num_output_placeholders = 6
        r.num_in_flight_tokens = 2
        r.num_computed_tokens += 6
        self.assertEqual(s._update_request_with_output(r, [22, 96, 97, 23]), ([22, 96], True))
        self.assertFalse(s._handle_stopped_request(r))
        self.assertEqual(r.prompt_token_ids, [1, 2, *previous, 22, 96, 91, 92, 93])
        self.assertEqual(r.prompt_token_ids, r._all_token_ids)
        self.assertEqual(r.mm_features[0].mm_position.offset, len(previous) + 4)
        self.assertEqual(r.max_tokens, 16)
        self.assertEqual(unpack(r.stop_reason)[1].kind, "public")

    def test_public_type_edit_keeps_accepted_tail_and_places_new_image(self):
        self._check_tool_cut("type('abc", "type", 2**62)

    def test_expired_observation_does_not_close_an_unfinished_pointer_command(self):
        self._check_tool_cut("move(15", None, 2**62)
        self._check_tool_cut("move(15", "discarded", 1)

    def _check_tool_cut(self, command, kind, deadline):
        for model in Model:
            s = ProbeScheduler()
            s.max_model_len = 4096
            r = Request(0)
            r.max_tokens = r.sampling_params.max_tokens = 2048
            r.sampling_params.extra_args.update(
                begin=98, close=99, opens=[97] if model is Model.QWEN else [],
                eos=95, profile=model.value, end_user=94, stream_names=["js"],
            )
            s.add_request(r)
            proposal = Request(1, image=True)
            proposal.sampling_params.extra_args["deadline_ns"] = deadline
            proposal.prompt_token_ids = [99, 95, 80, 81, 82, 94, 98]
            proposal.mm_features = [Feature(Pos(2, 2))]
            s.add_request(proposal)
            head, _ = wire(model, "js", "code", command)
            ids = [21, 99, *tokens(head)]
            r.num_output_placeholders = len(ids)
            r.num_computed_tokens += len(ids) - 1
            if kind is None:
                self.assertFalse(s._update_request_with_output(r, ids.copy())[1])
                self.assertTrue(r.streaming_queue)
                continue
            self.assertTrue(s._update_request_with_output(r, ids.copy())[1])
            self.assertFalse(s._handle_stopped_request(r))
            revision, edit = unpack(r.stop_reason)
            self.assertEqual((revision, edit.kind), (1, kind))
            self.assertEqual(r._all_token_ids, [1, 2, *ids, *edit.apply(proposal.prompt_token_ids)])
            self.assertEqual(r.mm_features[0].mm_position.offset, 4 + len(ids) + edit.shift)
            self.assertEqual(r.sampling_params.thinking_token_budget, 7)
            self.assertFalse(s.dropped_streaming_updates)

    def test_resume_accepted_batch_with_inflight_placeholders(self):
        for batch in (1, 4, 6):
            for reset in (True, False):
                s = ProbeScheduler()
                r = Request(0, reset=reset)
                s.add_request(r)
                s.add_request(Request(1, reset=reset, image=True))
                accepted = list(range(10, 10 + batch))
                r.num_output_placeholders = batch + 2
                r.num_computed_tokens += batch - 1 + 2
                r.num_in_flight_tokens = 2
                ids, stopped = s._update_request_with_output(r, accepted.copy())
                self.assertEqual(ids, accepted)
                self.assertTrue(stopped)
                self.assertFalse(s._handle_stopped_request(r))
                self.assertEqual(r.stop_reason, "skydivelight:continue:1")
                self.assertEqual(r._all_token_ids, [1, 2, *accepted, 90, 91, 92, 93])
                self.assertEqual(list(r.prompt_token_ids), r._all_token_ids)
                self.assertEqual(r.mm_features[0].mm_position.offset, 3 + batch)
                self.assertEqual(r.num_computed_tokens, 1 + batch)
                self.assertEqual(r.max_tokens, 16 - batch)
                # Even an extra flag on the upstream request cannot replenish a turn.
                self.assertEqual(r.sampling_params.thinking_token_budget, 8 - batch)
                self.assertEqual(r.num_stale_output_tokens, 2)
                self.assertFalse(s.dropped_streaming_updates)

    def test_resume_natural_eos_with_new_budget_and_absolute_image_position(self):
        s = ProbeScheduler()
        r = Request(0)
        r.sampling_params.extra_args.update(continuous=True, eos=0)
        s.add_request(r)
        r.num_output_placeholders = 3
        r.num_computed_tokens += 2
        self.assertEqual(s._update_request_with_output(r, [4, 0, 6]), ([4, 0], True))
        self.assertFalse(s._handle_stopped_request(r))
        self.assertEqual(s.num_waiting_for_streaming_input, 1)
        nxt = Request(1, image=True)
        nxt.sampling_params.extra_args.update(continuous=True, logical_turn=1, revision=0,
                                               resume_after=4, eos=0)
        nxt.sampling_params.thinking_token_budget = 5
        s.add_request(nxt)
        self.assertEqual((r.status, s.num_waiting_for_streaming_input), (RequestStatus.WAITING, 0))
        self.assertEqual(r._all_token_ids, [1, 2, 4, 0, 90, 91, 92, 93])
        self.assertEqual(r.prompt_token_ids, r._all_token_ids)
        self.assertEqual(r.mm_features[0].mm_position.offset, 5)
        state = r.skydivelight
        self.assertEqual((state.turn, state.spent, state.budget), (1, 0, 5))
        self.assertIsNone(r.stop_reason)

    def test_eos_discards_pending_update(self):
        s = ProbeScheduler()
        r = Request(0)
        s.add_request(r)
        s.add_request(Request(1))
        r.num_output_placeholders = 3
        r.num_computed_tokens += 2
        ids, stopped = s._update_request_with_output(r, [4, 0, 6])
        self.assertTrue(stopped)
        self.assertEqual(ids, [4, 0])
        self.assertFalse(s._handle_stopped_request(r))
        self.assertEqual(r.status, RequestStatus.WAITING_FOR_STREAMING_REQ)
        self.assertEqual(r.skydivelight.revision, 0)
        self.assertEqual(r._all_token_ids, [1, 2, 4, 0])


class NativeImageCount(unittest.TestCase):
    def test_resume_counts_cache_entries_without_separate_ceiling(self):
        from pathlib import Path
        from PIL import Image
        from vllm.config.multimodal import MultiModalConfig
        from vllm.multimodal.parse import MultiModalDataParser
        from vllm.multimodal.processing.context import BaseProcessingInfo

        from inference.vllm_backend.engine import engine_options

        class Info(BaseProcessingInfo):
            def get_supported_mm_limits(self):
                return {"image": None}

            def get_data_parser(self):
                return MultiModalDataParser()

        frame = Image.new("RGB", (256, 256))
        for model in Model:
            limit = engine_options(model, Path.cwd())["limit_mm_per_prompt"]
            cfg = MultiModalConfig(limit_per_prompt=limit)
            info = Info(NS(get_mm_config=lambda: cfg))
            for n in (999, 1000, 1001, 2048):
                parsed = info.parse_mm_data({"image": [None] * (n - 1) + [frame]})
                self.assertEqual(len(parsed["image"]), n)


class NativeSampling(unittest.TestCase):
    def test_normalization(self):
        from vllm import SamplingParams

        from inference.api import Sampling
        for requested in (
            Sampling(False),
            Sampling(True, seed=617, max_tokens=16, thinking=4, temperature=0.72,
                     top_p=0.87, top_k=7, min_p=0.02, repetition_penalty=1.02,
                     presence_penalty=0.1, frequency_penalty=0.15),
            Sampling(False, temperature=0, min_p=0.2),
            Sampling(True, temperature=0.001),
        ):
            native = SamplingParams(**requested.sampler())
            for name, expected in requested.effective().sampler().items():
                self.assertEqual(getattr(native, name), expected, name)


if __name__ == "__main__":
    unittest.main()
