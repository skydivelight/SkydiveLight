"""Hooks into vLLM V1. Qwen4 can cut a verified batch before the next action."""

from copy import copy
from dataclasses import dataclass, replace
from time import monotonic_ns

from ..runtime.continuation import Edit
from .boundary import marker, new_reader, public_edit
from .feature_refs import RankImages


@dataclass(slots=True)
class _State:
    key: str
    close: int
    remaining: int
    budget: int
    revision: int = 0
    thinking: bool = True
    spent: int = 0
    cutting: bool = False
    cursor: int = 0
    reader: object | None = None
    edit: Edit = Edit()
    blocked: bool = False
    turn: int = 0
    parked: bool = False

    @classmethod
    def begin(cls, request):
        """Only a new logical turn replenishes BOTH budgets."""
        sampling = request.sampling_params
        args = sampling.extra_args
        return cls(args["skydivelight_id"], args["close"], request.max_tokens,
                   sampling.thinking_token_budget,
                   turn=args.get("logical_turn", 0))

    def append_budget(self, update):
        sampling = copy(update.sampling_params)
        sampling.thinking_token_budget = max(0, self.budget - self.spent)
        sampling.max_tokens = min(self.remaining, update.max_tokens)
        return sampling


class Interleave:
    """Mix into AsyncScheduler. Untagged vLLM requests use the upstream behavior."""

    def _hydrate(self, request, args):
        if "skydivelight_features" in args:
            if not hasattr(self, "_rank_images"):
                self._rank_images = RankImages(self.vllm_config.parallel_config.data_parallel_rank)
            self._rank_images.hydrate(request, args["skydivelight_features"])

    def add_request(self, request):
        args = getattr(request.sampling_params, "extra_args", None) or {}
        key = args.get("skydivelight_id")
        if not request.resumable:
            # Single-sample prefill shares the renderer. Untagged sentinels pass through.
            self._hydrate(request, args)
            return super().add_request(request)
        existing = self.requests.get(request.request_id)
        state = getattr(existing, "skydivelight", None)
        if not key and state is None:
            return super().add_request(request)
        revision = args.get("revision")
        turn = args.get("logical_turn", 0)
        if existing is None:
            if revision != 0 or turn != 0:
                return  # An orphaned append must never become an initial generation.
            self._hydrate(request, args)
            request.skydivelight = _State.begin(request)
        elif state is None or state.key != key or existing.cache_salt != request.cache_salt:
            return
        elif revision == 0 and turn == state.turn + 1:
            # Only a checked resume ticket can open a new turn. A late frame never can.
            if (not state.parked or existing.streaming_queue
                    or existing.status != type(existing.status).WAITING_FOR_STREAMING_REQ
                    or args.get("resume_after") != existing.num_tokens
                    or not existing.output_token_ids or existing.output_token_ids[-1] != args.get("eos")
                    or args.get("profile") != existing.sampling_params.extra_args.get("profile")
                    or existing.num_computed_tokens > existing.num_tokens - 1):
                self.dropped_streaming_updates.append(existing)
                return
        elif (turn != state.turn or revision != state.revision + 1 or existing.streaming_queue
              or existing.status == type(existing.status).WAITING_FOR_STREAMING_REQ
              or state.blocked):
            # No cut marker will be published. The reader retains the old revision.
            return
        return super().add_request(request)

    def _tokenizer(self):
        if hasattr(self, "_boundary_tokenizer"):
            return self._boundary_tokenizer
        from vllm.tokenizers import cached_tokenizer_from_config
        return cached_tokenizer_from_config(self.vllm_config.model_config)

    def _cut(self, request, state, update):
        if state.thinking:
            return Edit()
        args = request.sampling_params.extra_args
        if not args.get("profile") or state.blocked:
            return None
        # Only tokenize the open public segment, only while an update is pending.
        if state.reader is None:
            state.reader = new_reader(self._tokenizer(), args)
        try:
            for _ in state.reader.read(request.output_token_ids[state.cursor:]):
                pass
            state.cursor = len(request.output_token_ids)
            # This is a property of the pending observation, not of the previous segment.
            deadline = update.sampling_params.extra_args.get("deadline_ns")
            expired = None if deadline is None else monotonic_ns() >= deadline
            return public_edit(state.reader.tokenizer, args, state.reader, update.prompt_token_ids,
                               expired=expired)
        except ValueError:
            state.blocked = True
            return None

    def _update_request_with_output(self, request, new_token_ids, is_stale=False):
        state = getattr(request, "skydivelight", None)
        if state is not None and not is_stale:
            request.stop_reason = None
            close = request.sampling_params.extra_args.get("qwen_tool_end")
            if close is not None and new_token_ids and request.streaming_queue:
                pending = request.streaming_queue[0]
                if pending is not None and pending.prompt_token_ids and not state.blocked:
                    cut = self._qwen_boundary(request, state, pending, new_token_ids, close)
                    if cut is not None:
                        return cut
        ids, stopped = super()._update_request_with_output(request, new_token_ids, is_stale)
        if state is None or is_stale:
            return ids, stopped
        if stopped:
            args = request.sampling_params.extra_args
            state.parked = bool(args.get("continuous") and ids and ids[-1] == args.get("eos")
                                and not request.streaming_queue)
            request.streaming_queue.clear()
            return ids, True
        state.remaining -= len(ids)
        if state.thinking:
            before = next((i for i, token in enumerate(ids) if token == state.close), None)
            if before is not None:
                state.spent += before
                state.cursor = len(request.output_token_ids) - len(ids) + before
                state.thinking = False
            else:
                state.spent += len(ids)
        if not ids or not request.streaming_queue:
            return ids, False
        update = request.streaming_queue[0]
        if update is None or not update.prompt_token_ids or state.remaining <= 0:
            return ids, False
        # At this point the engine has expanded image placeholders to the real grid.
        reserve = request.sampling_params.extra_args.get("append_reserve_tokens", 0)
        if reserve and (request.num_tokens + len(update.prompt_token_ids)
                        + self.num_sampled_tokens_per_step + reserve > self.max_model_len):
            return ids, False
        edit = self._cut(request, state, update)
        if edit is None:
            return ids, False
        need = len(update.prompt_token_ids) + edit.shift + len(edit.notice)
        if request.num_tokens + need + self.num_sampled_tokens_per_step > self.max_model_len:
            return ids, False
        state.edit = edit
        state.cutting = True
        request.status = type(request.status).FINISHED_STOPPED
        return ids, True

    def _qwen_boundary(self, request, state, update, batch, close):
        """Only consume up to the first safe boundary. Never publish the discarded suffix."""
        edit = self._cut(request, state, update)
        if (edit is not None and edit.kind == "say" and batch and batch[0] == close
                and state.reader.buffer.rstrip().endswith(state.reader.syntax.end_call)):
            # A completed reply can coincide with the observation deadline.
            # Accept only its sampled terminator, never any token of the next call.
            take, edit = 1, Edit("public")
        elif edit is not None:
            take = 0
        elif close in batch and not state.blocked:
            # A tool was already open. Its closing token belongs to the old revision.
            take = batch.index(close) + 1
            edit = Edit("public")
        else:
            return None
        need = len(update.prompt_token_ids) + edit.shift + len(edit.notice)
        if (state.remaining <= take or request.num_tokens + take + need
                + self.num_sampled_tokens_per_step > self.max_model_len):
            return None
        skipped = len(batch) - take
        # vLLM has already removed rejected speculative drafts. Resolve just our suffix.
        if request.num_output_placeholders:
            request.num_output_placeholders -= skipped
        request.num_computed_tokens -= skipped
        ids = []
        if take:
            ids, stopped = super()._update_request_with_output(request, batch[:take])
            if stopped:
                request.streaming_queue.clear()
                return ids, True
            state.remaining -= len(ids)
        state.edit = edit
        state.cutting = True
        request.status = type(request.status).FINISHED_STOPPED
        return ids, True

    def _update_request_as_session(self, session, update):
        state = getattr(session, "skydivelight", None)
        if state is None:
            return super()._update_request_as_session(session, update)
        resume = state.parked and not state.cutting
        if not state.cutting and not resume:
            return False
        if resume:
            state = _State.begin(update)
        state.cutting = False
        # The native continuation discards the last sampled token as if it were EOS.
        # Ours is real output. Restore it once, BEFORE the user suffix and all MM spans.
        base = session.num_tokens
        if session.num_computed_tokens > base - 1:
            return False
        features = [
            replace(item, mm_position=replace(item.mm_position, offset=item.mm_position.offset + 1 + state.edit.shift))
            for item in update.mm_features or ()
        ]
        sampling = state.append_budget(update)
        # A pending observation may have won before the first sample. The upstream
        # hook trims one token from _all_token_ids even then. Match its prompt view.
        if session.output_token_ids:
            last = session.output_token_ids[-1]
        else:
            last = session.prompt_token_ids.pop()
            session.num_prompt_tokens -= 1
        amended = replace(
            update,
            prompt_token_ids=[last, *state.edit.apply(update.prompt_token_ids)],
            mm_features=features,
            sampling_params=sampling,
            max_tokens=sampling.max_tokens,
        )
        safe = max(0, session.num_computed_tokens - session.num_in_flight_tokens)
        if not super()._update_request_as_session(session, amended):
            return False
        if self.has_mamba_layers:
            # Speculative decode may have advanced mutable recurrent state. Only
            # reattach finalized prefixes after vLLM has fenced the old blocks.
            self._free_request_blocks(session)
            self.encoder_cache_manager.free(session)
            self._pending_encoder_input_ids.pop(session.request_id, None)
            self._inflight_prefills.discard(session)
            session.prefix_cache_hit_limit = session.get_max_cache_hit_length(safe)
            session.num_computed_tokens = 0
            session.shared_prefix_boundary = 0
            self._refresh_queued_workload(session)
        if resume:
            session.skydivelight = state
            session.stop_reason = None
            # The previous finish already exported the per-request counter. Use
            # a new object so a later logical turn cannot re-report those drafts.
            metrics = getattr(session, "spec_decode_metrics", None)
            if metrics is not None:
                session.spec_decode_metrics = type(metrics).new(self.num_spec_tokens)
            return True
        state.revision += 1
        session.stop_reason = marker(state.revision, state.edit)
        state.thinking = True
        state.reader = None
        state.cursor = 0
        state.edit = Edit()
        return True
