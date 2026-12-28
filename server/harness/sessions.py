"""Keep one foreground model session paired with a private Codex CLI segment."""

import asyncio
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager

from inference.api import HistoryUnavailable, InferenceSession

from ..codex.session import SessionAgent, Standby
from ..codex.transport import CLI
from ..memory import Entry, Memory
from ..memory.history import pack


class SessionPair:
    """Own the current pair, one unpublished candidate and their teardown order."""

    def __init__(self, memory: Memory, cli: CLI, bridge_factory, task: str, declarations: Callable):
        self.memory, self.cli, self.bridge_factory = memory, cli, bridge_factory
        self.task, self.declarations = task, declarations
        self.tools = declarations()
        self.agent = self.standby = self.staging_turn = None
        self.segment = AsyncExitStack()
        self.memory.on_abandon = self._drop_standby
        self.receipt_limit = getattr(getattr(memory, "policy", None), "receipt_limit", 0)

    @asynccontextmanager
    async def lifetime(self, session: InferenceSession | None):
        self.session = session if session is not None else self.memory.engine.session(options=self.memory.options)
        try:
            async with asyncio.TaskGroup() as group, self.segment:
                self.group = group
                yield group
        finally:
            self._drop_standby()
            await self.memory.shutdown(self.session)

    async def begin(self, instruction: str):
        bridge = await self.segment.enter_async_context(self.bridge_factory(self.cli, instruction))
        declarations = [*self.declarations(), bridge.plan_tool]
        if self.agent is not None and declarations != self.tools:
            raise ValueError("CLI declarations changed during authorization")
        self.tools = declarations
        self.agent = SessionAgent(bridge)
        self.receipts_since_attempt = 0
        self.segment.push_async_callback(self.agent.close)

    async def end(self, text: str):
        await self.agent.bridge.finish(text, self.agent.account)
        await self.segment.aclose()

    def _needs_standby(self):
        # Warm one CLI for either kind of handoff. A memory candidate has priority.
        return self.memory.preparing or (
            self.receipt_limit and self.receipts_since_attempt >= max(1, self.receipt_limit - 4))

    def prepare(self):
        if self._needs_standby() and self.standby is None:
            self.standby = Standby(self.bridge_factory, self.cli, self.task)

    async def abort_candidate(self):
        if self.staging_turn:
            await self.staging_turn.cancel()
        await self.memory.discard()

    def _drop_standby(self):
        if self.standby is not None:
            standby, self.standby = self.standby, None
            self.memory.retire(standby)

    def _adopt(self, standby, agent):
        self.segment.push_async_callback(standby.resources.pop_all().aclose)
        self.agent = agent
        self.receipts_since_attempt = 0

    async def renew_receipts(self):
        """Finish a full CLI ledger before its next ticket requests native compaction.

        Only call after settle(). CLI compaction drops the required tools. The model
        can still be below its limit, e.g. while a memory candidate catches up.
        """
        if self.agent.account["total_tokens"] < self.cli.auto_compact_token_limit:
            if (self.receipt_limit and self.receipts_since_attempt >= self.receipt_limit
                    and not self.memory.preparing):
                await self._roll_receipts()
            return
        previous = self.agent
        fresh = Standby(self.bridge_factory, self.cli, self.task)
        try:
            agent = await fresh.prepare(previous)
            agent.context_base = previous.context_base + previous.account["total_tokens"]
            # Deliver the segment snapshot once, on the closing message. No old
            # desktop tickets or unverified receipts go into the next segment.
            await previous.bridge.finish("Receipt segment complete.", previous.account)
            await self.segment.aclose()
            self._adopt(fresh, agent)
        finally:
            await fresh.close()

    async def _roll_receipts(self):
        # A slow startup can wait until the next settled turn. The native token
        # limit above remains mandatory regardless of this optional optimization.
        if self.standby and not self.standby.ready.done():
            return
        previous = self.agent
        fresh, self.standby = self.standby or Standby(self.bridge_factory, self.cli, self.task), None
        try:
            try:
                async with asyncio.timeout(self.memory.handoff_timeout):
                    agent = await fresh.prepare(previous)
            except Exception:
                # Leave the active agent intact and avoid retrying every frame.
                self.receipts_since_attempt = 0
                return
            agent.context_base = previous.context_base + previous.account["total_tokens"]
            old = self.segment.pop_all()
            self._adopt(fresh, agent)
            self.group.create_task(self._retire_segment(old, previous, "Receipt segment complete."))
        finally:
            self.memory.retire(fresh)

    @staticmethod
    async def _retire_segment(old, agent, message="Context compacted."):
        try:
            async with old:
                await agent.bridge.finish(message, agent.account)
        except Exception:
            pass

    async def _candidate(self, staged, stack, valid):
        expected, candidate, ref = staged
        # Stage both resources while the original prompt, CLI and lease are still valid.
        standby, self.standby = self.standby, None
        if standby is None:
            standby = Standby(self.bridge_factory, self.cli, self.task)
        try:
            try:
                async with asyncio.timeout(self.memory.handoff_timeout):
                    turn = await stack.enter_async_context(self.memory.open_candidate(candidate, ref))
                    self.staging_turn = turn
                    async with asyncio.TaskGroup() as tasks:
                        begin = tasks.create_task(standby.prepare(self.agent))
                        read = tasks.create_task(turn.wait_started())
                    if not read.result():
                        raise ValueError("candidate ended before first token")
            except Exception as exc:
                self.memory.failure = type(exc).__name__
            else:
                if valid() and self.memory.activate(expected, candidate):
                    old = self.segment.pop_all()
                    old_agent = self.agent
                    self._adopt(standby, begin.result())
                    self.memory.retire(self.session)
                    self.session = candidate
                    self.group.create_task(self._retire_segment(old, old_agent))
                    return turn
            # No candidate content or command has been made public at this point.
            await stack.aclose()
            await self.memory.discard()
            return None
        finally:
            self.memory.retire(standby)

    @asynccontextmanager
    async def open(self, item: Entry, reference, results, valid: Callable[[], bool]):
        async with AsyncExitStack() as stack:
            staged = await self.memory.stage()
            turn = None
            if staged and valid():
                try:
                    turn = await self._candidate(staged, stack, valid)
                finally:
                    self.staging_turn = None
            if self.standby and not self._needs_standby():
                self._drop_standby()
            if not turn and reference and valid():
                try:
                    turn = await stack.enter_async_context(
                        self.session.resume(reference, item.prompt, image=item.image,
                                            tool_results=results))
                except HistoryUnavailable:
                    pass
            if not turn and valid():
                messages, images = pack(self.memory.with_instruction())
                turn = await stack.enter_async_context(
                    self.session.turn(messages, images=images, tools=self.tools))
            if turn and not valid():
                await turn.cancel()
                turn = None
            yield turn
