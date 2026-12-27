"""A deterministic synthetic backend for the real subprocess and socket tests."""

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

from inference.api import Capabilities, Content, Speculation, ToolFragment
from inference.ipc import Resident
from inference.models.base import Model, Prompt
from inference.runtime.backend import Sample


class Fixture:
    ranks = 2
    eos = 9
    begin, end = 7, 16

    @property
    def tokenizer(self):
        return self

    def decode(self, ids, *, skip_special_tokens):
        table = {10: "fixture thought", 16: "</think>", 42: "<say>你好", 9: "<eos>"}
        return "".join(table.get(i, str(i)) for i in ids)

    def __init__(self, model):
        self.template = self
        self.capabilities = Capabilities(
            True, False, model_id=model.value, parsed_events=True,
            early_tool_commit=True, stream_say=True, prefill_handoff=True, history_resume=True,
        )
        if model is Model.DEEPSEEK:
            self.ranks = 1

    def render_state(self, salt, rank):
        return None

    def initial(self, messages, images, tools):
        return Prompt(tuple(m["test"] for m in messages), images)

    def update(self, text, image):
        return Prompt((len(text),), (image,) if image else ())

    def continuation(self, results, text, image):
        if results and results[0]["content"]:
            raise ValueError("fixture requires empty result")
        return self.update(text, image)

    async def prefill(self, prompt, opts):
        return len(prompt.ids), opts.rank

    async def generate(self, prompts, request_id, opts):
        _, prompt, _ = await anext(prompts)
        n = prompt.ids[0] if len(prompt.ids) == 1 else 0
        yield Sample((10 + opts.rank,), None)
        if n in (1, 2, 3):
            revision, edit, receipt = await anext(prompts)
            receipt.sent()
            if n == 3:
                await asyncio.Event().wait()
            yield Sample((16,), "stop", revision)
            if n == 2:
                yield Sample((), "stop")
                return
            assert edit.images[0].pixels[-1] == 7
            yield Sample((42,), None)
        if n == 4:
            yield Sample((41,), None)
            await asyncio.Event().wait()
        if n == 5:
            raise RuntimeError("injected generation failure")
        if n == 6:
            yield Sample((42,), None)
        yield Sample((9,), "stop", speculation=Speculation(7, 6))

    def parser(self, tools, *, streams):
        return self

    def feed(self, delta):
        values = (delta.request_id, delta.revision, delta.frame_seq)
        if delta.token_ids == (42,):
            call = ToolFragment(*values, delta.request_id + "-0", "say", "delta", 0,
                                text="你好", stream="say")
            return call, replace(call, phase="commit", offset=2, text="",
                                 arguments_json='{"text":"你好"}')
        if delta.token_ids == (9,):
            return ()
        return (Content(*values, str(delta.token_ids[0])),)

    def reconcile(self, request_id, published):
        if published:
            assert [p.call_id for p in published] == [request_id + "-0"]


async def main():
    fixture = Fixture(Model[sys.argv[2]])
    service = Resident(fixture, lease="fixture", version="test1")
    if sys.argv[1] == "tls":
        from deployment.addresses import tls_context
        base = Path(sys.argv[3])
        context = tls_context(dict(ca=base / "ca.pem", certificate=base / "localhost",
                                   key=base / "localhost"))
        async with service.listen_tls("127.0.0.1", 0, context) as server:
            print(json.dumps([os.getpid(), server.sockets[0].getsockname()[1]]), flush=True)
            await asyncio.to_thread(sys.stdin.readline)
    elif sys.argv[1] == "loopback":
        server = await asyncio.start_server(service.accept, "127.0.0.1", 0)
        async with server:
            print(json.dumps([os.getpid(), server.sockets[0].getsockname()[1]]), flush=True)
            await asyncio.to_thread(sys.stdin.readline)
            await service.close()
    else:
        async with service.listen(Path(sys.argv[1])):
            print(json.dumps([os.getpid(), 0]), flush=True)
            await asyncio.to_thread(sys.stdin.readline)


if __name__ == "__main__":
    asyncio.run(main())
