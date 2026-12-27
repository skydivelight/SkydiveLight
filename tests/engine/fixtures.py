import asyncio
from types import SimpleNamespace as NS

from inference.api import Capabilities, RGB
from inference.models import Model
from inference.vllm_backend.engine import sample_from


def image(seq):
    return RGB(seq, 256, 256, bytes(256 * 256 * 3))


def output(ids, finish=None, marker=None):
    return NS(token_ids=ids, finish_reason=finish, stop_reason=marker)


class Controlled:
    """An explicit test double. The reader can produce tokens before the consumer resumes."""

    ranks = 2

    def render_state(self, salt, rank):
        return None

    def __init__(self, model=Model.QWEN):
        self.capabilities = Capabilities(True, False, model_id=model.value)
        self.template = NS(model=model,
                           initial=lambda messages, images, tools: NS(images=images),
                           update=lambda text, image: (text, image))
        self.feed = asyncio.Queue()
        self.sent = asyncio.Queue()
        self.closed = asyncio.Event()

    async def generate(self, prompts, request_id, options):
        await anext(prompts)
        try:
            while True:
                item = await self.feed.get()
                if item == "send":
                    revision, pair, receipt = await anext(prompts)
                    receipt.sent()
                    await self.sent.put((revision, pair))
                elif item == "eof":
                    return
                elif isinstance(item, Exception):
                    raise item
                else:
                    yield sample_from(item)
        finally:
            self.closed.set()

    def send(self, *parts):
        for part in parts:
            self.feed.put_nowait(part)
