"""Translate neutral image placeholders only at the DeepSeek boundary."""

from ..base import Model, Template


def _adapt(message):
    content = message.get("content")
    if not isinstance(content, list):
        return message
    parts = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}
        if part.get("type") == "image" else part
        for part in content
    ]
    return {**message, "content": parts}


class DeepSeekTemplate(Template):
    model = Model.DEEPSEEK
    user_marker = "<｜User｜>"
    image_marker = "<｜deepseek_image｜>"
    eos_marker = None
    extra_reserved = ("<｜Assistant｜>",)

    def render(self, messages, image_count, tools):
        order = []
        text = self.tokenizer.apply_chat_template(
            [_adapt(m) for m in messages], tokenize=False, add_generation_prompt=True,
            reasoning_effort=self.reasoning_effort, tools=tools,
            drop_thinking=False, image_order=order,
        )
        if order != list(range(image_count)):
            raise ValueError("image order does not match prompt")
        return text

    def user_tail(self, ids):
        tail = ids[ids.index(self.user):]
        if tail.count(self.user) != 1:
            raise ValueError("ambiguous user marker")
        return tail

    def tool_tail(self, ids):
        # A native tool group and the new user text can share the first user turn.
        return ids[ids.index(self.user):]
