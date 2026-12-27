"""Keep the native tool and reasoning template for Qwen4."""

import json

from ..base import Model, Template


class QwenTemplate(Template):
    model = Model.QWEN
    user_marker = "<|im_start|>"
    image_marker = "<|image_pad|>"
    eos_marker = "<|im_end|>"

    def render(self, messages, image_count, tools):
        # The Qwen template iterates a mapping. The Harness and DeepSeek use JSON strings.
        native = []
        for message in messages:
            if message.get("role") == "assistant" and message.get("tool_calls"):
                calls = []
                for call in message["tool_calls"]:
                    function = call["function"]
                    args = function["arguments"]
                    if isinstance(args, str):
                        args = json.loads(args)
                    if not isinstance(args, dict):
                        raise ValueError("expected an object for tool arguments")
                    calls.append(dict(call, function=dict(function, arguments=args)))
                message = dict(message, tool_calls=calls)
            native.append(message)
        return self.tokenizer.apply_chat_template(
            native, tokenize=False, add_generation_prompt=True,
            reasoning_effort=self.reasoning_effort,
            tools=tools, preserve_thinking=True,
        )

    def user_tail(self, ids):
        # Qwen templates may add an implicit system message. Keep only the user turn.
        marker = self._encode("<|im_start|>user\n")
        starts = [i for i, t in enumerate(ids)
                  if t == self.user and ids[i:i + len(marker)] == marker]
        if len(starts) != 1:
            raise ValueError("ambiguous Qwen update")
        return self._encode("\n") + ids[starts[0]:]

    def tool_tail(self, ids):
        # Drop the implicit system message only, keeping its newline and all tool results.
        if not ids or ids[0] != self.user or ids.count(self.eos) < 3:
            raise ValueError("unexpected Qwen tool history")
        return ids[ids.index(self.eos) + 1:]
