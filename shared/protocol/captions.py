"""Coalesce adjacent updates for a single display item, never across model inputs."""
from dataclasses import replace
import json

from ..events import Overlay


def merge_caption(previous, current):
    if (not isinstance(previous, Overlay) or not isinstance(current, Overlay)
            or previous.kind != "caption" or current.kind != "caption"
            or previous.basis != current.basis or previous.scope != current.scope):
        return None
    try:
        left, right = json.loads(previous.payload_json), json.loads(current.payload_json)
        if not isinstance(left, dict) or not isinstance(right, dict):
            return None
        if left.get("source") != right.get("source") or left.get("uid") != right.get("uid"):
            return None
        if right.get("source") == "say":
            # A late update must not replace a terminal still queued for display.
            return previous if left.get("phase") in ("commit", "cancel", "interrupted") else current
        right["text"] = left["text"] + right["text"]
        payload = json.dumps(right, ensure_ascii=False)
        return replace(current, payload_json=payload) if len(payload.encode()) <= 65536 else None
    except (ValueError, TypeError, KeyError, RecursionError):
        return None
