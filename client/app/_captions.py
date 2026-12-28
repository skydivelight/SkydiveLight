"""Physical caption lines with offsets in the source text. No platform dependencies."""
from collections import deque

MIN_SECONDS = 2.8
MAX_SECONDS = 20
CHARS_PER_SECOND = 9
_CLOSING = "，。！？；：、）》】」』”’…,.!?;:)]}"
_OPENING = "（《【「『“‘([{"


def duration(rows):
    count = sum(len(text) for _, text in rows)
    return min(MAX_SECONDS, max(MIN_SECONDS, count / CHARS_PER_SECOND))


def paragraphs(text):
    offset = 0
    for row in text.split("\n"):
        yield offset, row
        offset += len(row) + 1


def tail(text, measure, width, lines=3):
    """Wrap once and retain source offsets so scrolling never replays old lines."""
    visible = deque(maxlen=lines)
    # A line holds at most 160 characters. Limit work on large single commits.
    offset = max(0, len(text) - 160 * lines)
    while offset < len(text):
        stop = text.find("\n", offset)
        if stop == -1:
            stop = len(text)
        low, high = offset, min(stop, offset + 160)
        while low < high:
            mid = (low + high + 1) // 2
            if measure(text[offset:mid].replace("\t", "    ")) <= width:
                low = mid
            else:
                high = mid - 1
        end = min(stop, max(low, offset + 1))
        if end < stop and (text[end] in _CLOSING or text[end].isascii() and text[end].isalnum()):
            boundary = text.rfind(" ", (offset + end) // 2, end)
            if boundary > offset:
                end = boundary
        # Move punctuation with its neighbour where both fit on one line.
        if end < stop and end > offset + 1 and (
                text[end] in _CLOSING or text[end - 1] in _OPENING):
            if measure(text[end - 1:end + 1]) <= width:
                end -= 1
        visible.append((offset, text[offset:end].replace("\t", "    ").rstrip()))
        offset = end
        while offset < stop and text[offset] in " \t":
            offset += 1
        if offset == stop and stop < len(text):
            offset += 1
    return tuple(visible)
