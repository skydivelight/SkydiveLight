"""Only a single request owns these revisions, public text and tool identifiers."""
from dataclasses import dataclass, field

from inference.api import ToolFragment, Update
from ..memory import Entry
from ..observation import Observation, View
from .inbox import render


def entry(item, opening=""):
    text = "\n".join(filter(None, (opening, render(item))))
    return Entry("user", text, item.view.image if item.view else None,
                 captured_ns=item.view.source.captured_ns if item.view else None,
                 confirmed=tuple(t.text for t in item.speech if t.kind == "final"))


@dataclass(frozen=True)
class Offered:
    original: Observation
    rendered: Observation
    view: View | None
    generation: int
    feedback_version: int
    update: Update | None = None


@dataclass(frozen=True, slots=True)
class TurnFailure:
    request_id: str
    stage: str
    error: str
    published: tuple[str, ...]


@dataclass(slots=True)
class TurnState:
    inputs: dict[int, Offered]
    output: dict[int, list[str]] = field(default_factory=dict)
    captions: dict[int, str] = field(default_factory=dict)
    commits: dict[str, ToolFragment] = field(default_factory=dict)
    partial: dict[str, ToolFragment] = field(default_factory=dict)
    observed: set[int] = field(default_factory=set)
    acted: bool = False

    def source(self, event) -> Offered | None:
        offered = self.inputs.get(event.revision)
        if offered is None or (offered.update and offered.update.status != "applied"):
            return None
        expected = offered.view.source.seq if offered.view else None
        return offered if event.frame_seq == expected else None

    def observed_revisions(self, result):
        """A later applied revision proves its silent committed prefix, never its timing."""
        applied = {r.revision for r in result.revisions if r.progress.status == "applied"}
        latest = max(applied, default=-1)
        for rev in result.revisions:
            offered = self.inputs.get(rev.revision)
            if offered is None or rev.frame_seq != (offered.view.source.seq if offered.view else None):
                raise ValueError("foreign terminal observation")
            if (rev.revision in applied or
                    (rev.progress.status == "committed_no_output" and rev.revision < latest)):
                yield rev.revision

    def outcomes(self, result, receipts):
        """Group CLI results in original observation order, even on interrupted turns."""
        by_revision = {}
        for receipt in receipts:
            by_revision.setdefault(receipt.tool.revision, []).append(receipt)
        statuses = {r.revision: r.progress.status for r in result.revisions} if result else {}
        for rev, offered in self.inputs.items():
            group = by_revision.get(rev, ())
            replies = []
            if rev in self.output or group:
                replies.append(Entry("assistant", "".join(self.output.get(rev, ())),
                                     tool_calls=tuple(r.tool for r in group)))
                replies.extend(Entry("tool", r.text, tool_call_id=r.tool.call_id) for r in group)
            yield rev, offered, statuses.get(rev, "unconfirmed"), replies
