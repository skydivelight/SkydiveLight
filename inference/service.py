"""In-process implementation of the Engine contract. Remote transport is a separate concern."""

from .api import Capabilities, Sampling, SessionOptions
from .runtime.backend import Backend
from .runtime.session import Session


class LocalEngine:
    """Deployment injects a loaded backend and a fixed rank. The Harness owns neither."""

    def __init__(self, backend: Backend, *, rank: int = 0, defaults: SessionOptions = SessionOptions()):
        if type(rank) is not int or not 0 <= rank < backend.ranks:
            raise ValueError("invalid data-parallel rank")
        self._backend = backend
        self._rank = rank
        self._policy = defaults.streams
        self._defaults = defaults.apply(Sampling(), supports_reset=backend.capabilities.reset_on_frame)

    @property
    def defaults(self) -> Sampling:
        """Before greedy normalization, so each turn may change temperature independently."""
        return self._defaults

    @property
    def capabilities(self) -> Capabilities:
        return self._backend.capabilities

    def session(self, options: SessionOptions = SessionOptions()) -> Session:
        return Session(self._backend, rank=self._rank, defaults=self._defaults,
                       options=options.with_streams(options.streams.intersect(self._policy)))
