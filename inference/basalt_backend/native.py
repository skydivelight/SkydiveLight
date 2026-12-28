"""Single-owner Qwen4 pipe driver for the Windows Basalt 0.11.0 release."""

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager
from functools import cached_property
from io import BytesIO
import os
from pathlib import Path
import sys
from threading import Event, get_ident

from ..api import RGB
from ..models.base import Prompt


@contextmanager
def _release_paths(root: Path):
    """Basalt imports some of its tools and Python dependencies lazily."""
    packages = root / ".venv" / "Lib" / "site-packages"
    # serve.server and serve.engine.modelfile also prepend root and root/tools.
    paths = (str(root), str(root / "tools"), str(packages))
    before = {path: sys.path.count(path) for path in paths}
    try:
        sys.path[:0] = paths[:2]
        if packages.is_dir() and not before[str(packages)]:
            sys.path.append(str(packages))
        with ExitStack() as dlls:
            if os.name == "nt" and (root / "bin").is_dir():
                dlls.enter_context(os.add_dll_directory(root / "bin"))
            yield
    finally:
        for path, count in before.items():
            while sys.path.count(path) > count:
                sys.path.remove(path)


def _build_service(root: Path, config: Path, direct: bool):
    """Use the release's parser and model loader, without starting its HTTP service."""
    exe = (root / "bin" / "basalt.exe").resolve(strict=True)
    from serve import server

    if Path(server.__file__).resolve() != (root / "serve" / "server.py").resolve():
        raise RuntimeError("a different Basalt release is already imported")
    # Basalt resolves relative model paths against the config file's parent.
    args = ["--config", str(config), "--engine-bin", str(exe), "--totals-file", "off"]
    if direct:
        args += ["--ple-io", "direct"]
    try:
        settings = server.model_settings(server.build_parser(), args)
    except SystemExit as error:
        raise ValueError("invalid Basalt configuration") from error
    if len(settings) != 1:
        raise ValueError("expected exactly one Basalt model")
    options, used, file_args, extra = settings[0]
    if options.vision != "dynamic" or options.max_running != 1 or options.mock_engine:
        raise ValueError("expected dynamic vision, max-running=1 and a real Basalt engine")
    known = server.engine_flags_of(str(exe))
    plan = server.plan_of(options, file_args, extra)
    cfg = server.check_model(options, file_args, extra, used, known, plan)
    return server.build_model(options, cfg, server.LogBuffer(), False, known)


def _png(frame: RGB) -> bytes:
    from PIL import Image

    output = BytesIO()
    with Image.frombytes("RGB", (frame.width, frame.height), frame.pixels) as image:
        image.save(output, format="PNG", compress_level=0)
    return output.getvalue()


def _supports_named_media(root, vision):
    # This is the private MediaFile protocol of the dynamic 0.11.0 encoder.
    # Other releases, sidecars and the opt-in SVM1 handle cache use encode().
    if (getattr(vision, "in_engine", None) is not True
            or getattr(vision, "mode", None) != "dynamic"
            or getattr(vision, "media_cache", None) is not False
            or not callable(getattr(getattr(vision, "seen", None), "get", None))
            or not all(callable(getattr(vision, name, None))
                       for name in ("_gather", "_combine", "_unpin"))):
        return False
    inspect_build = getattr(sys.modules.get("serve.server"), "engine_build_of", None)
    build = inspect_build(str(root / "bin" / "basalt.exe")) if callable(inspect_build) else None
    return isinstance(build, dict) and build.get("version") == "0.11.0"


class _RetryImages(Sequence):
    """MediaFile.supply iterates *and* indexes all sources on a native cache miss."""

    def __init__(self, frames, pixels):
        self.frames = frames
        self.pixels = pixels

    @cached_property
    def jobs(self):
        return [("image", data, None) for data in self.pixels(self.frames)]

    def __len__(self):
        return len(self.frames)

    def __iter__(self):
        return iter(self.jobs)

    def __getitem__(self, index):
        return self.jobs[index]


class NativeDriver:
    """Open, iterate and close on one worker. Only the stop/cancel events cross threads."""

    _PNG_BUDGET = 64 << 20
    _MEDIA_KEYS = 4096  # Basalt 0.11.0 ReadMedia capacity. Retain names only.

    def __init__(self, root: Path, config: Path, *, direct: bool = False):
        self.root = Path(root).resolve()
        self.config = Path(config).resolve()
        self.direct = direct
        self.srv = None
        self.max_context = 0
        self.last: dict = {}
        self._owner = None
        self._active = None
        self._resources = ExitStack()
        self._pngs: OrderedDict[str, bytes] = OrderedDict()
        self._size = 0
        self._named_media = False
        self._media_keys: OrderedDict[str, str] = OrderedDict()

    def __enter__(self):
        if self._owner is not None:
            raise RuntimeError("Basalt driver already open")
        self._owner = get_ident()
        try:
            self._resources.enter_context(_release_paths(self.root))
            srv = self.srv = _build_service(self.root, self.config, self.direct)
            self._resources.callback(srv.engine.close)
            if srv.vision is not None:
                self._resources.callback(srv.vision.close)
            if srv.vision is None or srv.dialect.name != "qwen4":
                raise ValueError("expected a Qwen4 vision model")
            srv.ensure_loaded()
            if srv.engine.batch > 1 or not srv.engine.can_stop:
                raise ValueError("expected a single Basalt slot with STOP support")
            self.max_context = srv.engine.max_context
            self._vocab = len(srv.tok.tokens)
            self._pad, = srv.tok.encode("<|image_pad|>", parse_special=True)
            self._named_media = _supports_named_media(self.root, srv.vision)
            self.last = {}
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *exc):
        self.close()

    def _check_owner(self):
        if self._owner != get_ident():
            raise RuntimeError("open and use the Basalt driver on the same worker")

    def close(self):
        if self._owner is None:
            return
        self._check_owner()
        try:
            with self._resources:
                if self._active is not None:
                    self._active.close()
        finally:
            self._owner = self._active = self.srv = None
            self._pngs.clear()
            self._size = 0
            self._media_keys.clear()
            self._named_media = False

    def _pixels(self, frames: tuple[RGB, ...]) -> list[bytes]:
        data = []
        try:
            for frame in frames:
                if not isinstance(frame, RGB):
                    raise TypeError("expected an RGB frame")
                key = frame.cache_key("basalt-png")
                if key in self._pngs:
                    self._pngs.move_to_end(key)
                else:
                    self._pngs[key] = _png(frame)
                    self._size += len(self._pngs[key])
                data.append(self._pngs[key])
            return data
        finally:
            # Evict after the pass. With a long history, loading the oldest frame
            # first would otherwise evict the next one just before we read it.
            while self._size > self._PNG_BUDGET:
                self._size -= len(self._pngs.popitem(last=False)[1])

    def _encode(self, frames):
        vision = self.srv.vision
        if not self._named_media:
            return vision.encode(self._pixels(frames))

        # A frame sequence or a reusable prefix alone cannot identify pixels.
        # The local index never certifies a hit: only Basalt's first-token
        # acknowledgement puts an image into seen, and attach() clears it.
        keys, ready, missing = [], {}, {}
        for frame in frames:
            if not isinstance(frame, RGB):
                raise TypeError("expected an RGB frame")
            key = frame.cache_key("basalt-png")
            keys.append(key)
            if key in ready or key in missing:
                continue
            name = self._media_keys.get(key)
            known = vision.seen.get(name) if name is not None else None
            if known is None:
                missing[key] = frame
            else:
                ready[key] = known

        pins = []
        try:
            if missing:
                data = self._pixels(tuple(missing.values()))
                jobs = [("image", png, None) for png in data]
                ready.update(zip(missing, vision._gather(jobs, pins), strict=True))
            media = [ready[key] for key in keys]
            counts = [item.rows for item in media]
            for key, item in zip(keys, media):
                self._media_keys[key] = item.key
                self._media_keys.move_to_end(key)
            while len(self._media_keys) > self._MEDIA_KEYS:
                self._media_keys.popitem(last=False)
            # Keep the original order, including duplicate pictures, for retries.
            return vision._combine(_RetryImages(frames, self._pixels), media), counts
        finally:
            vision._unpin(pins)

    def generate(self, prompt: Prompt, max_tokens: int, sampling: dict,
                 stop: Event, cancel: Event) -> Iterator[int]:
        """Yield exact IDs through DONE, including the verified tail after a soft stop.

        For prefill, request one token and discard it. The native slot keeps the prompt.
        """
        self._check_owner()
        if self._active is not None:
            raise RuntimeError("Basalt slot is busy")
        self.last = {}
        if cancel.is_set():
            return
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("expected a positive token limit")
        if not prompt.ids or any(type(t) is not int or not 0 <= t < self._vocab
                                 for t in prompt.ids):
            raise ValueError("invalid Basalt prompt token IDs")
        if prompt.ids.count(self._pad) != len(prompt.images):
            raise ValueError("image marker count does not match the prompt")
        stream = self._generate(prompt, max_tokens, sampling, stop, cancel)
        self._active = stream
        try:
            yield from stream
        finally:
            if self._active is stream:
                self._active = None

    def _generate(self, prompt, max_tokens, sampling, stop, cancel):
        srv = self.srv
        ids = list(prompt.ids)
        try:
            media = None
            if prompt.images:
                # Keep every source available for a native MEDIA_NEEDED retry. Passing
                # the actual MediaFile/MediaManifest lets engine.generate do the retry.
                media, counts = self._encode(prompt.images)
                srv.embeddings.path = media
                if (media is None or len(counts) != len(prompt.images)
                        or any(type(n) is not int or n < 1 for n in counts)):
                    raise RuntimeError("invalid Basalt image embeddings")
                ids = srv._expand_images(ids, counts)
            if len(ids) + max_tokens > self.max_context:
                raise ValueError("Basalt context exceeded after image expansion")
            if cancel.is_set():
                return
            emitted = 0
            tokens = srv.engine.generate(ids, max_tokens, sampling, cancel,
                                         embeddings=media, stop_soon=stop)
            with closing(tokens):
                for token in tokens:
                    if token is None:  # native heartbeat
                        continue
                    if (not isinstance(token, int) or isinstance(token, bool)
                            or not 0 <= token < self._vocab or emitted >= max_tokens):
                        raise RuntimeError("invalid Basalt token stream")
                    emitted += 1
                    yield int(token)
            stats = dict(srv.engine.last)
            if not cancel.is_set() and stats.get("generated") != emitted:
                # On MEDIA_NEEDED after the first token, Basalt retries with the
                # already emitted IDs appended to the prompt. DONE covers the retry.
                replay = stats.get("prompt_tokens", len(ids)) - len(ids)
                if not (media is not None and 0 < replay < emitted
                        and stats.get("generated") == emitted - replay):
                    raise RuntimeError("incomplete Basalt token stream")
            self.last = stats
        finally:
            srv.drop_embeddings()
