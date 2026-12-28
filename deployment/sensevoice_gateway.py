"""Multilingual CPU speech recognition over the desktop PCM protocol."""

import asyncio
from pathlib import Path

from server.speech.asr import SpeechSettings
from server.speech.gateway import Sentence
from .speech_gateway import serve_local


def make_decoder(weights: Path, threads: int):
    """Share a single CPU model. Each submitted PCM window gets a fresh stream."""
    if type(threads) is not int or threads < 1:
        raise ValueError("positive SenseVoice thread count required")
    model, tokens = weights / "model.int8.onnx", weights / "tokens.txt"
    for path in (model, tokens):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"missing or empty SenseVoice file: {path}")
    try:
        import numpy as np
        import sherpa_onnx
    except ImportError as exc:
        raise ImportError("SenseVoice requires sherpa-onnx and numpy in the ASR environment") from exc

    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model), tokens=str(tokens), num_threads=threads,
        provider="cpu", language="auto", use_itn=True,
    )
    gate = asyncio.Lock()

    def transcribe(pcm):
        stream = recognizer.create_stream()
        # A short first fragment must still contain enough acoustic frames.
        samples = np.frombuffer(pcm.ljust(6400, b"\0"), dtype="<i2").astype(np.float32) / 32768
        stream.accept_waveform(16000, samples)
        recognizer.decode_stream(stream)
        return stream.result.text.strip()

    def release(native):
        # Cancelling the reader cannot interrupt an in-progress native call.
        gate.release()
        if not native.cancelled():
            native.exception()

    async def decode(pcm: bytes, preview) -> str:
        if len(pcm) % 2:
            raise ValueError("expected 16 kHz PCM16LE")
        if not pcm:
            return ""
        await gate.acquire()
        try:
            native = asyncio.get_running_loop().run_in_executor(None, transcribe, pcm)
        except BaseException:
            gate.release()
            raise
        native.add_done_callback(release)
        text = await asyncio.shield(native)
        if text:
            preview(text)
        return text

    return decode


async def run(args):
    decode = make_decoder(args.weights, args.threads)
    await decode(bytes(16000), lambda _: None)
    # Sentence replaces superseded drafts and only confirms on the sender's end.
    await serve_local(args.listen, decode, SpeechSettings(voice_dbfs=args.voice_dbfs),
                      lambda: Sentence, partial_blocks=args.partial_blocks,
                      silent_blocks=args.silent_blocks, connections=args.connections)
