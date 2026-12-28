"""Local, reproducible Windows speech fixtures and opt-in microphone input."""

import asyncio
import json
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import wave

from client.capture import BLOCK_BYTES, BLOCK_NS, BLOCK_SAMPLES, PCM_RATE


# Pass text and paths as data via stdin. SAPI renders only into a temporary WAV.
_SYNTHESIZE = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$jobs = [Console]::In.ReadToEnd() | ConvertFrom-Json
$format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(48000,16,1)
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    foreach ($job in $jobs) {
        $voice = $synth.GetInstalledVoices() | Where-Object {
            $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq $job.lang
        } | Select-Object -First 1
        if (!$voice) { throw "No installed Windows voice for $($job.lang)" }
        $synth.SelectVoice($voice.VoiceInfo.Name)
        $synth.SetOutputToWaveFile($job.path, $format)
        $synth.Speak($job.text)
        $synth.SetOutputToNull()
    }
} finally {
    $synth.Dispose()
}
"""


def synthesize(phrases):
    with TemporaryDirectory() as folder:
        jobs = [dict(lang=lang, text=text, path=fr"{folder}\{i}.wav")
                for i, (lang, text) in enumerate(phrases)]
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _SYNTHESIZE],
                       input=json.dumps(jobs).encode("ascii"), check=True, timeout=120)
        clips = []
        for job in jobs:
            with wave.open(job["path"]) as wav:
                if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (PCM_RATE, 2, 1):
                    raise ValueError("expected 48 kHz mono PCM16 speech")
                clips.append(wav.readframes(wav.getnframes()))
        return clips


async def replay(pcm, silence_ms):
    """Pace the source by its audio clock. Keep sending silence past the endpoint."""
    pcm += bytes(BLOCK_BYTES * (silence_ms // 20 + 10))
    start = perf_counter_ns()
    for offset in range(0, len(pcm), BLOCK_BYTES):
        end = start + (1 + offset // BLOCK_BYTES) * BLOCK_NS
        await asyncio.sleep(max(0, (end - perf_counter_ns()) / 1e9))
        yield end, pcm[offset:offset + BLOCK_BYTES].ljust(BLOCK_BYTES, b"\0")


async def microphone():
    """Read one utterance in memory. The caller closes the stream on final or timeout."""
    import sounddevice as sd

    try:
        with sd.RawInputStream(samplerate=PCM_RATE, blocksize=BLOCK_SAMPLES,
                               channels=1, dtype="int16") as mic:
            while True:
                samples, overflow = await asyncio.to_thread(mic.read, BLOCK_SAMPLES)
                if overflow:
                    raise RuntimeError("microphone overflow")
                yield perf_counter_ns(), bytes(samples)
    except sd.PortAudioError as exc:
        raise RuntimeError(f"Check the default microphone and 48 kHz input support: {exc}") from exc
