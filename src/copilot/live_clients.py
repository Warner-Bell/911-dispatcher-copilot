"""Live AWS client wiring for the injection seams (Section 12).

The rest of the codebase injects two boundaries as plain callables so the whole
loop is testable against fakes (see tests/fakes.py):

  - the Bedrock ConverseStream client, a ``StreamClient`` fed to
    ``CallStateModel`` via ``app.build_copilot(stream_client=...)``;
  - the Transcribe streaming session that produces ``TranscriptItem`` objects for
    the Ingest_Service.

This module supplies the LIVE implementations of those seams. boto3 and
amazon-transcribe are imported lazily inside the factories, so importing this
module costs nothing and — critically — ``app.py`` and every host-side test stay
free of a boto3 dependency. Only Section 12 live tests import these factories.

Requirements: 2.1, 2.5, 2.6 (single live invocation site), 1.1, 1.2, 1.5, 1.8.
"""

from __future__ import annotations

import array
import asyncio
import math
import random
from dataclasses import dataclass
from typing import Callable, Iterator

from .model_io.prompt_builder import CachedPrefix

DEFAULT_REGION = "us-east-1"
SR = 16000
FRAME_MS = 100
MONO_FRAME_BYTES = int(SR * 2 * FRAME_MS / 1000)  # 16-bit mono
STEREO_FRAME_BYTES = int(SR * 2 * 2 * FRAME_MS / 1000)  # 16-bit, 2ch


# --- Bedrock ConverseStream (the StreamClient injection seam) --------------


def make_bedrock_stream_client(
    region: str = DEFAULT_REGION,
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
):
    """Return a live ``StreamClient``: (prefix, variable, model_id) -> token iter.

    The cached prefix (byte-identical for the call) and the per-Turn variable
    block are concatenated into a single user message; the model streams text
    deltas which are yielded verbatim to the Response_Reader. This is the ONLY
    place a live hot-path inference is issued (Req 2.1 stays enforceable because
    CallStateModel.invoke is the single call site).
    """
    import boto3  # lazy: keep module import boto3-free
    from botocore.config import Config as _BotoConfig  # lazy

    # Bound the streaming inference call. Without an
    # explicit read timeout a `converse_stream` that stalls mid-token blocks the
    # runner's single Turn worker thread indefinitely: the Turn never completes,
    # the coalescer's `in_flight` never clears, and the runner's post-stream
    # drain loop spins forever (the observed --headless Haiku hang; nova-micro's
    # faster stream simply never stalled). A per-read timeout turns a stall into
    # a raised exception the Turn path maps to FAULTED. Values are
    # demo-appropriate bounds, not measured optima.
    client = boto3.client(
        "bedrock-runtime",
        region_name=region,
        config=_BotoConfig(
            connect_timeout=10,
            read_timeout=60,
            retries={"max_attempts": 2, "mode": "standard"},
        ),
    )

    def stream_client(prefix: CachedPrefix, variable: str, model_id: str) -> Iterator[str]:
        messages = [
            {"role": "user", "content": [{"text": prefix.text + "\n\n" + variable}]}
        ]
        resp = client.converse_stream(
            modelId=model_id,
            messages=messages,
            inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
        )
        for event in resp["stream"]:
            if "contentBlockDelta" in event:
                text = event["contentBlockDelta"]["delta"].get("text", "")
                if text:
                    yield text

    return stream_client


# --- Amazon Polly synthesis (caller/dispatcher audio for the probes) -------


def synth_pcm(text: str, voice: str, *, region: str = DEFAULT_REGION,
              engine: str = "neural") -> "array.array":
    """Synthesize 16 kHz mono PCM for one utterance. Returns a signed-16 array."""
    import boto3  # lazy

    polly = boto3.client("polly", region_name=region)
    r = polly.synthesize_speech(
        Text=text, OutputFormat="pcm", VoiceId=voice, Engine=engine,
        SampleRate=str(SR),
    )
    return array.array("h", r["AudioStream"].read())


# --- Audio builders (mirror cross_talk_probe.build_stereo) -----------------


def _clamp(x: float) -> int:
    return max(-32768, min(32767, int(x)))


def build_stereo(disp: "array.array", caller: "array.array",
                 *, delay_s: float = 1.2, bleed: float = 0.0) -> bytes:
    """Two mono utterances -> one 2-channel PCM. Dispatcher on L (ch_0), caller on
    R (ch_1), caller delayed so the two overlap. ``bleed`` mixes each channel into
    the other (0.0 == perfect isolation). Mirrors cross_talk_probe.build_stereo."""
    d = int(SR * delay_s)
    n = max(len(disp), d + len(caller))
    left = [0] * n
    right = [0] * n
    for i, v in enumerate(disp):
        left[i] = v
    for i, v in enumerate(caller):
        right[d + i] = v
    stereo = array.array("h", bytes(4 * n))
    for i in range(n):
        stereo[2 * i] = _clamp(left[i] + bleed * right[i])
        stereo[2 * i + 1] = _clamp(right[i] + bleed * left[i])
    return stereo.tobytes()


def build_mono_two_speaker(a: "array.array", b: "array.array",
                           *, gap_s: float = 0.4) -> bytes:
    """Two utterances concatenated on one channel with a short gap. Diarization
    (not channel-id) is the only way to attribute speakers on this stream."""
    gap = array.array("h", [0] * int(SR * gap_s))
    out = array.array("h")
    out.extend(a)
    out.extend(gap)
    out.extend(b)
    return out.tobytes()


def build_stereo_turns(turns, *, gap_s: float = 0.4, lead_s: float = 0.0) -> bytes:
    """Ordered turns laid sequentially on a 2-channel timeline: dispatcher on L
    (ch_0), caller on R (ch_1). Each turn gets its own time slot (turn N starts
    gap_s after turn N-1 ends), so only one speaker sounds at a time — real
    turn-taking, no cross-lane overlap — while channel identification still
    attributes each lane by channel.

    `turns` is an iterable of (channel_index, mono-pcm array): channel_index 0 is
    the dispatcher (L/ch_0), 1 is the caller (R/ch_1). `lead_s` is optional
    leading silence before the first turn. Silent spans on the off-channel keep
    each lane isolated (bleed == 0)."""
    turns = list(turns)
    lead = int(SR * lead_s)
    gap = int(SR * gap_s)
    total = lead + sum(len(pcm) for _, pcm in turns) + gap * max(0, len(turns) - 1)
    left = [0] * total
    right = [0] * total
    pos = lead
    for idx, (ch, pcm) in enumerate(turns):
        dest = left if ch == 0 else right
        for i, v in enumerate(pcm):
            dest[pos + i] = v
        pos += len(pcm)
        if idx < len(turns) - 1:
            pos += gap
    stereo = array.array("h", bytes(4 * total))
    for i in range(total):
        stereo[2 * i] = _clamp(left[i])
        stereo[2 * i + 1] = _clamp(right[i])
    return stereo.tobytes()


# --- Telephony degradation stage (Fix 2: honest measurement) ---------------
#
# Real 911 calls arrive over narrowband telephony, not clean 16 kHz studio TTS.
# This stage simulates the dominant telephony impairments so the veto layer is
# actually exercised (clean synth audio never lowers ASR confidence enough to
# trip the confidence veto). It is PURE PYTHON: Python 3.14 dropped the stdlib
# ``audioop`` module and the venv has no numpy, so mu-law companding and the
# band-limit are implemented directly.
#
# HARD LABEL: audio produced here is "synthetic-degraded (telephony-simulated)".
# Lower ASR confidence / accuracy under it measures ROBUSTNESS TO DEGRADATION,
# NOT real-telephony or real-distressed-caller accuracy. No number derived from
# it is a real-PSAP accuracy claim.

_MU = 255.0  # G.711 mu-law companding parameter (North American telephony)


def _linear_to_mulaw(sample: int) -> int:
    """Encode one signed-16 PCM sample to an 8-bit mu-law code (G.711)."""
    BIAS = 132
    CLIP = 32635
    sign = 0x80 if sample < 0 else 0x00
    if sample < 0:
        sample = -sample
    if sample > CLIP:
        sample = CLIP
    sample += BIAS
    exponent = 7
    mask = 0x4000
    while exponent > 0 and not (sample & mask):
        exponent -= 1
        mask >>= 1
    mantissa = (sample >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa)) & 0xFF


def _mulaw_to_linear(code: int) -> int:
    """Decode an 8-bit mu-law code back to signed-16 PCM (G.711)."""
    code = ~code & 0xFF
    sign = code & 0x80
    exponent = (code >> 4) & 0x07
    mantissa = code & 0x0F
    sample = ((mantissa << 3) + 132) << exponent
    sample -= 132
    return -sample if sign else sample


def _mulaw_round_trip(samples: "array.array") -> "array.array":
    """G.711 mu-law encode+decode: the quantization a PSTN call actually suffers."""
    return array.array(
        "h", (_mulaw_to_linear(_linear_to_mulaw(s)) for s in samples)
    )


def _band_limit_8k(samples: "array.array") -> "array.array":
    """Simulate the 8 kHz narrowband telephony channel by decimating to 8 kHz and
    upsampling back to 16 kHz (halves the usable bandwidth to ~4 kHz, a one-pole
    smoother standing in for the anti-alias filter). Pure-Python, no scipy."""
    # simple one-pole low-pass (pre-decimation anti-alias), alpha ~ fc/(fc+fs)
    alpha = 0.35
    lp = array.array("h", bytes(2 * len(samples)))
    prev = 0.0
    for i, s in enumerate(samples):
        prev = prev + alpha * (s - prev)
        lp[i] = _clamp(prev)
    # decimate by 2 (16k -> 8k) then linear-interpolate back up (8k -> 16k)
    dec = lp[::2]
    up = array.array("h", bytes(2 * len(samples)))
    for i in range(len(samples)):
        j = i / 2.0
        lo = int(math.floor(j))
        hi = min(lo + 1, len(dec) - 1)
        frac = j - lo
        up[i] = _clamp(dec[lo] * (1 - frac) + dec[hi] * frac)
    return up


def _rms(samples: "array.array") -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(float(s) * s for s in samples) / len(samples))


def _add_noise(samples: "array.array", snr_db: float, *,
               babble: bool, seed: int = 1234) -> "array.array":
    """Add background noise at a target SNR. ``babble`` adds a low-frequency
    modulated multi-tone (competing speech proxy) in addition to white hiss."""
    rng = random.Random(seed)
    sig_rms = _rms(samples)
    if sig_rms == 0.0:
        return samples
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    out = array.array("h", bytes(2 * len(samples)))
    # babble tones (Hz): vowel-formant-ish band, slowly amplitude-modulated
    tones = (300.0, 600.0, 1200.0)
    for i, s in enumerate(samples):
        n = rng.gauss(0.0, 1.0)  # white component
        if babble:
            t = i / SR
            mod = 0.5 + 0.5 * math.sin(2 * math.pi * 3.0 * t)  # 3 Hz syllabic rate
            b = sum(math.sin(2 * math.pi * f * t) for f in tones) / len(tones)
            n = 0.5 * n + 0.5 * mod * b
        out[i] = _clamp(s + noise_rms * n)
    return out


@dataclass(frozen=True)
class DegradationProfile:
    """A named telephony-degradation configuration. ``snr_db`` is the additive
    noise target; ``babble`` toggles the competing-speech proxy."""

    name: str
    snr_db: float
    babble: bool
    mulaw: bool = True
    band_limit: bool = True


# A range of SNRs, as the task asks: moderate through harsh. The harsher
# conditions exist to find where ASR confidence actually drops below a typical
# veto threshold (the point of the exercise: trip the veto that clean audio
# never does).
DEGRADATION_PROFILES = (
    DegradationProfile("telephony_snr20_babble", snr_db=20.0, babble=True),
    DegradationProfile("telephony_snr10_babble", snr_db=10.0, babble=True),
    DegradationProfile("telephony_snr5_babble", snr_db=5.0, babble=True),
    DegradationProfile("telephony_snr0_babble", snr_db=0.0, babble=True),
)


def degrade_pcm(samples: "array.array", profile: DegradationProfile,
                *, seed: int = 1234) -> "array.array":
    """Apply the telephony degradation chain to one mono signed-16 PCM array:
    band-limit to 8 kHz -> G.711 mu-law round-trip -> additive noise/babble.

    Returns synthetic-degraded audio. See module note: NOT real-telephony
    accuracy. Order matters: codec quantization happens on the band-limited
    signal (as on a real PSTN leg), noise is added last (as picked up at the
    caller end and carried through)."""
    out = samples
    if profile.band_limit:
        out = _band_limit_8k(out)
    if profile.mulaw:
        out = _mulaw_round_trip(out)
    out = _add_noise(out, profile.snr_db, babble=profile.babble, seed=seed)
    return out


def build_stereo_degraded(disp: "array.array", caller: "array.array",
                          profile: DegradationProfile, *, delay_s: float = 1.2,
                          bleed: float = 0.0, seed: int = 1234) -> bytes:
    """Like ``build_stereo`` but each speaker's mono audio is passed through the
    telephony degradation chain first (independent noise seeds per channel)."""
    d_deg = degrade_pcm(disp, profile, seed=seed)
    c_deg = degrade_pcm(caller, profile, seed=seed + 1)
    return build_stereo(d_deg, c_deg, delay_s=delay_s, bleed=bleed)


# --- Transcribe streaming drivers ------------------------------------------

@dataclass
class FinalItem:
    """One finalized ASR result flattened to what the Ingest_Service consumes."""

    transcript: str
    channel_id: str | None          # ch_0/ch_1 for channel-identification, else None
    speaker: str | None             # "0"/"1" for diarization, else None
    item_confidences: tuple[float, ...]  # per-pronunciation-item confidence, in order
    min_confidence: float | None    # min over items (the fail-closed-relevant value)
    start_s: float = 0.0            # result start time (s); 0.0 when upstream omits it
    end_s: float = 0.0              # result end time (s); 0.0 when upstream omits it


def _flatten_result(res) -> FinalItem:
    alt = res.alternatives[0]
    confs = [
        it.confidence
        for it in (alt.items or [])
        if getattr(it, "confidence", None) is not None
    ]
    speakers = [
        getattr(it, "speaker", None)
        for it in (alt.items or [])
        if getattr(it, "speaker", None) is not None
    ]
    return FinalItem(
        transcript=alt.transcript,
        channel_id=(res.channel_id if getattr(res, "channel_id", None) not in (None, "") else None),
        speaker=(speakers[0] if speakers else None),
        item_confidences=tuple(confs),
        min_confidence=(min(confs) if confs else None),
        start_s=float(getattr(res, "start_time", 0.0) or 0.0),
        end_s=float(getattr(res, "end_time", 0.0) or 0.0),
    )


def _join_items(items) -> str:
    """Reconstruct readable text from a run of Transcribe items: pronunciation
    contents joined by spaces, punctuation attached to the preceding token."""
    parts: list[str] = []
    for it in items:
        content = getattr(it, "content", None)
        if content is None:
            continue
        if getattr(it, "item_type", None) == "punctuation" and parts:
            parts[-1] = parts[-1] + content
        else:
            parts.append(content)
    return " ".join(parts).strip()


def _split_final(res) -> "list[FinalItem]":
    """Split a finalized result into one FinalItem per contiguous speaker run.

    Mono diarization can merge a speaker change into a single result (the real
    cardiac call put the dispatcher greeting and the caller's answer in one
    final). Splitting on the per-item speaker label keeps each speaker's text on
    its own FinalItem so lane assignment stays per-speaker (Req 1.7/1.10).
    Punctuation items (which Transcribe leaves unlabelled) attach to the current
    run rather than breaking it. A result whose items carry fewer than two
    distinct speaker labels -- every stereo/channel-id result and every
    single-speaker mono result -- yields exactly one FinalItem identical to
    _flatten_result, preserving the on_result contract byte-for-byte for the
    common case (Req 2.2)."""
    alt = res.alternatives[0]
    items = list(alt.items or [])
    labels = {
        getattr(it, "speaker", None)
        for it in items
        if getattr(it, "speaker", None) is not None
    }
    if len(labels) < 2:
        return [_flatten_result(res)]
    runs: list[tuple[str | None, list]] = []
    for it in items:
        spk = getattr(it, "speaker", None)
        is_punct = getattr(it, "item_type", None) == "punctuation"
        if runs and (is_punct or runs[-1][0] == spk):
            runs[-1][1].append(it)
        else:
            runs.append((spk, [it]))
    out: list[FinalItem] = []
    for spk, run in runs:
        confs = [it.confidence for it in run if getattr(it, "confidence", None) is not None]
        starts = [float(getattr(it, "start_time", 0.0) or 0.0) for it in run]
        ends = [float(getattr(it, "end_time", 0.0) or 0.0) for it in run]
        out.append(FinalItem(
            transcript=_join_items(run),
            channel_id=None,
            speaker=spk,
            item_confidences=tuple(confs),
            min_confidence=(min(confs) if confs else None),
            start_s=(min(starts) if starts else 0.0),
            end_s=(max(ends) if ends else 0.0),
        ))
    return out


@dataclass(frozen=True)
class DisplayPartial:
    """A display-only record of a non-final Amazon Transcribe result: transcript
    text, channel identifier, speaker label. Distinct from the engine's
    Stabilized_Partial and from TranscriptItem. NEVER enters the engine
    (Requirement 2.7); the demo shows it in a `listening...` area only."""

    transcript: str
    channel_id: str | None
    speaker: str | None


def _display_partial(res) -> "DisplayPartial":
    alt = res.alternatives[0]
    speakers = [
        getattr(it, "speaker", None)
        for it in (alt.items or [])
        if getattr(it, "speaker", None) is not None
    ]
    return DisplayPartial(
        transcript=alt.transcript,
        channel_id=(res.channel_id if getattr(res, "channel_id", None) not in (None, "") else None),
        speaker=(speakers[0] if speakers else None),
    )


async def _drive(
    pcm: bytes,
    frame_bytes: int,
    *,
    on_result: "Callable[[FinalItem | DisplayPartial], None] | None" = None,
    on_frame: "Callable[[int], None] | None" = None,
    **open_kwargs,
) -> list[FinalItem]:
    """Stream PCM at real-time pace and collect finalized results.

    Additive demo seam (Requirement 2): when `on_result` is supplied it is
    invoked with each finalized `FinalItem` (in the same order it is collected,
    Requirement 2.5) and with a `DisplayPartial` for each non-final result
    (Requirement 2.4); with `on_result=None` behavior is byte-for-byte unchanged
    (Requirement 2.2). `on_frame`, when supplied, is called with the running
    count of frames sent after each frame (the demo advances its audio clock from
    it); with `on_frame=None` the write loop is unchanged. The return value is
    always the list of `FinalItem`s (Requirement 2.6).
    """
    from amazon_transcribe.client import TranscribeStreamingClient  # lazy
    from amazon_transcribe.handlers import TranscriptResultStreamHandler  # lazy

    collected: list = []

    class _H(TranscriptResultStreamHandler):
        async def handle_transcript_event(self, transcript_event):
            for res in transcript_event.transcript.results:
                if not res.alternatives:
                    continue
                if res.is_partial:
                    if on_result is not None:
                        on_result(_display_partial(res))
                    continue
                for item in _split_final(res):
                    collected.append(item)
                    if on_result is not None:
                        on_result(item)

    client = TranscribeStreamingClient(region=open_kwargs.pop("region", DEFAULT_REGION))
    stream = await client.start_stream_transcription(
        language_code="en-US", media_sample_rate_hz=SR, media_encoding="pcm",
        **open_kwargs,
    )

    async def write_chunks():
        sent = 0
        for i in range(0, len(pcm), frame_bytes):
            await stream.input_stream.send_audio_event(audio_chunk=pcm[i:i + frame_bytes])
            sent += 1
            if on_frame is not None:
                on_frame(sent)
            await asyncio.sleep(FRAME_MS / 1000)
        await stream.input_stream.end_stream()

    await asyncio.gather(write_chunks(), _H(stream.output_stream).handle_events())
    return collected


async def transcribe_stereo_channel_id(
    pcm: bytes, *, region: str = DEFAULT_REGION,
    on_result: "Callable[[FinalItem | DisplayPartial], None] | None" = None,
    on_frame: "Callable[[int], None] | None" = None,
) -> list[FinalItem]:
    """Dual-channel stream with channel identification (Req 1.1, 1.5)."""
    return await _drive(
        pcm, STEREO_FRAME_BYTES, region=region,
        on_result=on_result, on_frame=on_frame,
        enable_channel_identification=True, number_of_channels=2,
    )


async def transcribe_mono_diarized(
    pcm: bytes, *, region: str = DEFAULT_REGION,
    on_result: "Callable[[FinalItem | DisplayPartial], None] | None" = None,
    on_frame: "Callable[[int], None] | None" = None,
) -> list[FinalItem]:
    """Single-channel stream with speaker diarization (Req 1.8)."""
    return await _drive(
        pcm, MONO_FRAME_BYTES, region=region,
        on_result=on_result, on_frame=on_frame,
        show_speaker_label=True,
    )
