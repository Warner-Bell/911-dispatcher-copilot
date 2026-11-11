"""Local (offline) reference transcription of the real 911 clips via faster-whisper.

Purpose: produce a REFERENCE transcript so a human can pick ground-truth fields
(address, apartment, phone, ...) for RealClipFixture registration. This is NOT
ground truth by itself: Whisper is a second ASR, not a human ear. Every value
lifted from here into a fixture must be marked as Whisper-derived until a human
confirms it against the audio.

Gitignored (tests/fixtures/**): real-victim PII stays on this box.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from faster_whisper import WhisperModel

HERE = Path(__file__).parent
CLIPS = sorted(HERE.glob("real_call_*.mp3"))
model = WhisperModel("small.en", device="cpu", compute_type="int8")

for clip in CLIPS:
    segs, info = model.transcribe(str(clip), beam_size=5, word_timestamps=False, vad_filter=True)
    out = []
    for s in segs:
        out.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()})
    ref = HERE / (clip.stem + ".whisper.json")
    ref.write_text(json.dumps({"clip": clip.name, "duration_s": round(info.duration, 1),
                               "model": "faster-whisper small.en int8", "segments": out}, indent=1))
    print(f"\n===== {clip.name} ({info.duration:.0f}s, {len(out)} segments) -> {ref.name}")
    for s in out:
        print(f"[{s['start']:7.2f}] {s['text']}")
