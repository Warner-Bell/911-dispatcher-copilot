# Real 911 audio fixtures

Drop real (consented, PII-handled) PSAP call recordings here to run them through
the copilot eval pipe. The harness (`tests/audio_fixtures.py`) normalizes any
ffmpeg-readable file (`.wav`, `.mp3`, `.m4a`, ...) to 16 kHz signed-16 PCM and
feeds the same Transcribe + Verifier + read-back-gate + scoring path the
synthetic corpus uses.

## Drop-in convention

1. Put the audio file in this directory (or a subdir). Any ffmpeg-decodable
   format works; 8 kHz narrowband is resampled to 16 kHz automatically.
2. Register a `RealClipFixture` describing its ground truth:

   ```python
   RealClipFixture(
       fixture_id="real_burglary_01",
       clip_path="tests/fixtures/real/real_burglary_01.wav",
       provenance="real",          # "real" is the ONLY value that licenses a
                                   # real-telephony accuracy claim
       channels=1,                 # 1 = mono/diarized, 2 = stereo/channel-id
       incident_type="burglary",
       field_under_test="apartment",
       spoken_value="six B",       # what the caller actually said (ground truth)
       probe_regex=r"apartment\s+([0-9A-Za-z]+)",
       expected_response="read the apartment number back to the caller",
   )
   ```

3. Run under `AWS_LIVE_TESTS=1` (live Transcribe costs money).

## Channel layout

- **stereo** (2 ch, dispatcher/caller separated): channel identification.
- **mono** (1 ch, single mixed line, the common PSAP export): speaker
  diarization. Attribution is diarization-derived and weaker than channel-id;
  the harness stamps that caveat.

## PROVENANCE IS LOAD-BEARING

`provenance="real"` is the ONLY value that licenses a real-telephony accuracy
claim. A clip synthesized by Polly and written to disk is `"synthetic"`: an
UPPER BOUND, never real accuracy. Do not relabel a synthetic clip as real to
make a number look better; the whole point of sourcing real audio is to measure
what synthetic cannot.

## PII / handling

Real 911 audio contains real people's emergencies. Keep this directory OUT of
version control (it is gitignored), strip or vault anything that leaves the box,
and follow your consent/retention obligations. Nothing here is committed.

## Demo recordings of real clips

The demo surface (`python -m demo --audio <real clip> --record ...`) writes a JSONL
recording of the run under `demo/recordings/`. Those recordings carry the real
transcript text and are gitignored exactly like the audio here. The only tracked
recording is the SYNTHETIC Polly-scenario fixture `tests/fixtures/demo/replay_smoke.jsonl`
(allow-listed in `.gitignore`); never copy a real-clip recording into `tests/fixtures/demo/`.
