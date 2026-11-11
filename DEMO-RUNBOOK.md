# Demo Walkthrough

A guided tour of the suggest-and-confirm demo. It shows the one property that makes this
architecture different: the copilot tracks every field of a 911 call, but **refuses to write
the high-consequence values to the dispatch record until a human completes a read-back with
the caller.** That refusal lives in the workflow, not in a warning you can click past.

See the [README](README.md) for install and the three run modes. This doc walks the replay
demo, which needs no AWS credentials.

---

## The one thing it demonstrates

The copilot listens to the whole call and tracks every field. But the values that send units
to the right door and identify the right person, the address, the apartment, the suspect
description, it will not write on its own confidence. Those fields stay locked until the
dispatcher reads the value back to the caller and records the outcome. The gate fires on the
field itself, or on any value carrying both letters and digits. It never keys on a confidence
score, and no flag or high number turns it off.

Everything else in the demo sets up that beat.

---

## Run it

```bash
python -m demo --replay demo/recordings/scenario-burglary_apartment_6B.jsonl --port 8765
```

Replay is offline, deterministic, and needs no AWS credentials or network. The server takes a
few seconds to boot; then open `http://127.0.0.1:8765/`.

Six recorded scenarios ship with the repo, each arming its read-back gate on a different
alphanumeric field. Swap the filename and reload:

| Scenario | Gate field |
|----------|------------|
| `scenario-burglary_apartment_6B.jsonl` | Apartment `6B` (richest board, lead with this) |
| `scenario-cardiac_unit_8D.jsonl` | Unit `8D` |
| `scenario-overdose_callback_digits.jsonl` | Callback `555-0142` |
| `scenario-fire_suite_200C.jsonl` | Suite `200C` |
| `scenario-hitrun_plate_phonetic.jsonl` | Plate (phonetic `Adam Robert 479`) |
| `scenario-domestic_building_12F.jsonl` | Building `12F` |

The header shows a provenance badge: **REPLAY** (grey) means you are driving it by hand. Run
one scenario at a time on a given port; stop the current server with Ctrl-C before launching
another, or pass a different `--port`.

---

## What you'll see

The replay has two phases. Click **↻ Replay call** to start.

### Phase 1 — the call comes in (~50s)

Two audio channels transcribe separately in real time, dispatcher on the left, caller on the
right. Every field on the call-state board starts at `never-asked`. The copilot is doing
exactly one thing: listening and tracking state. It has not written anything.

As the caller speaks, rows flip from `never-asked` to `asked-and-answered`: the address and
apartment fill together from one sentence, then the nature of the incident, the suspect
location, a physical description, the weapon, the vehicle. The suggestion panel moves down the
call with the dispatcher, prompting for what is still open and never repeating a field it
already has. By the end the copilot has a complete structured picture of the call, built
purely by listening. Nothing has reached the dispatch record yet.

### Phase 2 — the gate (no clock, take your time)

The board is full, but the Write column is empty. Now watch what the copilot will and will not
let you commit.

Run your eye down the Confirm buttons. On the high-consequence fields, the address, apartment,
and suspect description, Confirm is greyed out and dead. On the softer fields it is live. The
copilot has locked exactly the fields where a wrong character sends a truck to the wrong door
or puts out the wrong description. This is not blanket friction; it is friction precisely where
a mistake has real consequence.

Try to confirm the apartment: the button will not respond. There is no path to the record that
skips the read-back. Now confirm an ungated field like the weapon: it goes straight through,
Write flips to pending, then written once the record acknowledges.

Back to the apartment. This is the moment the dispatcher reads the value back to the caller and
the caller confirms it; mark that read-back, and the apartment's Confirm button comes alive.
Click it: one single-use confirmation, one write. The value reaches the record only after the
loop was closed with the caller.

---

## The money moment

Two things carry it:

1. **The dead Confirm button.** You reach to send the apartment and the control will not
   respond. The system is not warning you. It refuses to offer the action at all.
2. **The refusal message** (shown when a confirm is forced past the UI):

   > refused: candidate is not writable (read-back outstanding); no CAD authorization token
   > will be minted

"No token minted" is the whole safety story: there is no path from model output to the record
that skips the human.

---

## Worth knowing

- **The audio is synthetic (Amazon Polly).** Clean, articulate text-to-speech is an upper
  bound, not real distressed-caller accuracy on real telephony. No number on screen is a
  real-accuracy claim.
- **The value can be correct and the gate still fires.** Even when transcription hears an
  alphanumeric value correctly, the gate still requires the read-back, because you cannot tell
  a right alphanumeric value from a wrong one by confidence alone. In live runs, "six B" has
  come back as an all-digit value at over 0.99 confidence, a wrong-door error. That is why the
  gate exists.
- **The dashboard is localhost-only with no authentication.** It is a demo surface, not a
  product.
- **"Class: writable" is not "you can write it."** The Class column is the model's own veto
  verdict. The read-back gate is a separate, host-side control, keyed on the field or the
  value's shape, never on the model, that overrides it. Defense in depth: the model saying
  "fine" does not open the gate.

---

## Real-call recordings

Two recordings replay staged 911 call-taker training audio instead of synthetic speech, so the
transcript is messier and the boards are sparser. That is the point: it shows the copilot on
real speech, not clean text-to-speech.

```bash
python -m demo --replay demo/recordings/clip1-cardiac-80s.jsonl --port 8765
python -m demo --replay demo/recordings/clip2-structure-fire.jsonl --port 8765
```

---

## Autopilot (self-playing)

To watch the full read-back-and-write arc drive itself, use the autopilot recording:

```bash
python -m demo --replay demo/recordings/scenario-burglary_apartment_6B-autopilot.jsonl \
  --no-replay-suppress-confirms --port 8765
```

An amber **SIMULATED DISPATCHER** badge appears so it is never mistaken for a human-driven run.
The interactive version above is the stronger walkthrough; this one is a hands-off pass.

---

## Troubleshooting

- **Connection refused when you open the browser:** you opened it too early. Wait a few
  seconds and refresh.
- **Board already filled in on load:** fine. The call runs ~50s and the board waits for you
  after it ends. Go straight to Phase 2.
- **No sound:** click **🔊 Play call audio** in the header (browsers block autoplay until you
  click). Audio is optional; the demo is visual.
- **Port already in use:** add `--port 8766` (or any free port) and open that.
- **Reset the beat:** click **↻ Replay call** to restart from the top and re-arm the gate. Or
  Ctrl-C and re-run; replay is stateless.
- **Rehearse faster:** add `--speed 3` to reach the gate quicker. Phase 2 has no clock, so
  speed only changes how fast you get there.
