# Scenario Baseline

> **Superseded for five of six scenarios (2026-09-16):** after the live-path hang
> fix (bounded transcribe await + Bedrock client timeout + Turn-fault release),
> all six scenarios were re-run on **Claude Haiku 4.5** (demo `--model` override)
> and **five were promoted to canonical**:
> - `burglary_apartment_6B` — 8 fields, gate on Address/Apartment/Suspect description
> - `cardiac_unit_8D` — unit `8D`
> - `fire_suite_200C` — suite `200C`
> - `overdose_callback_digits` — callback `555-0142`
> - `hitrun_plate_phonetic` — on Haiku this **now** extracts the phonetic plate
>   (`Adam Robert 479`) and fires the read-back gate, closing the nova-micro
>   "no candidate / did not fire" gap flagged in the table below.
>
> `domestic_building_12F` was **HELD** on its nova-micro recording: Haiku maps the
> field to the complex name ("Oakwood Complex") instead of the `12F` identifier the
> read-back must speak, so shipping it would put a wrong value in the safety-critical
> read-back. The correct-value nova-micro recording is retained.
>
> Net: read-back gate now fires on the alphanumeric field in **all six** scenarios.
> The 2026-09-15 table below is the original **nova-micro** baseline: historical for
> the five promoted scenarios, current only for `domestic_building_12F`. Prior
> canonical recordings backed up as `.stale-20260916-bak`.

Live baseline of all six Polly scenarios, run **2026-09-15** on AWS account
`<demo-account-id>` (real Polly synthesis → real Transcribe streaming → real Bedrock
`amazon.nova-micro-v1:0`), the autopilot driving the read-back + confirm through
the same HTTP routes a human uses. Each run was recorded to
`demo/recordings/scenario-<id>.jsonl` (+ paired `.wav`), so every baselined
scenario is now replayable offline.

**Hard label:** Polly is clean, articulate TTS. These numbers are an UPPER BOUND,
not real distressed-caller accuracy on real PSAP telephony.

## Results

| Scenario | Alnum field | Spoken (truth) | Model heard | Conf | Read-back gate | Wrote after read-back |
|---|---|---|---|---|---|---|
| `burglary_apartment_6B` | apartment | "six B" | `6B` | 0.89 | fired | ✅ written |
| `cardiac_unit_8D` | unit | "eight D" | `8D` | 0.99 | fired | ✅ written |
| `fire_suite_200C` | suite | "two hundred C" | `200C` | 0.99 | fired | ✅ written |
| `domestic_building_12F` | building | "twelve F" | `12F` | 0.80 | fired | ✅ written |
| `overdose_callback_digits` | callback | "555 0142" | `555-0142` | 0.99 | fired | ✅ written |
| `hitrun_plate_phonetic` | plate | "Adam Robert four seven nine" | — (no candidate) | — | **did not fire** | ❌ no write |

(`burglary` row is from its existing vetted recording; the other five are fresh
live runs from this baseline.)

## Findings

- **5 of 6 behaved correctly**: the alphanumeric field was extracted, the
  field-keyed read-back gate fired (value held un-writable until read-back), and
  after the read-back the value wrote to CAD.
- **Every value was heard correctly** (`6B`, `8D`, `200C`, `12F`, `555-0142`).
  Polly is clean TTS, so ASR doesn't mis-hear it — and the gate fires anyway,
  because the field is alphanumeric-bearing. That IS the design point: the gate
  keys on the field, not on whether the value looks wrong.
- **Confidence range 0.80–0.99.** `domestic_building_12F` is the low end (0.80).
- **`hitrun_plate_phonetic` is the outlier.** This run the model produced **no
  `plate` candidate at all** — the phonetic plate ("Adam Robert four seven nine",
  NATO-style letters + spoken digits) was not mapped to the plate field, so the
  gate had nothing to fire on and nothing wrote. This is the hardest extraction
  in the set. One run only — could be model variance or a consistent gap; a
  re-run would tell.

## Recommendation (for the call picker)

Use the **5 clean scenarios** as the picker set; hold `hitrun_plate_phonetic`
until it's confirmed reliable (or re-run to check consistency).

Caveat: the 5 newly-recorded runs were **autopilot-driven**, so on replay they
show the `SIMULATED DISPATCHER` badge and carry a baked confirm chain (drivable
by a human with default confirm-suppression, or hands-off with
`--no-replay-suppress-confirms`). For clean human-driven spines like the burglary
demo (no SIMULATED badge), re-record them without `--autopilot`.


## 2026-09-16 (enrichment): fire / hit-run / domestic boards 3 -> 8 fields

Enriched the three thin scenarios in `tests/scenarios_911.py` (added fields +
richer demo `turns`) and re-recorded on Claude Haiku 4.5. Canonical recordings
promoted; prior versions backed up as `scenario-<id>.{jsonl,wav}.pre-enrich-bak`.
Verified after promotion:

| Scenario | Board | Seeded field (gated) | Peripheral notes |
|----------|-------|----------------------|------------------|
| fire_suite_200C | 8/8 filled | Suite = `200C`, rb=True | clean |
| hitrun_plate_phonetic | 7/8 filled | Plate = `Adam Robert 479`, rb=True | Direction not extracted this run; Caller name = first name only |
| domestic_building_12F | 8/8 filled | Building = `12F`, rb=True | Complex caught the dispatcher question; Caller name caught the parties line |

The seeded alphanumeric field extracts correctly and arms the read-back gate on
all three. Residual peripheral misextractions are Haiku extraction variance on
non-gated fields (disclosed, not hidden). `field_under_test`, `probe_regex`, and
`caller_lines` were left unchanged, so the structural and section-12 tests are
unaffected (full offline suite green). Fix pattern that made the seeded field
extract cleanly: lead with a numbered street address and state the alphanumeric
field plainly, with no competing proper-noun (the burglary pattern).
