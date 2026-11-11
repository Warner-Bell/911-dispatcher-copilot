# PSAP Configuration — `config.sample.json`

The 911 Dispatcher Copilot reads a single JSON config file so a PSAP can tune
behavior **without editing code**. Copy `config.sample.json`, edit, and pass the
path to `build_copilot(config_path=...)` or `build_copilot_live(config_path=...)`.

Loading is **total and fail-safe** (`copilot.config.load_config_from_file`):

- **Missing file** → all defaults + a `RejectedValue(key="config_file")` record. Never crashes.
- **Malformed JSON** → total fallback (all defaults) + a `RejectedValue(key="config_file")` record with the parse error. Never raises.
- **Valid JSON that is not an object** (a list/scalar) → total fallback + record.
- **Partial / extra-keys / wrong-type values** → each bad value falls back to its
  default and is recorded verbatim as a `RejectedValue`; unknown keys are ignored.

The file loader is a thin reader in front of the existing `load_config(raw)`, so
**every** total-fallback and fail-closed semantic already proven for `load_config`
is preserved unchanged.

## Knobs

| Knob | Type | Accepted / range | Default | Notes |
|------|------|------------------|---------|-------|
| `veto_threshold` | number | `0.0`–`1.0` | **fail-closed `None`** | See safety note below. Absent or out-of-range is **not** defaulted to a number; it becomes `None`, which forces the copilot into field-tracking-only (the write path stays closed). |
| `alphanumeric_bearing` | list of field ids | any field ids | `[]` | **Safety-critical.** The set of fields that require a caller read-back before a value can be written. See safety note below. |
| `dispatch_priority` | object `{field_id: int}` | integer priorities | `{}` | Non-integer priorities are dropped and recorded. |
| `retention_days` | integer | `1`–`3650` | `90` | Out-of-range or non-int falls back to `90`. |
| `stabilization_level` | string | `"Low"`, `"Medium"`, `"High"` | `"Medium"` | |
| `deflection_window_s` | number | `> 0` | `10.0` | |
| `prohibited_patterns` | list of regex strings | any | built-in set | Overrides the default dispatch-status/arrival phrasings screened out of suggested lines. |
| `model_id` | string | any | `amazon.nova-micro-v1:0` | Bedrock model id for the inference seam. |
| `unmapped_context_max_items` | integer | `1`–`10000` | `50` | Max caller-stated unmapped-context items retained across Turns and rendered into every Turn's variable block (Req 4.3/4.4). Bounds hot-path payload growth over a long call; keeps the most-recent items. Out-of-range or non-int falls back to `50` and is recorded. |
| `unmapped_context_max_chars` | integer or absent | `> 0` | none | Optional secondary cap on the summed length of retained unmapped context. Absent (or non-positive) means no char cap; the item count is the primary bound. |

## Safety note — `veto_threshold` is fail-closed

`veto_threshold` is the one knob that is **never** replaced with a default number.
An absent or out-of-range value yields `None`, a fail-closed sentinel the Verifier
consumes to keep the write path closed (the copilot degrades to field-tracking-only
rather than writing behind an unvalidated gate). File loading preserves this
exactly — the file layer adds no numeric default.

## Safety note — `alphanumeric_bearing` DRIVES the read-back gate (read this)

`alphanumeric_bearing` is the **sole source of truth** for the field-keyed
read-back gate. Each listed field id flows
into candidate construction as `field_alphanumeric_bearing=True`, which makes the
un-bypassable read-back gate fire for **every** candidate on that field —
regardless of value shape, confidence (including `1.0`), or Verifier
classification. This gate is the sole control that catches confident-wrong
alphanumeric values (the `"six B"` → `"60"` @ 0.9972 case).

**Removing a field from `alphanumeric_bearing` DISABLES its read-back gate.** A
field not in the set is treated as not alphanumeric-bearing, so only the weaker
value-shape catch remains — and that is exactly what misses a confident-wrong
all-digit value. This is a safety footgun.

**Design decision (fail toward more protection):** an **absent or empty**
`alphanumeric_bearing` set is treated as a **misconfiguration to surface loudly**,
never as a silent "no fields need read-back." `load_config_from_file` always
appends a `RejectedValue(key="alphanumeric_bearing")` record when the resulting
set is empty. Deployment wiring should call
`copilot.config.alphanumeric_bearing_misconfigured(cfg)` and, when it returns
`True`, refuse to open the write path (force field-tracking-only). The loader
deliberately does **not** invent a default field set: fabricating field ids would
protect nothing (a gate keyed on wrong ids) and would hide the misconfiguration.


## Demo surface — catalogs supply `alphanumeric_bearing`

When running the demo surface (`python -m demo`), you do **not** hand-edit
`alphanumeric_bearing` in this file. Each demo catalog under `demo/catalogs/*.json`
marks its fields with `"alphanumeric_bearing": true|false`, and the catalog loader
(`demo/catalogs.py`) flows the `true` field ids into the loaded config's
`alphanumeric_bearing` (together with `veto_threshold`). Configure the field-keyed
read-back gate by editing the catalog for the incident type, not this file — the
same safety semantics documented above apply to the values the catalog supplies.

For example, the `structure_fire` catalog feeds
`["callback_phone", "street_number"]` into config.
