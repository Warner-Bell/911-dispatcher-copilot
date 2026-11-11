# 911 Dispatcher Copilot — a reference architecture for human-in-the-loop AI in life-critical workflows

A working reference architecture for a problem most GenAI designs get wrong: how to put a
model inside a workflow where a wrong action is irreversible and a human is legally and
morally accountable for every output.

The domain here is 911 dispatch. The pattern generalizes to any high-stakes, human-in-the-loop
system: clinical intake, financial authorization, industrial control, anywhere the AI can
**suggest** but must never **act**.

> **Status:** a runnable prototype that demonstrates the pattern end to end, not a
> production-certified dispatch system. The value is the architecture and the safety model,
> both of which are proven by the test suite and three runnable demo modes.

---

## The problem

A 911 call-taker does two jobs at once: keep a caller calm and coherent, and simultaneously
type accurate data into a Computer-Aided Dispatch (CAD) system under time pressure. Every
second spent hunting for a field or re-asking "what's the address again?" is a second the
caller is not being triaged. A transposed callback digit or a wrong apartment can send units
to the wrong place.

The obvious GenAI answer, "let the model extract the fields and write them," is the wrong
answer. In this domain the model writing anything autonomously is unacceptable. The dispatcher
is accountable for every value in the record.

So the goal is not automation. It is **cognitive offload**: the copilot carries the extraction,
the dispatcher stays on the caller, and nothing reaches CAD without an explicit human sign-off.

---

## The core idea: suggest-and-confirm with structural guardrails

The AI surfaces candidate field values as the call unfolds. The dispatcher reviews and confirms
each one. The distinguishing design choice is that the safety guarantees live in the **data
model and control flow**, not in runtime checks that a flag or a high confidence score could
skip. Each guardrail below was added in response to a failure observed during testing, not
from a checklist.

- **The AI never writes autonomously.** Every field is suggest-and-confirm. The dispatcher is
  the author of every word and the sole approver of every write.
- **Confidence is a veto, not advice.** Per-word transcription confidence can block a field
  from being writable. It is never averaged into a single "good enough" score. (Origin: the
  model once resolved an ambiguous apartment and then wrote a confident wrong all-digit value
  at over 0.99 confidence.)
- **An alphanumeric read-back gate that cannot be bypassed.** Addresses, apartment numbers,
  and callback numbers cannot be confirmed at any confidence level, including 1.0, until the
  dispatcher reads the value back to the caller and records the outcome. This gate lives in the
  data model itself, so no flag overrides it.
- **Single-use confirmation tokens.** Each confirmation authorizes exactly one write attempt.
  A retry mints a fresh token. A token can only be minted for a candidate the UI has actually
  presented and classified, so phantom confirms are structurally impossible. There is no
  confirm-all.
- **The AI may restate, never assert.** The suggestion layer may only surface what the caller
  said. It may never claim operational status. (Origin: it once generated "officers are en
  route" for a call where nothing had been dispatched.)
- **One inference per Turn.** Exactly one model call fires per unit of new caller speech. No
  batching, no parallel calls. Latency stays bounded and predictable.
- **Graceful degradation.** If transcription drops mid-call, the copilot keeps running in
  field-tracking-only mode rather than failing the session.

---

## Architecture

![911 Dispatcher Copilot architecture: caller and dispatcher audio to Amazon Transcribe, one Amazon Bedrock inference per Turn, a structural safety gate, and a human confirmation on every write to the dispatch record](docs/architecture.png)

Caller and dispatcher audio flows to Amazon Transcribe; one Amazon Bedrock inference fires per
Turn; every field candidate passes a structural safety gate; and a human confirms every write
to the dispatch record.

The pipeline in detail:

```mermaid
flowchart TD
    A["Caller + Dispatcher audio<br/>(2 channels)"] --> B["Amazon Transcribe<br/>streaming, dual-channel"]
    B --> C["Ingest<br/>timestamped, confidence-scored,<br/>channel-attributed items"]
    C --> D{"Turn boundary<br/>enough new caller speech?"}
    D -->|yes| E["Extract<br/>Amazon Bedrock<br/>ONE inference per Turn"]
    F["Call-State Model<br/>asked / answered /<br/>deflected / never-asked"] <-->|retrieve then reason| E
    E --> G["Verify<br/>writable / vetoed / ambiguous"]
    G --> H{"Read-back gate<br/>alphanumeric field?"}
    H --> I["Coordinate<br/>arbitrator picks 0 or 1<br/>suggested line"]
    I --> J["Dispatcher UI<br/>human reviews"]
    J -->|mints single-use<br/>Confirmation token| K{"Confirm gate<br/>valid token?"}
    K -->|yes, exactly one write| L["CAD Writer"]
    K -->|no / phantom / reused| M["Refused<br/>fail-closed"]
    H -.->|blocks confirm until<br/>read back to caller| J

    style L fill:#1b5e20,color:#fff
    style M fill:#7f1d1d,color:#fff
    style H fill:#7c4d00,color:#fff
    style K fill:#7c4d00,color:#fff
```

The pipeline is seven stages. Each maps to a component under `src/copilot/`:

| Stage | What it does | Component |
|-------|--------------|-----------|
| **Ingest** | Dual-channel Transcribe stream becomes timestamped, confidence-scored, channel-attributed items. Session must open within 2s of answer. | `ingest/` |
| **Turn** | Fires when there is enough new caller speech to act on. Bounds one inference per Turn. | `turn.py`, `timing.py` |
| **Extract** | One Bedrock inference maps caller speech to incident fields; unmapped speech is retained as forward context. | `extract/`, `model_io/`, `context_retention.py` |
| **Call-State Model** | The live "knowledge base": what was asked, answered, deflected, never asked. The extractor retrieves from it, a RAG-adjacent structure over a dynamic call record. | `state/` |
| **Verify** | Classifies each candidate writable / vetoed / ambiguous, then applies the structural read-back gate. | `verify/` |
| **Coordinate** | Arbitrates to zero or one suggested line at a time. No queue. Aborts a line within 250ms if the dispatcher starts talking. | `coordinator.py`, `phraseology/` |
| **Confirm + CAD Write** | Dispatcher mints a single-use token; the writer acts only on a valid token. One token, one write. | `ui/`, `cad/` |

**Design note:** the engine (`src/copilot/`) has **zero runtime dependencies**. AWS SDKs are an
optional extra used only at the live ingest and extraction seams; the demo server is a separate
optional extra. The safety model is pure Python and fully testable offline.

### AWS integration

The AWS footprint is deliberately small: a local process that calls two managed services as
APIs. There is no deployed cloud infrastructure, no VPC, and no compute to provision.

Two seams, nothing else:

- **Amazon Transcribe** — streaming, dual-channel ASR at the ingest seam.
- **Amazon Bedrock** — one `InvokeModel` per Turn at the extract seam.

Credentials and region come from your standard AWS profile. **Replay** mode uses neither
service (fully offline); **scenario** and **live** modes use both. Production would add the
integrations noted under Deployment, but the reference architecture itself is just these two
managed-service calls around a local, dependency-free engine.

---

## Why this is a reference architecture

The reusable pattern, independent of 911:

1. **Put the guarantee in the type system, not the runtime.** A gate that lives in the data
   model cannot be skipped by a flag, a config, or a confident model. Runtime checks can.
2. **Treat model confidence as a veto input, never as authorization.** High confidence is not
   consent. A human action is.
3. **Make the irreversible action require a single-use, human-minted token.** This makes
   "the AI did it on its own" structurally impossible rather than merely discouraged.
4. **Derive each guardrail from an observed failure.** Every constraint here exists because
   something broke in testing. Safety by post-mortem, not by checklist.
5. **Keep the safety core dependency-free and offline-testable.** The guarantees are provable
   without cloud credentials or network access.

---

## Stack

| Layer | Technology |
|-------|------------|
| Speech-to-text | Amazon Transcribe (streaming, dual-channel) |
| Extraction model | Amazon Bedrock — Amazon Nova Micro (default), Claude Haiku 4.5 (recorded scenarios) |
| Dashboard | FastAPI + WebSockets, localhost only, no authentication (it is a demo surface, not a product) |
| Language | Python 3.12+ |
| Engine dependencies | none (stdlib only) |

---

## Setup and run

### Prerequisites

- Python 3.12+
- `ffmpeg` on PATH (`ffmpeg -version` must succeed; it decodes audio for the live and
  scenario modes). Replay does not need it.
- For live and scenario modes only: AWS credentials with access to Amazon Transcribe and
  Amazon Bedrock, and Bedrock model access enabled for the configured `model_id`
  (default `amazon.nova-micro-v1:0`) in your region.

### Install

```bash
git clone https://github.com/Tech-Star1/911-dispatcher-copilot.git
cd 911-dispatcher-copilot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[demo]"        # add the aws extra for live/scenario: pip install -e ".[demo,aws]"
```

### Fastest path — replay (no AWS, no network)

```bash
python -m demo --replay demo/recordings/scenario-burglary_apartment_6B.jsonl --port 8765
```

Open `http://127.0.0.1:8765/`. Offline, deterministic, zero credentials. Six recorded
scenarios ship in `demo/recordings/`; `DEMO-RUNBOOK.md` walks the full demo.

### Live and scenario (requires AWS)

```bash
export AWS_PROFILE=your-profile   # must reach Transcribe + Bedrock in your region

# SCENARIO: synthetic Amazon Polly call with a seeded defect, deterministic ground truth
python -m demo --scenario burglary_apartment_6B

# LIVE: real audio through Amazon Transcribe + Amazon Bedrock
python -m demo --audio <clip>.mp3 --incident structure_fire
```

All three modes serve the dashboard on `http://localhost:8765`. The header shows a provenance
badge (`REAL`, `SYNTHETIC`, or `REPLAY`) so what you are looking at is never ambiguous. See
`CONFIG.md` for how a PSAP tunes behavior, including which fields arm the read-back gate,
without editing code.

### Tests

```bash
pip install -e ".[demo,dev]"                                 # test dependencies (pytest, hypothesis, httpx)
python -m pytest -q                                          # offline suite, no AWS
AWS_LIVE_TESTS=1 python -m pytest -q tests/test_demo_live.py # live, costs money
```

The suite proves the safety claims against the real engine gate: no write without a minted
Confirmation, a retry mints a fresh token, every write attempt resolves, and replay is
AWS-free and deterministic.

### Deployment

There is no cloud deployment, by design. The system runs locally and the dashboard is
localhost-only with no authentication: it is a reference implementation and a demo surface,
not a production service. Taking this to production would require, at minimum, authentication
and access control on the dashboard, a real CAD integration behind the `CADWriter` seam,
PSAP-grade telephony ingest, and a security and privacy review appropriate to live 911 data.
Those are deliberately out of scope here; the value of this repo is the architecture and the
safety model, not a deployable product.

---

## Repo layout

| Path | Contents |
|------|----------|
| `src/copilot/` | The engine: ingest, extract, verify, coordinate, confirm, CAD write, UI |
| `src/eval/` | Evaluation harness and scoring against constructed ground truth |
| `demo/` | Presentation layer: audio clock, Transcribe bridge, dashboard, replay, scenarios |
| `CONFIG.md` | PSAP configuration reference |
| `DEMO-RUNBOOK.md` | Demo walkthrough |

---

## License

Licensed under Apache-2.0. See [LICENSE](LICENSE).
