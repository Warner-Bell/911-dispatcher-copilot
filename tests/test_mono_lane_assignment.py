"""Mono diarization lane assignment (Req 1.7, 1.8, 1.10).

On single-channel audio the dispatcher belongs on ch_0 and the caller on ch_1 by
ROLE, not by arrival order. `_lane_for_final` binds the dispatcher's diarization
speaker label from the first call-taker role signal (greeting / question) and
holds it stable. These tests reproduce the real cardiac-call flip (a caller
fragment finalized first and grabbed ch_0, so the dispatcher greeting landed on
the caller lane) and prove the role binding corrects it, while the legacy
first-speaker fallback still holds when no role signal ever appears.
"""
from __future__ import annotations

from copilot import live_clients as lc
from demo.runner import _RunState, _lane_for_final, _is_dispatcher_utterance


def _final(text: str, speaker: str) -> lc.FinalItem:
    """A mono diarized final: channel_id is None, speaker carries the label."""
    return lc.FinalItem(
        transcript=text, channel_id=None, speaker=speaker,
        item_confidences=(0.9,), min_confidence=0.9, start_s=0.0, end_s=1.0,
    )


def _lane(item, state):
    return _lane_for_final(item, "mono", state)


def test_mono_flip_fixed_by_greeting_binding():
    """The real cardiac flip: fragments on speaker 0 finalize first, then the
    dispatcher greeting arrives on speaker 1. Binding must put the dispatcher
    (speaker 1) on ch_0 and the caller (speaker 0) on ch_1 from the greeting on."""
    st = _RunState()

    # Pre-greeting caller fragments (speaker 0) — no role signal yet, fallback lane.
    _lane(_final("I", "0"), st)
    _lane(_final("OK.", "0"), st)

    # Dispatcher greeting finalizes on speaker 1 -> binds speaker 1 as dispatcher.
    greeting_lane = _lane(
        _final("Westcom 911. What's the address of the emergency?", "1"), st
    )
    assert st.mono_dispatcher_speaker == "1"
    assert greeting_lane == "ch_0"  # dispatcher greeting on ch_0 (Req 1.7)

    # Caller value (speaker 0) now correctly on ch_1 (Req 1.10) — the flip is gone.
    assert _lane(_final("It's 8505 Harbach Boulevard.", "0"), st) == "ch_1"

    # Later dispatcher question (speaker 1) stays on ch_0.
    assert _lane(_final("What is your name?", "1"), st) == "ch_0"


def test_mono_fallback_first_speaker_when_no_role_signal():
    """No greeting/question ever appears -> legacy first-speaker->ch_0 preserved,
    so behaviour never regresses on audio the role detector cannot classify."""
    st = _RunState()
    assert _lane(_final("mmhm", "0"), st) == "ch_0"   # first speaker -> ch_0
    assert _lane(_final("uh huh", "1"), st) == "ch_1"  # other speaker -> ch_1
    assert _lane(_final("yeah", "0"), st) == "ch_0"
    assert st.mono_dispatcher_speaker is None          # never bound by role


def test_is_dispatcher_utterance_precision():
    # Call-taker phrasings -> dispatcher.
    assert _is_dispatcher_utterance("Westcom 911. What's the address of the emergency?")
    assert _is_dispatcher_utterance("What is your name?")
    assert _is_dispatcher_utterance("How old is the patient?")
    assert _is_dispatcher_utterance("Tell me exactly what happened.")
    assert _is_dispatcher_utterance("Are you right by them now?")
    # Caller answers / distress -> NOT dispatcher (precision guard).
    assert not _is_dispatcher_utterance("It's 8505 Harbach Boulevard.")
    assert not _is_dispatcher_utterance("He's not breathing.")
    assert not _is_dispatcher_utterance("Uh, my name is Logan.")
    assert not _is_dispatcher_utterance("I don't know, 60.")
    assert not _is_dispatcher_utterance("")
    assert not _is_dispatcher_utterance(None)


def test_stereo_unaffected_by_role_binding():
    """Stereo path is channel-label driven and untouched by the mono changes."""
    st = _RunState()
    left = lc.FinalItem(transcript="What is the address?", channel_id="ch_0",
                        speaker=None, item_confidences=(0.9,), min_confidence=0.9)
    right = lc.FinalItem(transcript="123 Main St", channel_id="ch_1",
                         speaker=None, item_confidences=(0.9,), min_confidence=0.9)
    assert _lane_for_final(left, "stereo", st) == "ch_0"
    assert _lane_for_final(right, "stereo", st) == "ch_1"


# ── Interleave split (Req 1.7/1.10): a mono result whose items span two speakers
# must break into one FinalItem per speaker so each is laned separately. ──

class _FakeItem:
    def __init__(self, content, speaker=None, item_type="pronunciation",
                 confidence=0.9, start_time=0.0, end_time=1.0):
        self.content = content
        self.speaker = speaker
        self.item_type = item_type
        self.confidence = confidence
        self.start_time = start_time
        self.end_time = end_time


class _FakeAlt:
    def __init__(self, transcript, items):
        self.transcript = transcript
        self.items = items


class _FakeRes:
    def __init__(self, items, transcript, channel_id=None):
        self.alternatives = [_FakeAlt(transcript, items)]
        self.channel_id = channel_id
        self.is_partial = False
        self.start_time = 0.0
        self.end_time = float(len(items))


def test_split_final_separates_two_speakers():
    """The real cardiac merge: dispatcher greeting (speaker 1) + caller answer
    (speaker 0) in one result splits into two speaker-pure FinalItems."""
    from copilot.live_clients import _split_final
    items = [
        _FakeItem("Westcom", "1"), _FakeItem("911", "1"), _FakeItem("?", None, "punctuation"),
        _FakeItem("What", "1"), _FakeItem("address", "1"), _FakeItem("?", None, "punctuation"),
        _FakeItem("It", "0"), _FakeItem("'s", "0", "punctuation"),
        _FakeItem("8505", "0"), _FakeItem("Harbach", "0"), _FakeItem(".", None, "punctuation"),
    ]
    out = _split_final(_FakeRes(items, "Westcom 911? What address? It's 8505 Harbach."))
    assert len(out) == 2
    assert out[0].speaker == "1" and "911" in out[0].transcript
    assert out[1].speaker == "0" and "8505" in out[1].transcript
    # punctuation attached, not split off into its own item
    assert out[1].transcript.endswith(".")


def test_split_final_single_speaker_unchanged():
    """One speaker -> exactly one FinalItem (byte-for-byte contract, Req 2.2)."""
    from copilot.live_clients import _split_final
    items = [_FakeItem("What", "0"), _FakeItem("is", "0"), _FakeItem("your", "0"),
             _FakeItem("name", "0"), _FakeItem("?", None, "punctuation")]
    out = _split_final(_FakeRes(items, "What is your name?"))
    assert len(out) == 1
    assert out[0].speaker == "0"


def test_split_then_lane_puts_each_speaker_on_its_own_lane():
    """End to end: split a merged final, lane each segment. Dispatcher greeting
    binds -> ch_0; caller value -> ch_1. The flip AND the merge both resolved."""
    from copilot.live_clients import _split_final
    items = [
        _FakeItem("911", "1"), _FakeItem("what", "1"), _FakeItem("address", "1"),
        _FakeItem("8505", "0"), _FakeItem("Harbach", "0"),
    ]
    segments = _split_final(_FakeRes(items, "911 what address 8505 Harbach"))
    st = _RunState()
    lanes = [_lane(seg, st) for seg in segments]
    assert lanes == ["ch_0", "ch_1"]        # dispatcher, then caller
    assert st.mono_dispatcher_speaker == "1"
