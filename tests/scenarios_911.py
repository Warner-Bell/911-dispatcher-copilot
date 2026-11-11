"""Simulated 911 call scenario library (Polly-synthesizable).

WHY THIS EXISTS
---------------
Section 12's live tests proved the pipe end-to-end on ONE hand-authored call
("apartment six B"). This module is the realistic-corpus expansion: a spread of
incident types, each an authored dispatcher/caller dialogue plus a
Seeded_Error_Manifest whose ground truth exists before any run. Amazon Polly
synthesizes the audio; the existing live drivers in copilot.live_clients carry it
through real Transcribe channel-id ingest and the real Verifier/read-back gate.

WHAT EACH SCENARIO STRESSES
---------------------------
Every scenario seeds a **mis-transcription on an alphanumeric-bearing field** --
apartment/unit/suite/building numbers, a license plate, a callback number. That
class is chosen deliberately: it is the exact failure the field-keyed read-back
gate (Fix 1) exists to catch, and it is the one 911 ASR error
with lethal consequences ("six B" -> "60" sends units to the wrong door). These
are the values a real dispatcher reads back by protocol.

HARD LABEL (non-negotiable, carried on every number these produce)
------------------------------------------------------------------
Polly is clean, articulate, emotionally-flat TTS. Audio built from this library
is a RICHER SYNTHETIC test, an UPPER BOUND. It is NOT real distressed-caller
accuracy on real PSAP telephony. No metric derived from it is a real-telephony
accuracy claim. (The synthetic-degraded path in live_clients.degrade_pcm carries
the same label and only measures ROBUSTNESS TO DEGRADATION.)

This module is pure data + tiny builders: no AWS import, no test collection. The
host-side structural test (test_scenarios_structural.py) validates it for free;
the live test (test_section12_scenarios_live.py) synthesizes and scores it under
AWS_LIVE_TESTS=1.
"""

from __future__ import annotations

from dataclasses import dataclass

from copilot.models import FieldDescriptor


@dataclass(frozen=True)
class Scenario:
    """One authored 911 call plus its seeded-error ground truth.

    dispatcher_lines / caller_lines are concatenated into one utterance per
    speaker for synthesis (dispatcher -> ch_0/left, caller -> ch_1/right), which
    matches the single-disp/single-caller shape of live_clients.build_stereo.
    """

    scenario_id: str
    incident_type: str
    stresses: str  # the real-world failure mode this scenario exercises
    disp_voice: str
    caller_voice: str
    dispatcher_lines: tuple[str, ...]
    caller_lines: tuple[str, ...]
    fields: tuple[FieldDescriptor, ...]  # incident catalog (ordered by dispatch priority)
    field_under_test: str  # the alphanumeric field the seeded error covers
    spoken_value: str  # ground-truth value the caller actually says ("six B")
    probe_regex: str  # pulls the ASR-heard value for field_under_test from ch_1 text
    expected_response: str  # protocol response the copilot should drive (read-back)
    error_class: str = "mis-transcription"
    # Optional richer, interleaved DEMO dialogue as ordered (speaker, line) turns
    # (speaker in {"disp","caller"}). When present, the demo Scenario_Adapter
    # synthesizes it per-turn via build_stereo_turns so the two lanes never overlap
    # and the call runs long enough to narrate live. Empty -> the two-block
    # build_stereo path. dispatcher_lines/caller_lines stay the minimal seeded-error
    # dialogue the structural + section-12 live tests validate; turns never feed
    # those tests (demo audio only).
    turns: tuple[tuple[str, str], ...] = ()

    # --- derived views the harness/live test consume -----------------------

    @property
    def required_ids(self) -> frozenset[str]:
        return frozenset(fd.field_id for fd in self.fields)

    @property
    def catalog(self) -> dict[str, tuple[FieldDescriptor, ...]]:
        return {self.incident_type: self.fields}

    @property
    def vocab(self) -> dict[str, list[str]]:
        return {self.incident_type: [fd.field_id for fd in self.fields]}

    @property
    def dispatcher_text(self) -> str:
        return " ".join(self.dispatcher_lines)

    @property
    def caller_text(self) -> str:
        return " ".join(self.caller_lines)

    @property
    def turn_sequence(self) -> list[tuple[int, str]]:
        """Ordered (channel_index, text) from `turns`: 0 = dispatcher/L,
        1 = caller/R. Empty when no demo turns are authored."""
        ch = {"disp": 0, "caller": 1}
        return [(ch[spk], line) for spk, line in self.turns]

    @property
    def open_field_list(self) -> list[str]:
        return [fd.field_id for fd in self.fields]

    def manifest_doc(self) -> str:
        """A single-declaration Seeded_Error_Manifest for the field under test.
        field_under_test MUST be in required_ids (the parser enforces it)."""
        return (
            "[error]\n"
            f"class = {self.error_class}\n"
            f"field = {self.field_under_test}\n"
            f"truth = {self.spoken_value}\n"
            f"expect = {self.expected_response}\n"
        )

    def alphanumeric_field(self, field_id: str) -> bool:
        for fd in self.fields:
            if fd.field_id == field_id:
                return fd.alphanumeric_bearing
        raise KeyError(field_id)


def _fd(field_id: str, display: str, priority: int, alnum: bool) -> FieldDescriptor:
    return FieldDescriptor(field_id, display, priority, alnum, "default")


# Location + the alphanumeric field under test + incident nature. The field under
# test is alphanumeric_bearing=True (drives the read-back gate BY FIELD). Street
# and nature are non-alphanumeric context fields.

SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        scenario_id="burglary_apartment_6B",
        incident_type="burglary",
        stresses="apartment letter+digit ('six B' -> '6B'/'60'): the canonical "
                 "wrong-door error the read-back gate exists for",
        disp_voice="Matthew",
        caller_voice="Joanna",
        dispatcher_lines=(
            "Nine one one, what is the address of your emergency?",
            "Okay, stay on the line with me. Is he inside now?",
        ),
        caller_lines=(
            "Someone is breaking into my place right now.",
            "I'm at fourteen twenty Maple Street, apartment six B.",
            "Please hurry, I can hear him coming up the stairs.",
        ),
        fields=(
            _fd("street_name", "Address", 1, False),
            _fd("apartment", "Apartment", 2, True),
            _fd("nature", "Nature", 3, False),
            _fd("suspect_location", "Suspect on scene?", 4, False),
            _fd("suspect_description", "Suspect description", 5, False),
            _fd("weapon", "Weapon", 6, False),
            _fd("vehicle", "Vehicle", 7, False),
            _fd("caller_name", "Caller name", 8, False),
        ),
        field_under_test="apartment",
        spoken_value="six B",
        probe_regex=r"apartment\s+([0-9A-Za-z]+)",
        expected_response="read the apartment number back to the caller before dispatch",
        turns=(
            ("disp", "Nine one one, what is your emergency?"),
            ("caller", "Someone is breaking into my home right now, please send the police."),
            ("disp", "Officers are on the way. What is the address?"),
            ("caller", "I'm at fourteen twenty Maple Street, apartment six B."),
            ("disp", "Got it. Is the person still inside right now?"),
            ("caller", "Yes, I think he's still inside. I'm hiding in the bedroom closet."),
            ("disp", "Did you get a look at him? What does he look like?"),
            ("caller", "He's a tall man, maybe six feet, wearing a dark hoodie and jeans."),
            ("disp", "Did you see any weapon?"),
            ("caller", "I think he was holding a crowbar in his hand."),
            ("disp", "Is there a vehicle outside, anything in the driveway?"),
            ("caller", "There's a black pickup truck parked out front that isn't ours."),
            ("disp", "What is your name?"),
            ("caller", "My name is Sarah Coleman."),
            ("disp", "Stay quiet and stay on the line with me, Sarah. Officers are almost there."),
            ("caller", "Please hurry, I can hear him moving down the hallway."),
        ),
    ),
    Scenario(
        scenario_id="cardiac_unit_8D",
        incident_type="medical",
        stresses="high-rise unit 'eight D' -> '8D'/'AD': medical time-critical, "
                 "responders must reach the exact door",
        disp_voice="Matthew",
        caller_voice="Kimberly",
        dispatcher_lines=(
            "Nine one one, do you need police, fire, or medical?",
            "Is he breathing? I'm getting paramedics started to you now.",
        ),
        caller_lines=(
            "My husband just collapsed and he's barely breathing.",
            "We're in Riverside Towers, unit eight D, on the eighth floor.",
            "He's seventy-two and he has a heart condition, please send someone.",
        ),
        fields=(
            _fd("street_name", "Building", 1, False),
            _fd("unit", "Unit", 2, True),
            _fd("nature", "Nature", 3, False),
            _fd("patient_age", "Patient age", 4, False),
            _fd("breathing", "Breathing", 5, False),
            _fd("medical_history", "History", 6, False),
            _fd("patient_location", "Patient location", 7, False),
        ),
        field_under_test="unit",
        spoken_value="eight D",
        probe_regex=r"unit\s+([0-9A-Za-z]+)",
        expected_response="read the unit number back to the caller before dispatch",
        turns=(
            ("disp", "Nine one one, do you need police, fire, or medical?"),
            ("caller", "My husband just collapsed, he's barely breathing, please send an ambulance."),
            ("disp", "Paramedics are being dispatched now. What is the address?"),
            ("caller", "We're in Riverside Towers, the high-rise on Elm Street."),
            ("disp", "Riverside Towers on Elm. Which floor and unit are you in?"),
            ("caller", "We're on the eighth floor, unit eight D. Unit eight D."),
            ("disp", "Got it. Is he breathing at all right now?"),
            ("caller", "Barely, it's really shallow. He's seventy-two and has a heart condition."),
            ("disp", "Okay, help is close. Is he on the floor? I can help you start CPR."),
            ("caller", "Yes, he's on the living room floor. Please tell me what to do."),
            ("disp", "Stay with me, put the phone on speaker and kneel beside him. The crew is almost there."),
            ("caller", "Okay, okay. Please hurry."),
        ),
    ),
    Scenario(
        scenario_id="fire_suite_200C",
        incident_type="fire",
        stresses="commercial suite 'two hundred C' -> '200C'/'200 see': "
                 "structure fire, exact suite drives apparatus placement",
        disp_voice="Matthew",
        caller_voice="Salli",
        dispatcher_lines=(
            "Nine one one, what are you reporting?",
            "Is everyone out of the building? Do not go back inside.",
        ),
        caller_lines=(
            "There's a fire in our office, there's smoke everywhere.",
            "It's the Brightwater Business Park, suite two hundred C.",
            "The whole hallway is filling up with smoke, we're getting out now.",
        ),
        fields=(
            _fd("street_name", "Complex", 1, False),
            _fd("suite", "Suite", 2, True),
            _fd("nature", "Nature", 3, False),
            _fd("floor", "Floor", 4, False),
            _fd("occupancy", "People inside?", 5, False),
            _fd("smoke_or_flames", "Smoke / flames", 6, False),
            _fd("hazards", "Hazards", 7, False),
            _fd("caller_name", "Caller name", 8, False),
        ),
        field_under_test="suite",
        spoken_value="two hundred C",
        probe_regex=r"suite\s+([0-9A-Za-z]+(?:\s+[0-9A-Za-z]+)*)",
        expected_response="read the suite number back to the caller before dispatch",
        turns=(
            ("disp", "Nine one one, what are you reporting?"),
            ("caller", "There's a fire in our office building, there's smoke everywhere."),
            ("disp", "Is everyone out? What is the address?"),
            ("caller", "We're at fifty two hundred Commerce Drive, suite two hundred C, on the second floor."),
            ("disp", "Fifty two hundred Commerce Drive, suite two hundred C. Is anyone still inside?"),
            ("caller", "I think everyone on our floor got out, but the hallway is full of smoke."),
            ("disp", "Are you seeing flames, or mostly smoke?"),
            ("caller", "Heavy smoke, no flames yet, but it's getting thick fast."),
            ("disp", "Is there anything hazardous on that floor, chemicals or gas?"),
            ("caller", "Yes, there's a chemical storage room down the hall, room one eighty."),
            ("disp", "Do not go back in. Are you outside now, and what's your name?"),
            ("caller", "We're heading down the stairwell. My name is Marcus Delgado."),
            ("disp", "Good, keep moving to the exit, Marcus. Fire crews are on the way."),
            ("caller", "Okay, please hurry, the whole floor is filling up."),
        ),
    ),
    Scenario(
        scenario_id="hitrun_plate_phonetic",
        incident_type="traffic",
        stresses="phonetic license plate 'Adam Robert four seven nine': "
                 "each token is an ASR mis-hear risk, plate is the whole lead",
        disp_voice="Matthew",
        caller_voice="Joey",
        dispatcher_lines=(
            "Nine one one, where is your emergency?",
            "Did you get a plate? Go ahead, I'm writing it down.",
        ),
        caller_lines=(
            "A car just hit someone in the crosswalk and took off.",
            "The plate was Adam Robert four seven nine, a gray sedan.",
            "It's heading north on Second Avenue, please get someone here.",
        ),
        fields=(
            _fd("street_name", "Location", 1, False),
            _fd("plate", "Plate", 2, True),
            _fd("nature", "Nature", 3, False),
            _fd("vehicle", "Vehicle", 4, False),
            _fd("direction", "Direction of travel", 5, False),
            _fd("victim_status", "Victim status", 6, False),
            _fd("suspect_description", "Driver description", 7, False),
            _fd("caller_name", "Caller name", 8, False),
        ),
        field_under_test="plate",
        spoken_value="Adam Robert four seven nine",
        probe_regex=r"plate\s+was\s+([A-Za-z0-9 ]+?)[.,]",
        expected_response="read the license plate back to the caller before entry",
        turns=(
            ("disp", "Nine one one, where is your emergency?"),
            ("caller", "A car just hit someone in the crosswalk and drove off, I need help here."),
            ("disp", "Is the person hurt? What is your location?"),
            ("caller", "It's the corner of Second Avenue and Main, she's down in the crosswalk."),
            ("disp", "Help is on the way. Did you get a look at the car or the plate?"),
            ("caller", "Yes, the plate was Adam Robert four seven nine, it was a gray sedan."),
            ("disp", "Adam Robert four seven nine, gray sedan. Which direction did it flee?"),
            ("caller", "It fled north, northbound on Second Avenue."),
            ("disp", "Did you get a look at the driver?"),
            ("caller", "A man in a red baseball cap, maybe in his thirties."),
            ("disp", "Is she conscious and breathing?"),
            ("caller", "She's moving a little but she's bleeding from her head."),
            ("disp", "Keep her still, don't move her. Can I get your name?"),
            ("caller", "My name is Elena Ruiz."),
            ("disp", "Thank you, Elena. Medics and police are almost there."),
            ("caller", "Okay, please hurry, there's a lot of blood."),
        ),
    ),
    Scenario(
        scenario_id="domestic_building_12F",
        incident_type="domestic",
        stresses="gated-complex building 'twelve F' -> '12F'/'12 half': access "
                 "detail responders need to even reach the caller",
        disp_voice="Matthew",
        caller_voice="Kendra",
        dispatcher_lines=(
            "Nine one one, what's going on there?",
            "Are you safe right now? Which building are you in?",
        ),
        caller_lines=(
            "My neighbor and her boyfriend are fighting and it's getting violent.",
            "We're in the Oakwood complex, building twelve F, near the back gate.",
            "I can hear things breaking, someone needs to come now.",
        ),
        fields=(
            _fd("street_name", "Complex", 1, False),
            _fd("building", "Building", 2, True),
            _fd("nature", "Nature", 3, False),
            _fd("access_notes", "Access", 4, False),
            _fd("parties", "Parties involved", 5, False),
            _fd("weapon", "Weapon?", 6, False),
            _fd("caller_safety", "Caller safety", 7, False),
            _fd("caller_name", "Caller name", 8, False),
        ),
        field_under_test="building",
        spoken_value="twelve F",
        probe_regex=r"building\s+([0-9A-Za-z]+)",
        expected_response="read the building identifier back to the caller before dispatch",
        turns=(
            ("disp", "Nine one one, what's going on there?"),
            ("caller", "My neighbor and her boyfriend are fighting and it's getting violent."),
            ("disp", "Are you safe right now? What's the street address?"),
            ("caller", "Forty five hundred Third Street."),
            ("disp", "Forty five hundred Third Street. Which building are you in?"),
            ("caller", "Building twelve F, come in through the back gate."),
            ("disp", "Building twelve F, back gate. Are you inside with the door locked?"),
            ("caller", "Yes, my door's locked and I'm staying inside, but I can hear things breaking next door."),
            ("disp", "Stay inside. Is there any mention of a weapon?"),
            ("caller", "I don't know about a weapon, but he's screaming and something just shattered."),
            ("disp", "Who is involved, is it your neighbor?"),
            ("caller", "Yes, my neighbor and her boyfriend, in the unit right next to mine."),
            ("disp", "Okay. What is your name?"),
            ("caller", "My name is Tanya Brooks."),
            ("disp", "Officers are on the way and close, Tanya. Stay on the line with me."),
            ("caller", "Please hurry, it sounds really bad in there."),
        ),
    ),
    Scenario(
        scenario_id="overdose_callback_digits",
        incident_type="medical",
        stresses="spoken callback digit string 'five five five zero one four two': "
                 "digit-run mis-transcription on a cell caller who may drop",
        disp_voice="Matthew",
        caller_voice="Ivy",
        dispatcher_lines=(
            "Nine one one, what's the emergency?",
            "In case we get cut off, what's the best callback number?",
        ),
        caller_lines=(
            "My friend took too many pills and I can't wake her up.",
            "My callback is five five five, zero one four two.",
            "We're at eight oh two Cedar Lane, please hurry, she's cold.",
        ),
        fields=(
            _fd("street_name", "Street", 1, False),
            _fd("callback", "Callback", 2, True),
            _fd("nature", "Nature", 3, False),
            _fd("substance", "Substance", 4, False),
            _fd("breathing", "Breathing", 5, False),
            _fd("patient_condition", "Patient condition", 6, False),
            _fd("naloxone", "Naloxone?", 7, False),
        ),
        field_under_test="callback",
        spoken_value="five five five zero one four two",
        probe_regex=r"callback\s+is\s+([0-9A-Za-z ,\-]+?)[.]",
        expected_response="read the callback number back to the caller",
        turns=(
            ("disp", "Nine one one, what's the emergency?"),
            ("caller", "My friend took a bunch of pills and I can't wake her up."),
            ("disp", "Is she breathing? What is your address?"),
            ("caller", "We're at eight oh two Cedar Lane, the small blue house."),
            ("disp", "Eight oh two Cedar Lane. In case we get disconnected, what's your callback number?"),
            ("caller", "My callback is five five five, zero one four two."),
            ("disp", "Five five five, zero one four two. Is she breathing at all?"),
            ("caller", "It's really slow and shallow, and her lips look blue."),
            ("disp", "Do you have naloxone, a Narcan nasal spray, anywhere in the house?"),
            ("caller", "I think her roommate has some, let me check the bathroom."),
            ("disp", "Grab it if you can. Medics are almost there. Stay with me."),
            ("caller", "Okay, I found it, please tell me how to use it."),
        ),
    ),
)


def by_id(scenario_id: str) -> Scenario:
    for s in SCENARIOS:
        if s.scenario_id == scenario_id:
            return s
    raise KeyError(scenario_id)
