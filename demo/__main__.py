"""Entry_Point: `python -m demo` (Requirement 1).

Selects a mode from mutually exclusive `--audio | --scenario | --replay` (exactly
one required, Requirement 1.4, 1.5), accepts the shared flags (Requirement 1.7),
documents every flag once in `--help` (Requirement 1.8), and dispatches to the
live runner, the scenario adapter, or the replayer. `--headless` runs the mode
with the Recorder active and no Server (Requirement 1.6).
"""

from __future__ import annotations

import argparse
import asyncio
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="demo",
        description="911 Copilot Demo Surface: live, scenario, or replay.",
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audio", metavar="PATH", help="run live on this audio file")
    mode.add_argument("--scenario", metavar="ID", help="run live on a synthesized Polly scenario")
    mode.add_argument("--replay", metavar="PATH", help="replay a recorded JSONL run (no AWS)")

    # shared flags (Requirement 1.7), each documented once (Requirement 1.8)
    p.add_argument("--incident", default="structure_fire", help="incident type (default: structure_fire)")
    p.add_argument("--catalog", metavar="PATH", help="explicit catalog JSON (overrides --incident)")
    p.add_argument("--layout", choices=["auto", "mono", "stereo"], default="auto",
                   help="channel layout (default: auto)")
    p.add_argument("--start", type=float, metavar="S", help="decode start offset in seconds")
    p.add_argument("--end", type=float, metavar="S", help="decode end offset in seconds")
    p.add_argument("--region", default="us-east-1", help="AWS region (default: us-east-1)")
    p.add_argument("--autopilot", action="store_true", help="enable the simulated dispatcher")
    p.add_argument("--record", metavar="PATH", help="recording output path")
    p.add_argument("--model", metavar="ID",
                   help="override the extraction model id / inference-profile "
                        "(demo-only; default: engine default nova-micro)")
    p.add_argument("--cad-ack-delay", type=float, default=0.8, dest="cad_ack_delay",
                   help="mock CAD ack delay in audio-clock seconds (default: 0.8)")
    p.add_argument("--port", type=int, default=8765, help="server port (default: 8765)")
    p.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier (default: 1.0)")
    p.add_argument("--replay-suppress-confirms", dest="replay_suppress_confirms",
                   action="store_true", default=True,
                   help="suppress the recorded confirm chain in replay (default: on)")
    p.add_argument("--no-replay-suppress-confirms", dest="replay_suppress_confirms",
                   action="store_false", help="re-emit the recorded confirm chain in replay")
    p.add_argument("--headless", action="store_true",
                   help="run the mode with the recorder active and no server")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.autopilot and args.headless:
        # the Autopilot acts only by posting to the Server (Requirement 12.2);
        # with no server there is nothing for it to drive
        parser.error("--autopilot posts to the server; it cannot run with --headless")
    serve = not args.headless
    if args.replay:
        from . import replay
        asyncio.run(replay.run_replay(args, serve=serve))
    elif args.scenario:
        from . import scenarios
        asyncio.run(scenarios.run_scenario(args, serve=serve))
    else:
        from . import runner
        asyncio.run(runner.run_live(args, serve=serve))
    return 0


if __name__ == "__main__":
    sys.exit(main())
