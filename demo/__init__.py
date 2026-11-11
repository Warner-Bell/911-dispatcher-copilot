"""911 Copilot Demo Surface.

A runnable presentation layer over the 911 Dispatcher Copilot engine. Owns the
clock, paces audio to Amazon Transcribe, feeds finals into the engine, schedules
Turns, projects each Turn outcome into typed events, serves a localhost
dashboard, records every event to JSONL, and replays a recording with no AWS
dependency. The engine's human suggest-and-confirm gate is the only path to a
CAD write; the demo adds no write path.

See `.kiro/specs/911-copilot-demo-surface/` for requirements and design.
"""
