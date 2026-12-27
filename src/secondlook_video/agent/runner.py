"""Starting a run: the database row, the trace file, the run context, and the loop.

Two entry points, used by the `run` and `consolidate` commands:

  run_agent(...)               a full run on an ingested video
  consolidate_existing_run(...) only the consolidation (tidy, events, summary) of a stored run

What consolidate_existing_run does and does not do:
  - It continues the original run's step numbers and restores its plan from the original
    trace, so the prompts match a real run.
  - It uses the CURRENT settings, not those of the original run.
  - It writes a separate trace, <run_id>_consolidation_<timestamp>.jsonl, and leaves the
    original trace alone.
  - It does not change the status stored for the run.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..config import Settings
from ..memory import views
from ..storage.frames import FrameIndex
from ..storage.models import Run, Video
from ..tracing.logger import TraceLogger
from ..tracing.reader import read_trace_state
from ..vlm_client import VLMClient
from .consolidation import consolidation_trace_fields, run_consolidation
from .context import RunContext
from .loop import run_agent_loop
from .phases import consolidation_phase_names
from .planner import PlannerClient
from .helpers import write_trace_event


class ConsolidationRefused(RuntimeError):
    """The stored run cannot be consolidated as asked (unknown run, events already written)."""


@dataclass
class RunResult:
    run_id: str
    status: str                  # "finished", "failed", "budget_exhausted" or "consolidation_only"
    trace_file_path: Path
    run_context: RunContext
    elapsed_seconds: float = 0.0
    consolidation_fields: dict | None = None


def new_run_id() -> str:
    return f"run_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_agent"


def run_agent(settings: Settings, frame_index: FrameIndex, video: Video,
              planner_client: PlannerClient, vlm_client: VLMClient,
              consolidate: bool = True) -> RunResult:
    """One full run. The run's row is written first and its status updated at the end,
    even when the run crashes."""
    run_id = new_run_id()
    with frame_index.sessions.begin() as session:
        session.add(Run(
            run_id=run_id, video_id=video.video_id, kind="agent",
            planner_model=settings.planner_model, config=settings.for_trace(),
            started_at=datetime.now(timezone.utc).isoformat(), status="running",
        ))

    trace_file_path = settings.traces_directory / f"{run_id}.jsonl"
    trace_logger = TraceLogger(trace_file_path, echo_to_console=True)
    run_context = RunContext.create(
        video=video, frame_index=frame_index, session_factory=frame_index.sessions,
        run_id=run_id, settings=settings, vlm_client=vlm_client, trace_logger=trace_logger,
    )

    final_status = "failed"
    start_time = time.perf_counter()
    try:
        final_status = run_agent_loop(run_context, planner_client, consolidate=consolidate)
    finally:
        elapsed_seconds = time.perf_counter() - start_time
        with frame_index.sessions.begin() as session:
            run_row = session.get(Run, run_id)
            run_row.status = final_status
            run_row.finished_at = datetime.now(timezone.utc).isoformat()
        trace_logger.close()

    return RunResult(run_id=run_id, status=final_status, trace_file_path=trace_file_path,
                     run_context=run_context, elapsed_seconds=elapsed_seconds)


def consolidate_existing_run(settings: Settings, frame_index: FrameIndex, run_id: str,
                             planner_client: PlannerClient,
                             phase_names: list[str] | None = None) -> RunResult:
    """Run only the consolidation of a stored run. Needs no VLM server. Refuses to run the
    events phase again on a run that already has events (they would be added twice)."""
    with frame_index.sessions() as session:
        run_row = session.get(Run, run_id)
        if run_row is None:
            raise ConsolidationRefused(f"no run {run_id!r} in this database")
        video_id = run_row.video_id
        event_count = len(views.read_events(session, run_id))
    video = frame_index.resolve_video(video_id)

    phase_names = phase_names or consolidation_phase_names()
    if "consolidate_events" in phase_names and event_count > 0:
        raise ConsolidationRefused(
            f"run {run_id} already has {event_count} event(s); running consolidate_events again "
            "would add them a second time. Use --phases consolidate_summary (or consolidate_tidy), "
            "or point --db at a copy of the database made before consolidation.")

    last_step_number, plan_text = read_trace_state(settings.traces_directory / f"{run_id}.jsonl")
    if plan_text is None:
        print("Warning: no plan found in the original trace; the prompts will have no "
              "'Current plan' section.")

    trace_file_path = (settings.traces_directory
                       / f"{run_id}_consolidation_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.jsonl")
    trace_logger = TraceLogger(trace_file_path, echo_to_console=True)
    run_context = RunContext.create(
        video=video, frame_index=frame_index, session_factory=frame_index.sessions,
        run_id=run_id, settings=settings, trace_logger=trace_logger,
    )
    run_context.step_number = last_step_number      # continue after the original run's steps
    run_context.current_plan = plan_text

    write_trace_event(run_context, "run_start", video_id=video.video_id,
                      duration_seconds=video.duration, settings=run_context.versions,
                      mode="consolidate_only", phases=phase_names)
    final_status = "crashed"
    consolidation_fields = {"consolidation_status": "not_run", "failed_consolidation_phases": []}
    try:
        outcomes = run_consolidation(run_context, planner_client, phase_names)
        consolidation_fields = consolidation_trace_fields(outcomes)
        final_status = "consolidation_only"
    finally:
        write_trace_event(run_context, "run_end", status=final_status, error_message=None,
                          budgets=asdict(run_context.budgets), **consolidation_fields)
        trace_logger.close()

    return RunResult(run_id=run_id, status=final_status, trace_file_path=trace_file_path,
                     run_context=run_context, consolidation_fields=consolidation_fields)
