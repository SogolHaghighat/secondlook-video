"""Reading traces back: records, the state a consolidation re-run continues from, and a
short summary for the console."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def load_records(trace_file_path: Path) -> list[dict]:
    lines = Path(trace_file_path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def read_trace_state(trace_file_path: Path) -> tuple[int, str | None]:
    """Last step number and the plan text of an earlier trace; (0, None) if there is no trace."""
    if not Path(trace_file_path).exists():
        return 0, None
    last_step_number, plan_text = 0, None
    for record in load_records(trace_file_path):
        last_step_number = max(last_step_number, record.get("step_number") or 0)
        if record["record_type"] == "plan_step":
            plan_text = record.get("plan_text")
    return last_step_number, plan_text


def summarize_trace(trace_file_path: Path) -> str:
    """Counts of records, tool outcomes and planner outcomes, the segmentation choice and
    the warnings seen, as plain text."""
    record_type_counts: Counter = Counter()
    tool_step_outcomes: Counter = Counter()
    planner_outcomes: Counter = Counter()
    warnings_seen: list[str] = []
    segmentation_records: list[dict] = []

    for record in load_records(trace_file_path):
        record_type = record["record_type"]
        record_type_counts[record_type] += 1
        if record_type == "tool_step":
            tool_step_outcomes[(record["tool_name"], record["status"])] += 1
            warnings_seen.extend(record.get("warnings") or [])
        elif record_type == "planner_decision":
            planner_outcomes[(record["phase"], record["outcome"])] += 1
        elif record_type == "segmentation_choice":
            segmentation_records.append(record)

    lines = ["--- Trace summary ---",
             f"records: {dict(record_type_counts)}",
             f"tool steps (tool, status): {dict(tool_step_outcomes)}",
             f"planner decisions (phase, outcome): {dict(planner_outcomes)}"]
    for segmentation_record in segmentation_records:
        lines.append("segmentation: " + str({key: segmentation_record[key] for key in (
            "source", "arguments_used", "segment_cap",
            "segments_before_merge", "segments_after_merge")}))
    lines.append(f"warnings: {warnings_seen or 'none'}")
    return "\n".join(lines)
