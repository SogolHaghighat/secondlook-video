"""The trace: one JSON line per record, appended to a file, plus a live console line.

This file is the only complete record of a run, so records store full tool outputs
(including complete VLM answers), not references.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def format_console_line(record: dict) -> str | None:
    """One readable line per trace record; None means do not print."""
    record_type = record["record_type"]
    step_label = f"[step {record.get('step_number', '-')}]"

    if record_type == "run_start":
        return (f"== run start: video {record['video_id'][:16]}, "
                f"{record['duration_seconds']:.2f}s ==")

    if record_type == "planner_decision":
        location = ""
        if record.get("segment_start") is not None:
            location = f" segment {record['segment_start']:.2f}-{record['segment_end']:.2f}s"
        if record.get("attended_question_id") is not None:
            location = f" question #{record['attended_question_id']}"
        if record.get("consolidation_attempt") is not None:
            location += f" attempt {record['consolidation_attempt']}"
        tokens = record["prompt_tokens"] + record["completion_tokens"]
        if record["outcome"] == "error":
            reason = record.get("last_validation_error") or record.get("error_message")
            return f"{step_label} planner  {record['phase']}{location}: FAILED ({reason}) [{tokens} tokens]"
        if record["outcome"] == "declined":
            return f"{step_label} planner  {record['phase']}{location}: declined to act [{tokens} tokens]"
        return (f"{step_label} planner  {record['phase']}{location} -> {record['tool_name']} "
                f"[{tokens} tokens, {record['latency_seconds']:.2f}s, "
                f"{record['retries_used']} retries]")

    if record_type == "tool_step":
        budgets = record["budgets"]
        detail = ""
        if record["status"] != "ok":
            detail = f" | {record['error_message']}"
        elif record["tool_name"] in ("ask_vlm", "glance"):
            answer_text = record["data"].get("answer") or record["data"].get("profile_text", "")
            detail = f" | {answer_text[:110]!r}..."
        elif record["tool_name"] == "write_memory":
            detail = " | " + ", ".join(result["op"] for result in record["data"].get("results", []))
        elif record["tool_name"] == "segment":
            detail = f" | {len(record['data'].get('segments', []))} segments"
        if record["warnings"]:
            detail += f" | WARNINGS: {record['warnings']}"
        return (f"{step_label} tool     {record['tool_name']} {record['status']} "
                f"[{record['latency_seconds']:.1f}s | VLM calls {budgets['vlm_calls_used']}/"
                f"{budgets['max_vlm_calls']}, planner tokens {budgets['planner_tokens_used']}/"
                f"{budgets['max_planner_tokens']}]{detail}")

    if record_type == "plan_step":
        return f"{step_label} plan     {record['plan_text'][:150]!r}..."
    if record_type == "segmentation_choice":
        arguments_used = record["arguments_used"]
        return (f"{step_label} segment  source={record['source']}, "
                f"scenes_counted={arguments_used.get('scenes_counted')}, "
                f"target={arguments_used.get('target_segment_count')}, "
                f"{record['segments_after_merge']} segments (cap {record['segment_cap']}) "
                f"| {(arguments_used.get('reason') or '')[:200]}")
    if record_type == "checkpoint":
        if record.get("checkpoint_kind") == "critic":
            return None      # run_critic announces its review itself
        return f"{step_label} checkpoint: {record['decision']} ({record['reason']})"
    if record_type == "run_end":
        consolidation = record.get("consolidation_status", "not recorded")
        return (f"== run end: {record['status']} (consolidation: {consolidation}) "
                f"{record.get('error_message') or ''} ==")
    if record_type == "notice_skipped":
        return f"{step_label} notice skipped ({record['reason']})"
    if record_type == "consolidation_end":
        return (f"{step_label} consolidation: {record['status']} "
                f"[{record['consolidation_tokens_used']} tokens]")
    return None


class TraceLogger:
    def __init__(self, trace_file_path: Path, echo_to_console: bool = False):
        self.trace_file_path = Path(trace_file_path)
        self.trace_file_path.parent.mkdir(parents=True, exist_ok=True)
        self._trace_file = open(self.trace_file_path, "a", encoding="utf-8")
        self.echo_to_console: bool = echo_to_console

    def announce(self, message: str) -> None:
        """Console only, not written to the file. For 'waiting on the planner' lines."""
        if self.echo_to_console:
            print(message, flush=True)

    def write_record(self, record_type: str, **fields) -> None:
        """Append one record. `record_type` is for example "run_start" or "tool_step"."""
        record = {
            "record_type": record_type,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **fields,
        }
        # default=str keeps a logging problem (e.g. a Path) from crashing a run
        self._trace_file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._trace_file.flush()   # a crash mid-run must not lose earlier steps
        if self.echo_to_console:
            try:
                console_line = format_console_line(record)
                if console_line:
                    print(console_line, flush=True)
            except Exception:       # a display problem must never crash a run
                pass

    def close(self) -> None:
        self._trace_file.close()

    def __enter__(self) -> "TraceLogger":
        return self

    def __exit__(self, *exception_info) -> None:
        self.close()