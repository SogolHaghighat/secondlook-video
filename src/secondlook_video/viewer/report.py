"""Static HTML report for one run: summary, events, a timeline of moments with evidence
thumbnails, all open questions and the full step log.

Built from the run's trace and its memory. Given the trace of a consolidate-only run
(<run_id>_consolidation_<timestamp>.jsonl) it shows the whole story: the original run's
steps, a divider, then the consolidation steps. The status and budgets shown are the
original run's; the consolidation status is the re-run's.
"""
from __future__ import annotations

import base64
import html
import io
import json
from datetime import datetime
from pathlib import Path

from PIL import Image
from sqlalchemy import select

from ..memory import views
from ..storage.frames import FrameIndex
from ..storage.models import OpenQuestion
from ..tracing.reader import load_records

STYLE = """
body{font-family:system-ui,sans-serif;margin:24px;max-width:1200px;color:#222}
h1,h2{margin-bottom:6px} .stats span{display:inline-block;margin-right:18px}
.axis,.lanes{position:relative;width:100%} .lanes{margin-bottom:10px}
.moment-bar{position:absolute;height:22px;box-sizing:border-box;border:1px solid #fff;
 font-size:11px;overflow:hidden;white-space:nowrap;padding:2px 3px;color:#fff;border-radius:3px}
.coarse{background:#4a78b0} .fine{background:#c0662b}
.tick{position:absolute;font-size:10px;color:#777;border-left:1px solid #ccc;padding-left:2px}
table{border-collapse:collapse;width:100%;font-size:13px} td,th{border-bottom:1px solid #ddd;
 padding:4px 6px;vertical-align:top;text-align:left} .failed{background:#fde8e8}
.divider td{background:#eef;font-weight:bold}
.thumbs img{height:70px;margin-right:4px;border-radius:3px} details{font-size:12px;color:#444}
pre{white-space:pre-wrap;max-width:900px} .summary{white-space:pre-wrap;max-width:900px}
"""

# Trace records shown as one generic row (their fields as JSON) in the step log.
GENERIC_RECORD_TYPES = ("plan_step", "segmentation_choice", "checkpoint", "notice_skipped",
                        "consolidation_phase", "consolidation_end", "consolidation_skipped")
BAD_STATUSES = ("failed", "skipped_budget", "partial")
TICK_STEPS_SECONDS = (10, 30, 60, 120, 300, 600, 900, 1800, 3600)


def choose_tick_step(duration: float, max_ticks: int = 24) -> int:
    """Smallest round step that gives at most max_ticks labels on the time axis."""
    for step in TICK_STEPS_SECONDS:
        if duration / step <= max_ticks:
            return step
    return TICK_STEPS_SECONDS[-1]


def clock_label(seconds: float) -> str:
    whole_seconds = int(seconds)
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def thumbnail_data_uri(frame_index: FrameIndex, frame_id: str) -> str | None:
    frame = frame_index.get(frame_id)
    if frame is None:
        return None
    with Image.open(frame_index.abs_path(frame)) as image:
        image.thumbnail((220, 220))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def assign_lanes(moments) -> tuple[dict, int]:
    """Greedy lane assignment so overlapping moments do not draw on top of each other."""
    lane_end_times: list[float] = []
    lane_of_moment: dict = {}
    for moment in sorted(moments, key=lambda item: item.t_start):
        for lane_index, lane_end in enumerate(lane_end_times):
            if moment.t_start >= lane_end:
                lane_end_times[lane_index] = moment.t_end
                lane_of_moment[moment.moment_id] = lane_index
                break
        else:
            lane_end_times.append(moment.t_end)
            lane_of_moment[moment.moment_id] = len(lane_end_times) - 1
    return lane_of_moment, len(lane_end_times)


def timeline_html(moments, duration: float) -> str:
    parts = ['<div class="axis" style="height:18px">']
    for tick_second in range(0, int(duration) + 1, choose_tick_step(duration)):
        parts.append(f'<div class="tick" style="left:{tick_second / duration * 100:.2f}%">'
                     f'{clock_label(tick_second)}</div>')
    parts.append("</div>")
    for level in ("coarse", "fine"):
        level_moments = [moment for moment in moments if moment.level == level]
        lane_of_moment, lane_count = assign_lanes(level_moments)
        parts.append(f'<div class="lanes" style="height:{max(lane_count, 1) * 26}px">')
        for moment in level_moments:
            left = moment.t_start / duration * 100
            width = max((moment.t_end - moment.t_start) / duration * 100, 0.4)
            top = lane_of_moment[moment.moment_id] * 26
            parts.append(
                f'<div class="moment-bar {level}" style="left:{left:.2f}%;width:{width:.2f}%;top:{top}px" '
                f'title="{html.escape(moment.caption[:400])}">m{moment.moment_id} '
                f'{moment.t_start:.0f}-{moment.t_end:.0f}s</div>')
        parts.append("</div>")
    return "".join(parts)


def event_rows_html(events) -> str:
    rows = []
    for event in events:
        member_text = ", ".join(
            f"m{moment.moment_id} {moment.t_start:.0f}-{moment.t_end:.0f}s"
            for moment in sorted(event.moments, key=lambda moment: moment.t_start))
        rows.append(
            f"<tr><td>ev{event.event_id}</td><td>{html.escape(event.title)}</td>"
            f"<td>{event.confidence:.2f}</td><td>{html.escape(member_text)}</td>"
            f"<td>{html.escape(event.description or '')}</td></tr>")
    return "".join(rows)


def summarize_arguments(tool_name: str, arguments: dict) -> str:
    if tool_name == "ask_vlm":
        return f"{arguments.get('start_seconds')}-{arguments.get('end_seconds')}s"
    if tool_name == "write_memory":
        return ", ".join(operation.get("op", "?") for operation in arguments.get("operations", []))
    if tool_name == "segment":
        return f"{arguments.get('strategy')} x{arguments.get('target_segment_count')}"
    if tool_name == "critic_review":
        return f"{arguments.get('verdict')}, {len(arguments.get('gap_questions') or [])} gap question(s)"
    return ""


def step_log_html(records: list[dict], include_reasoning: bool, include_prompts: bool) -> str:
    rows = ["<table><tr><th>step</th><th>kind</th><th>what</th><th>result</th><th>tokens</th><th>sec</th></tr>"]
    for record in records:
        record_type = record["record_type"]
        step = record.get("step_number", "")
        if record_type == "divider":
            rows.append(f'<tr class="divider"><td colspan="6">{html.escape(record["text"])}</td></tr>')
        elif record_type == "planner_decision":
            where = ""
            if record.get("segment_start") is not None:
                where = f" segment {record['segment_start']:.1f}-{record['segment_end']:.1f}s"
            if record.get("attended_question_id") is not None:
                where = f" question #{record['attended_question_id']}"
            if record.get("consolidation_attempt") is not None:
                where += f" attempt {record['consolidation_attempt']}"
            reasoning = ""
            if include_prompts and record.get("user_prompt"):
                reasoning += (f"<details><summary>prompt</summary><pre>"
                              f"{html.escape(record['system_prompt'])}\n\n---\n\n"
                              f"{html.escape(record['user_prompt'])}</pre></details>")
            if include_reasoning and record.get("reasoning_text"):
                reasoning += f"<details><summary>reasoning</summary><pre>{html.escape(record['reasoning_text'])}</pre></details>"
            if record.get("response_text"):
                reasoning += f"<details><summary>response text</summary><pre>{html.escape(record['response_text'])}</pre></details>"
            css_class = "failed" if record["outcome"] == "error" else ""
            rows.append(
                f'<tr class="{css_class}"><td>{step}</td><td>planner</td>'
                f"<td>{record['phase']}{where}{reasoning}</td>"
                f"<td>{record['outcome']} {record.get('tool_name') or ''}</td>"
                f"<td>{record['prompt_tokens'] + record['completion_tokens']}</td>"
                f"<td>{record['latency_seconds']:.0f}</td></tr>")
        elif record_type == "tool_step":
            detail = html.escape(summarize_arguments(record["tool_name"], record["arguments"]))
            if record["status"] != "ok":
                detail += f" | {html.escape(record['error_message'] or '')}"
            elif record["tool_name"] == "ask_vlm":
                detail += f"<details><summary>answer</summary><pre>{html.escape(record['data']['answer'])}</pre></details>"
            css_class = "failed" if record["status"] != "ok" else ""
            rows.append(
                f'<tr class="{css_class}"><td>{step}</td><td>tool</td>'
                f"<td>{record['tool_name']} {detail}</td><td>{record['status']}</td><td></td>"
                f"<td>{record['latency_seconds']:.1f}</td></tr>")
        elif record_type in GENERIC_RECORD_TYPES:
            text = record.get("plan_text") or json.dumps(
                {key: value for key, value in record.items() if key not in ("record_type", "timestamp_utc", "run_id")},
                ensure_ascii=False)
            css_class = "failed" if record.get("status") in BAD_STATUSES else ""
            rows.append(f'<tr class="{css_class}"><td>{step}</td><td>{record_type}</td>'
                        f"<td colspan='4'>{html.escape(text[:800])}</td></tr>")
    rows.append("</table>")
    return "".join(rows)


def build_report(trace_file_path: Path, frame_index: FrameIndex,
                 include_reasoning: bool = True, include_prompts: bool = True) -> str:
    """The report as one self-contained HTML document (thumbnails are embedded)."""
    trace_file_path = Path(trace_file_path)
    records = load_records(trace_file_path)
    run_start = next(record for record in records if record["record_type"] == "run_start")
    run_id = run_start["run_id"]
    duration = run_start["duration_seconds"]

    # A consolidate-only trace is shown after the original run's trace.
    exploration_records: list[dict] = []
    if run_start.get("mode") == "consolidate_only":
        original_trace_path = trace_file_path.parent / f"{run_id}.jsonl"
        if original_trace_path.exists():
            exploration_records = load_records(original_trace_path)
        else:
            print(f"Warning: original trace {original_trace_path} not found; showing the consolidation only.")
    step_log_records = records
    if exploration_records:
        divider = {"record_type": "divider", "text": f"consolidation re-run: {trace_file_path.name}"}
        step_log_records = exploration_records + [divider] + records

    first_run_end_records = exploration_records or records
    run_end = next((record for record in first_run_end_records if record["record_type"] == "run_end"), {})
    final_run_end = next((record for record in reversed(records) if record["record_type"] == "run_end"), {})
    consolidation_end = next((record for record in reversed(step_log_records)
                              if record["record_type"] == "consolidation_end"), {})

    with frame_index.sessions() as session:
        moments = views.read_timeline(session, run_id)
        questions = list(session.scalars(
            select(OpenQuestion).where(OpenQuestion.run_id == run_id).order_by(OpenQuestion.question_id)))

        moment_blocks = []
        for moment in sorted(moments, key=lambda item: (item.t_start, item.level)):
            frame_ids = [link.frame_id for link in moment.evidence_links]
            picks = [frame_ids[index] for index in sorted({0, len(frame_ids) // 2, len(frame_ids) - 1})] if frame_ids else []
            thumbnails = "".join(
                f'<img src="{uri}">' for uri in (thumbnail_data_uri(frame_index, frame_id) for frame_id in picks) if uri)
            moment_blocks.append(
                f"<tr><td>m{moment.moment_id}</td><td>{moment.level}</td>"
                f"<td>{moment.t_start:.2f}-{moment.t_end:.2f}s</td><td>step {moment.created_step}</td>"
                f"<td>{html.escape(moment.caption)}<div class='thumbs'>{thumbnails}</div>"
                f"<small>{len(frame_ids)} evidence frames</small></td></tr>")

        question_rows = "".join(
            f"<tr><td>q{question.question_id}</td><td>p{question.priority}</td><td>{question.status}</td>"
            f"<td>step {question.raised_at_step} to {question.resolved_at_step or '-'}</td>"
            f"<td>{html.escape(question.text)}<br><small>{html.escape(question.reason)}</small></td></tr>"
            for question in questions)
        timeline = timeline_html(moments, duration)
        summary_text = views.read_video_summary(session, run_id)
        event_rows = event_rows_html(views.read_events(session, run_id))

    budgets = run_end.get("budgets", {})
    wall_minutes = ""
    wall_records = exploration_records or records
    if wall_records:
        first = datetime.fromisoformat(wall_records[0]["timestamp_utc"])
        last = datetime.fromisoformat(wall_records[-1]["timestamp_utc"])
        wall_minutes = f"{(last - first).total_seconds() / 60:.1f} min"
    consolidation_status = final_run_end.get("consolidation_status", "not recorded")
    consolidation_tokens = consolidation_end.get("consolidation_tokens_used", "-")

    document = f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(run_id)}</title>
<style>{STYLE}</style></head><body>
<h1>{html.escape(run_id)}</h1>
<div class="stats"><span>status: <b>{run_end.get('status')}</b></span>
<span>consolidation: <b>{consolidation_status}</b> ({consolidation_tokens} tokens)</span>
<span>video: {duration:.1f}s</span><span>steps: {budgets.get('steps_used')}</span>
<span>VLM calls: {budgets.get('vlm_calls_used')}</span>
<span>planner tokens (exploration): {budgets.get('exploration_planner_tokens_used') or budgets.get('planner_tokens_used')}</span>
<span>wall time (exploration): {wall_minutes}</span></div>
<h2>Summary</h2><p class="summary">{html.escape(summary_text or '(no summary)')}</p>
<h2>Events</h2><table><tr><th></th><th>title</th><th>conf</th><th>moments</th><th>description</th></tr>{event_rows}</table>
<h2>Timeline (blue = coarse, orange = fine; hover for the caption)</h2>{timeline}
<h2>Moments</h2><table><tr><th></th><th>level</th><th>window examined</th><th>created</th><th>caption and evidence</th></tr>{''.join(moment_blocks)}</table>
<h2>Open questions (all statuses)</h2><table><tr><th></th><th>prio</th><th>status</th><th>steps</th><th>question</th></tr>{question_rows}</table>
<h2>Step log</h2>{step_log_html(step_log_records, include_reasoning, include_prompts)}
</body></html>"""

    return document



def write_report(trace_file_path: Path, frame_index: FrameIndex, output_path: Path | None = None,
                 include_reasoning: bool = True, include_prompts: bool = True) -> Path:
    """Write the report; by default next to the trace, with .html instead of .jsonl."""
    document = build_report(trace_file_path, frame_index, include_reasoning, include_prompts)
    output_path = Path(output_path) if output_path else Path(trace_file_path).with_suffix(".html")
    output_path.write_text(document, encoding="utf-8")
    return output_path
