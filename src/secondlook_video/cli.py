"""The `secondlook-video` command.

  secondlook-video check                    data root, ffmpeg, VLM server, planner settings
  secondlook-video serve-vlm                start the Molmo2 server (needs the [server] extra)
  secondlook-video ingest VIDEO             re-encode, hash and index a video's frames
  secondlook-video videos                   list ingested videos
  secondlook-video ask VIDEO_ID             ask the VLM one question about a video (a server test)
  secondlook-video run VIDEO_ID             run the agent on an ingested video
  secondlook-video consolidate RUN_ID       redo the consolidation of a stored run
  secondlook-video report RUN_ID            build the HTML report of a run

Every command reads .env from the current directory (or --env-file) and accepts
--data-root in place of SECONDLOOK_DATA_ROOT. Heavy modules are imported inside the
command functions, so `--help` and `check` stay fast.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import webbrowser
from pathlib import Path

from . import __version__

SERVER_EXTRA_HINT = "pip install 'secondlook-video[server]'  (or: uv sync --extra server)"


# ============================================================================ shared helpers
def load_settings_from(arguments: argparse.Namespace):
    from .config import load_settings
    return load_settings(env_file=arguments.env_file,
                         config_file=getattr(arguments, "config", None),
                         data_root=arguments.data_root)


def open_frame_index(settings, arguments: argparse.Namespace):
    from .storage.frames import FrameIndex
    database_path = Path(arguments.db) if getattr(arguments, "db", None) else settings.database_path
    return FrameIndex(db_path=database_path, data_root=settings.data_root)


def find_video(frame_index, video_id_prefix: str):
    try:
        return frame_index.resolve_video(video_id_prefix)
    except KeyError:
        raise SystemExit(f"no single ingested video matches {video_id_prefix!r}; "
                         f"see `secondlook-video videos`")


def require_vlm_server(settings):
    """The agent needs the Molmo2 server; fail in seconds, not after the first VLM call."""
    from .vlm_client import VLMClient
    vlm_client = VLMClient.from_settings(settings)
    if not vlm_client.is_healthy():
        raise SystemExit(
            f"The VLM server is not reachable at {settings.molmo_url}.\n"
            f"Start it first, in another terminal or on the GPU machine:\n"
            f"    secondlook-video serve-vlm\n"
            f"and set SECONDLOOK_MOLMO_URL if it runs elsewhere.")
    return vlm_client


def print_memory_and_trace(run_result) -> None:
    from .memory import views
    from .tracing.reader import summarize_trace
    with run_result.run_context.session_factory() as session:
        print("\n" + views.render_memory_snapshot(session, run_result.run_id))
    print("\n" + summarize_trace(run_result.trace_file_path))


def resolve_trace_path(settings, run_or_trace: str) -> Path:
    """A trace file path, or a run ID (or the stem of a consolidation trace) under the
    data root's traces folder."""
    candidate_path = Path(run_or_trace)
    if candidate_path.suffix == ".jsonl" and candidate_path.is_file():
        return candidate_path
    trace_path = settings.traces_directory / f"{run_or_trace}.jsonl"
    if not trace_path.is_file():
        raise SystemExit(f"no trace found for {run_or_trace!r} (looked for {trace_path})")
    return trace_path


# ============================================================================ commands
def command_check(arguments: argparse.Namespace) -> int:
    settings = load_settings_from(arguments)
    problems = 0
    print(f"secondlook-video {__version__}")
    print(f"data root      {settings.data_root}"
          + ("" if settings.data_root.is_dir() else "  (does not exist yet; ingest creates it)"))
    print(f"database       {settings.database_path}"
          + ("" if settings.database_path.is_file() else "  (not created yet)"))

    missing_programs = [program for program in ("ffmpeg", "ffprobe") if shutil.which(program) is None]
    if missing_programs:
        problems += 1
        print(f"ffmpeg         MISSING ({', '.join(missing_programs)} not on PATH; needed by ingest)")
    else:
        print("ffmpeg         ok")

    from .vlm_client import VLMClient
    server_health = VLMClient.from_settings(settings).health()
    if server_health is None:
        problems += 1
        print(f"VLM server     NOT REACHABLE at {settings.molmo_url} (start it with `secondlook-video serve-vlm`)")
    else:
        print(f"VLM server     ok at {settings.molmo_url}: {server_health.get('model')} "
              f"revision {server_health.get('revision')}")

    if settings.planner_base_url and settings.planner_api_key:
        print(f"planner        {settings.planner_model} at {settings.planner_base_url} (key set)")
    else:
        problems += 1
        print("planner        MISSING SECONDLOOK_PLANNER_BASE_URL or SECONDLOOK_PLANNER_API_KEY")
    return 1 if problems else 0


def command_serve_vlm(arguments: argparse.Namespace) -> int:
    from .config import load_environment
    load_environment(arguments.env_file)
    try:
        import fastapi  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import uvicorn
    except ImportError as import_error:
        raise SystemExit(f"serve-vlm needs the server extra ({import_error.name} is missing):\n"
                         f"    {SERVER_EXTRA_HINT}")

    # The server reads frames by path and refuses anything outside MOLMO_ALLOWED_ROOT. Default
    # it to the agent's data root, so the two cannot drift apart.
    data_root = arguments.data_root or os.environ.get("SECONDLOOK_DATA_ROOT")
    if not os.environ.get("MOLMO_ALLOWED_ROOT"):
        if not data_root:
            raise SystemExit("Set SECONDLOOK_DATA_ROOT (or --data-root, or MOLMO_ALLOWED_ROOT): "
                             "the server only reads frames under that folder.")
        os.environ["MOLMO_ALLOWED_ROOT"] = str(Path(data_root).resolve())
    if not os.environ.get("MOLMO_REVISION"):
        print("Warning: MOLMO_REVISION is not set, so the model revision is whatever the Hugging Face "
              "cache holds. The submission used 042abfa7a38879a376cec03d949eff0aefaa0600.")
    print(f"Serving the VLM on http://{arguments.host}:{arguments.port}/v1 "
          f"(frames under {os.environ['MOLMO_ALLOWED_ROOT']})")

    from .server.app import app  # reads the MOLMO_* variables on import
    uvicorn.run(app, host=arguments.host, port=arguments.port)
    return 0


def command_ingest(arguments: argparse.Namespace) -> int:
    from .ingest import ingest
    settings = load_settings_from(arguments)
    frame_index = open_frame_index(settings, arguments)
    try:
        video = ingest(arguments.video, frame_index, base_rate=arguments.base_rate,
                       frame_format=arguments.format, jpeg_quality=arguments.quality,
                       crf=arguments.crf, title=arguments.title, source_url=arguments.source_url,
                       license=arguments.license, force=arguments.force)
    except RuntimeError as ingest_error:      # ffmpeg missing or failed, file not found
        raise SystemExit(f"Ingestion failed: {ingest_error}")
    print(f"video_id  {video.video_id}")
    print(f"short id  {video.video_id[:16]}")
    print(f"duration  {video.duration:.1f}s at {video.fps:.3f} fps, {video.width}x{video.height}")
    print(f"frames    {frame_index.count(video.video_id)} at {video.base_rate} fps")
    if not video.license:
        print("note      no --license recorded for this video")
    print(f"\nNext:     secondlook-video run {video.video_id[:16]}")
    return 0


def command_videos(arguments: argparse.Namespace) -> int:
    settings = load_settings_from(arguments)
    frame_index = open_frame_index(settings, arguments)
    videos = frame_index.list_videos()
    if not videos:
        print(f"No videos ingested in {settings.database_path}")
        return 0
    for video in videos:
        print(f"{video.video_id[:16]}  {video.duration:8.1f}s  {frame_index.count(video.video_id):6d} frames  "
              f"{video.license or '-':12}  {video.title or Path(video.source_path).name}")
    return 0


def command_ask(arguments: argparse.Namespace) -> int:
    settings = load_settings_from(arguments)
    frame_index = open_frame_index(settings, arguments)
    vlm_client = require_vlm_server(settings)
    video = find_video(frame_index, arguments.video_id)
    end_seconds = arguments.end if arguments.end is not None else video.duration
    frames = frame_index.sample(video.video_id, arguments.start, end_seconds, arguments.frames)
    if not frames:
        raise SystemExit(f"no frames between {arguments.start}s and {end_seconds}s")
    print(f"{len(frames)} frames from {frames[0].t:.2f}s to {frames[-1].t:.2f}s")
    vlm_result = vlm_client.ask(frame_index.video_frames_part(frames), arguments.question,
                                max_output_tokens=arguments.max_tokens)
    server_metadata = vlm_result.server_metadata
    print("\n" + vlm_result.text + "\n")
    print(f"prompt {vlm_result.prompt_tokens} tokens, completion {vlm_result.completion_tokens} tokens, "
          f"finish {vlm_result.finish_reason}, {server_metadata.get('latency_ms')} ms on the server, "
          f"peak VRAM {server_metadata.get('peak_vram_gb')} GB")
    if vlm_result.truncated:
        print("warning: the answer hit the token limit and is cut off")
    return 0


def command_run(arguments: argparse.Namespace) -> int:
    from .agent.planner import PlannerClient
    from .agent.runner import run_agent
    settings = load_settings_from(arguments)
    planner_client = PlannerClient.from_settings(settings)   # clear error if .env lacks planner values
    vlm_client = require_vlm_server(settings)
    frame_index = open_frame_index(settings, arguments)
    video = find_video(frame_index, arguments.video_id)
    print(f"Video: {video.video_id[:16]}  {video.duration:.1f}s  title={video.title!r}")
    print(f"Planner: {settings.planner_model}  VLM: {settings.molmo_model} at {settings.molmo_url}"
          + (f"  config: {settings.config_file}" if settings.config_file else ""))

    run_result = run_agent(settings, frame_index, video, planner_client, vlm_client,
                           consolidate=not arguments.no_consolidation)
    print_memory_and_trace(run_result)
    print(f"\nRun {run_result.run_id}: {run_result.status} in {run_result.elapsed_seconds / 60:.1f} min")
    print(f"Budgets used: {run_result.run_context.budgets}")
    print(f"Trace: {run_result.trace_file_path}")
    print(f"Report: secondlook-video report {run_result.run_id}")
    if arguments.no_consolidation:
        print(f"Consolidation was skipped. Run it later with: "
              f"secondlook-video consolidate {run_result.run_id}")
    return 0 if run_result.status == "finished" else 1


def command_consolidate(arguments: argparse.Namespace) -> int:
    from .agent.planner import PlannerClient
    from .agent.runner import ConsolidationRefused, consolidate_existing_run
    settings = load_settings_from(arguments)
    planner_client = PlannerClient.from_settings(settings)
    frame_index = open_frame_index(settings, arguments)
    try:
        run_result = consolidate_existing_run(settings, frame_index, arguments.run_id,
                                              planner_client, arguments.phases)
    except ConsolidationRefused as refusal:
        raise SystemExit(str(refusal))
    print_memory_and_trace(run_result)
    print(f"\nConsolidation of {run_result.run_id}: {run_result.consolidation_fields}")
    print(f"Trace: {run_result.trace_file_path}")
    print(f"Report: secondlook-video report {run_result.trace_file_path.stem}")
    return 0 if run_result.consolidation_fields["consolidation_status"] == "ok" else 1


def command_report(arguments: argparse.Namespace) -> int:
    from .viewer.report import write_report
    settings = load_settings_from(arguments)
    trace_file_path = resolve_trace_path(settings, arguments.run)
    frame_index = open_frame_index(settings, arguments)
    output_path = write_report(trace_file_path, frame_index, arguments.out,
                               include_reasoning=not arguments.no_reasoning,
                               include_prompts=not arguments.no_prompts)
    print(f"Wrote {output_path}")
    if arguments.open:
        webbrowser.open(output_path.resolve().as_uri())
    return 0


# ============================================================================ parser
def build_parser() -> argparse.ArgumentParser:
    from .agent.phases import consolidation_phase_names  # text only, no heavy imports

    environment_options = argparse.ArgumentParser(add_help=False)
    environment_options.add_argument("--env-file", metavar="PATH",
                                     help="env file to read (default: .env in the current directory or a parent)")
    environment_options.add_argument("--data-root", metavar="PATH",
                                     help="data folder for videos, frames, database and traces "
                                          "(default: SECONDLOOK_DATA_ROOT)")
    database_options = argparse.ArgumentParser(add_help=False)
    database_options.add_argument("--db", metavar="PATH",
                                  help="database file (default: <data root>/secondlook.db)")

    parser = argparse.ArgumentParser(
        prog="secondlook-video",
        description="Glance, Notice, Attend: agentic query-agnostic indexing of long videos.",
        epilog="Typical order: serve-vlm (GPU machine), ingest, run, report.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    check_parser = commands.add_parser(
        "check", parents=[environment_options],
        help="check the data root, ffmpeg, the VLM server and the planner settings")
    check_parser.set_defaults(handler=command_check)

    serve_parser = commands.add_parser(
        "serve-vlm", parents=[environment_options],
        help="start the Molmo2 VLM server (needs the [server] extra and a GPU)",
        description="Start the Molmo2 VLM server. It must be running before `run` and `ask`. "
                    "MOLMO_* variables in the environment or .env configure it (see the README).")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8001)
    serve_parser.set_defaults(handler=command_serve_vlm)

    ingest_parser = commands.add_parser(
        "ingest", parents=[environment_options, database_options],
        help="re-encode a video, hash it and index its frames")
    ingest_parser.add_argument("video", help="local path or http(s) URL")
    ingest_parser.add_argument("--title")
    ingest_parser.add_argument("--source-url")
    ingest_parser.add_argument("--license")
    ingest_parser.add_argument("--base-rate", type=float, default=2.0, help="frames per second kept in the index")
    ingest_parser.add_argument("--format", choices=["jpg", "png"], default="jpg")
    ingest_parser.add_argument("--quality", type=int, default=95, help="JPEG quality")
    ingest_parser.add_argument("--crf", type=int, default=18, help="x264 quality of the constant-frame-rate copy")
    ingest_parser.add_argument("--force", action="store_true", help="re-ingest even if already indexed")
    ingest_parser.set_defaults(handler=command_ingest)

    videos_parser = commands.add_parser(
        "videos", parents=[environment_options, database_options], help="list ingested videos")
    videos_parser.set_defaults(handler=command_videos)

    ask_parser = commands.add_parser(
        "ask", parents=[environment_options, database_options],
        help="ask the VLM one question about an ingested video (tests the server)")
    ask_parser.add_argument("video_id", help="video_id or a prefix of it (16 characters are enough)")
    ask_parser.add_argument("--question", default="Describe this video.")
    ask_parser.add_argument("--start", type=float, default=0.0, help="seconds")
    ask_parser.add_argument("--end", type=float, default=None, help="seconds (default: the end of the video)")
    ask_parser.add_argument("--frames", type=int, default=64)
    ask_parser.add_argument("--max-tokens", type=int, default=2048)
    ask_parser.set_defaults(handler=command_ask)

    run_parser = commands.add_parser(
        "run", parents=[environment_options, database_options],
        help="run the agent on an ingested video (the VLM server must be running)")
    run_parser.add_argument("video_id", help="video_id or a prefix of it (16 characters are enough)")
    run_parser.add_argument("--config", metavar="FILE",
                            help="JSON file of run-setting overrides (see configs/)")
    run_parser.add_argument("--no-consolidation", action="store_true",
                            help="stop after exploration, e.g. to copy the database before consolidating")
    run_parser.set_defaults(handler=command_run)

    consolidate_parser = commands.add_parser(
        "consolidate", parents=[environment_options, database_options],
        help="run only the consolidation (tidy, events, summary) of a stored run",
        description="Run only the consolidation of a stored run, with the current settings. "
                    "Needs no VLM server. Writes a separate trace and continues the run's step numbers.")
    consolidate_parser.add_argument("run_id")
    consolidate_parser.add_argument("--phases", nargs="+", metavar="PHASE",
                                    choices=consolidation_phase_names(),
                                    help="only these phases, always in their fixed order: "
                                         + ", ".join(consolidation_phase_names()))
    consolidate_parser.add_argument("--config", metavar="FILE", help="JSON file of run-setting overrides")
    consolidate_parser.set_defaults(handler=command_consolidate)

    report_parser = commands.add_parser(
        "report", parents=[environment_options, database_options],
        help="build the static HTML report of a run")
    report_parser.add_argument("run", metavar="RUN_ID_OR_TRACE",
                               help="run ID, consolidation trace name, or path to a .jsonl trace")
    report_parser.add_argument("--out", metavar="PATH", help="output file (default: next to the trace)")
    report_parser.add_argument("--no-reasoning", action="store_true", help="leave out the planner's reasoning")
    report_parser.add_argument("--no-prompts", action="store_true", help="leave out the stored prompts")
    report_parser.add_argument("--open", action="store_true", help="open the report in the browser")
    report_parser.set_defaults(handler=command_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    from .config import ConfigurationError
    arguments = build_parser().parse_args(argv)
    try:
        return arguments.handler(arguments)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except ConfigurationError as error:   # missing .env values, a bad config file
        print(f"Error: {error}", file=sys.stderr)
        return 2
