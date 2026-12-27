"""
Ingest a video into the frame index.

  1. Download it if the source is a URL.
  2. Hash the source file; skip if it was already ingested (unless force=True).
  3. Re-encode to constant frame rate (video stream only; audio is out of scope).
  4. Hash the CFR file: that hash is the video_id.
  5. Decode frames with decord at base_rate, save them with stable IDs, index them.

Needs ffmpeg and ffprobe on PATH. The VLM server reads the frames from disk, so it must
be allowed to read the data root (`secondlook-video serve-vlm` sets this up).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import httpx
from PIL import Image

from .storage.frames import Frame, FrameIndex, Video, frame_id_for

DECODE_BATCH_SIZE = 64   # frames decoded per batch; bounds RAM for long 1080p videos


def file_sha256(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file_handle:
        while block := file_handle.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def run_command(command: list[str]) -> str:
    completed_process = subprocess.run(command, capture_output=True, text=True)
    if completed_process.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(command)}\n{completed_process.stderr}")
    return completed_process.stdout


def check_ffmpeg() -> None:
    missing_programs = [program for program in ("ffmpeg", "ffprobe") if shutil.which(program) is None]
    if missing_programs:
        raise RuntimeError(f"{' and '.join(missing_programs)} not found on PATH; install ffmpeg first")


def download(url: str, destination_directory: Path) -> Path:
    destination_directory.mkdir(parents=True, exist_ok=True)
    destination_path = destination_directory / Path(url.split("?")[0]).name
    if not destination_path.exists():
        with httpx.stream("GET", url, timeout=120, follow_redirects=True) as response:
            response.raise_for_status()
            with open(destination_path, "wb") as file_handle:
                for block in response.iter_bytes(1 << 20):
                    file_handle.write(block)
    return destination_path


def probe_rate(path: Path) -> str:
    """Frame rate of the first video stream as ffmpeg's rational string, e.g. '30000/1001'."""
    probe_output = run_command(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=avg_frame_rate,r_frame_rate",
                                "-of", "json", str(path)])
    streams = json.loads(probe_output).get("streams") or []
    if not streams:
        raise RuntimeError(f"no video stream in {path}")
    rate = streams[0].get("avg_frame_rate", "0/0")
    return rate if rate not in ("0/0", "0") else streams[0]["r_frame_rate"]


def to_constant_frame_rate(source_path: Path, destination_path: Path, rate: str,
                           crf: int) -> list[str]:
    command = ["ffmpeg", "-y", "-v", "error", "-i", str(source_path), "-map", "0:v:0",
               "-vf", f"fps={rate}", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
               "-pix_fmt", "yuv420p", "-an", str(destination_path)]
    run_command(command)
    return command


def base_rate_indices(total_frames: int, fps: float, base_rate: float) -> list[int]:
    step = max(fps / base_rate, 1.0)
    index_count = int((total_frames - 1) // step) + 1
    return sorted({min(round(i * step), total_frames - 1) for i in range(index_count)})


def save_frame(frame_array, path: Path, frame_format: str, jpeg_quality: int) -> None:
    image = Image.fromarray(frame_array)
    if frame_format == "jpg":
        image.save(path, quality=jpeg_quality)
    else:
        image.save(path)


def ingest(source: str, frame_index: FrameIndex, base_rate: float = 2.0,
           frame_format: str = "jpg", jpeg_quality: int = 95, crf: int = 18,
           title: str | None = None, source_url: str | None = None,
           license: str | None = None, force: bool = False) -> Video:
    import decord  # imported here: decoding is only needed for ingestion
    from decord import VideoReader, cpu

    check_ffmpeg()
    data_root = frame_index.root
    videos_dir = data_root / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    if source.startswith(("http://", "https://")):
        source_url = source_url or source
        source_path = download(source, data_root / "downloads")
    else:
        source_path = Path(source)
    source_path = source_path.resolve()
    if not source_path.is_file():
        raise RuntimeError(f"video file not found: {source_path}")

    print(f"hashing source {source_path.name}")
    source_sha256 = file_sha256(source_path)
    existing_video = frame_index.find_by_source(source_sha256)
    if existing_video and not force:
        print(f"already ingested as {existing_video.video_id[:16]} "
              f"({frame_index.count(existing_video.video_id)} frames)")
        return existing_video
    if existing_video:
        frame_index.delete_video(existing_video.video_id)
        shutil.rmtree(data_root / Path(existing_video.cfr_path).parent, ignore_errors=True)

    rate = probe_rate(source_path)
    tmp_path = videos_dir / f"_tmp_{source_sha256[:16]}.mp4"
    print(f"re-encoding to constant frame rate {rate}")
    cfr_command = to_constant_frame_rate(source_path, tmp_path, rate, crf)
    video_id = file_sha256(tmp_path)

    same_content_video = frame_index.get_video(video_id)
    if same_content_video:   # different source bytes, identical decoded content
        tmp_path.unlink()
        print(f"same content as already-ingested {video_id[:16]}")
        return same_content_video

    vdir = videos_dir / video_id[:16]
    (vdir / "frames").mkdir(parents=True, exist_ok=True)
    cfr_path = vdir / "video.mp4"
    tmp_path.replace(cfr_path)

    video_reader = VideoReader(str(cfr_path), ctx=cpu(0))
    fps, total_frames = float(video_reader.get_avg_fps()), len(video_reader)
    height, width = video_reader[0].shape[:2]

    video = Video(
        video_id=video_id, source_sha256=source_sha256, source_path=str(source_path),
        cfr_path=str(cfr_path.relative_to(data_root)), fps=fps, total_frames=total_frames,
        duration=total_frames / fps, width=int(width), height=int(height),
        base_rate=base_rate, frame_format=frame_format,
        ingest_meta=json.dumps({
            "source_rate": rate, "cfr_cmd": cfr_command, "crf": crf,
            "jpeg_quality": jpeg_quality if frame_format == "jpg" else None,
            "ffmpeg": run_command(["ffmpeg", "-version"]).splitlines()[0],
            "decord": decord.__version__,
        }),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        title=title, source_url=source_url, license=license,
    )
    frame_index.add_video(video)

    frame_indices = base_rate_indices(total_frames, fps, base_rate)
    try:
        for batch_start in range(0, len(frame_indices), DECODE_BATCH_SIZE):
            batch_indices = frame_indices[batch_start:batch_start + DECODE_BATCH_SIZE]
            frame_rows = []
            decoded_frames = video_reader.get_batch(batch_indices).asnumpy()
            for frame_number, frame_array in zip(batch_indices, decoded_frames):
                frame_id = frame_id_for(video_id, frame_number)
                relative_path = Path("videos") / video_id[:16] / "frames" / f"{frame_id}.{frame_format}"
                save_frame(frame_array, data_root / relative_path, frame_format, jpeg_quality)
                frame_rows.append(Frame(
                    frame_id=frame_id, video_id=video_id, frame_number=frame_number,
                    t=frame_number / fps, path=str(relative_path),
                    width=int(width), height=int(height)))
            frame_index.add_many(frame_rows)
            print(f"\r  frames {batch_start + len(batch_indices)}/{len(frame_indices)}",
                  end="", flush=True)
        print()
    except BaseException:
        frame_index.delete_video(video_id)
        shutil.rmtree(vdir, ignore_errors=True)
        raise
    return video
