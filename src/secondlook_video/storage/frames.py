"""
Frame index: videos and frames in <data_root>/secondlook.db.

The tables are defined in models.py (Video, Frame) together with the memory tables, so
evidence frame IDs are checked by foreign keys. Paths are stored relative to data_root,
so the database and the data folder can be moved together (e.g. to the hosting machine).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sqlalchemy import delete, func, select

from .database import open_db
from .models import Frame, Video

__all__ = ["FrameIndex", "Frame", "Video", "frame_id_for"]


def frame_id_for(video_id: str, frame_number: int) -> str:
    """Stable ID from the source frame number, so on-demand extraction never clashes."""
    return f"{video_id[:16]}_{frame_number:07d}"


class FrameIndex:
    def __init__(self, db_path: str | Path, data_root: str | Path):
        self.root = Path(data_root).resolve()
        self.sessions = open_db(db_path)  # shared with the memory store

    # ------------------------------------------------------------------ videos
    def add_video(self, video: Video) -> None:
        with self.sessions.begin() as session:
            session.add(video)

    def get_video(self, video_id: str) -> Video | None:
        with self.sessions() as session:
            return session.get(Video, video_id)

    def resolve_video(self, prefix: str) -> Video:
        """Find a video by a prefix of its ID, e.g. the 16-character short form."""
        with self.sessions() as session:
            matching_videos = session.scalars(
                select(Video).where(Video.video_id.startswith(prefix))).all()
        if len(matching_videos) != 1:
            raise KeyError(f"{len(matching_videos)} videos match {prefix!r}")
        return matching_videos[0]

    def find_by_source(self, source_sha256: str) -> Video | None:
        with self.sessions() as session:
            return session.scalars(
                select(Video).where(Video.source_sha256 == source_sha256)).first()

    def list_videos(self) -> list[Video]:
        with self.sessions() as session:
            return list(session.scalars(select(Video).order_by(Video.created_at)))

    def delete_video(self, video_id: str) -> None:
        """Fails with IntegrityError once runs or evidence refer to the video. That is on purpose."""
        with self.sessions.begin() as session:
            session.execute(delete(Frame).where(Frame.video_id == video_id))
            session.execute(delete(Video).where(Video.video_id == video_id))

    # ------------------------------------------------------------------ frames
    def add_many(self, frames: list[Frame]) -> None:
        with self.sessions.begin() as session:
            session.add_all(frames)

    def get(self, frame_id: str) -> Frame | None:
        with self.sessions() as session:
            return session.get(Frame, frame_id)

    def count(self, video_id: str) -> int:
        with self.sessions() as session:
            return session.scalar(select(func.count()).select_from(Frame)
                                  .where(Frame.video_id == video_id))

    def in_range(self, video_id: str, start_seconds: float, end_seconds: float) -> list[Frame]:
        with self.sessions() as session:
            return list(session.scalars(
                select(Frame)
                .where(Frame.video_id == video_id, Frame.t.between(start_seconds, end_seconds))
                .order_by(Frame.t)))

    def sample(self, video_id: str, start_seconds: float, end_seconds: float,
               frame_count: int) -> list[Frame]:
        """frame_count frames spread evenly over the range; first and last frames always included."""
        frames = self.in_range(video_id, start_seconds, end_seconds)
        if len(frames) <= frame_count:
            return frames
        picked_positions = np.linspace(0, len(frames) - 1, frame_count).round().astype(int)
        return [frames[p] for p in picked_positions]

    def abs_path(self, frame: Frame) -> Path:
        return self.root / frame.path

    # ------------------------------------------------------------------ server payload
    def video_frames_part(self, frames: list[Frame]) -> dict:
        """The video_frames content part the Molmo2 server expects."""
        if not frames:
            raise ValueError("no frames to send")
        video = self.get_video(frames[0].video_id)
        return {"type": "video_frames", "video_frames": {
            "source_fps": video.fps,
            "source_total_frames": video.total_frames,
            "frames": [{"url": f"file://{self.abs_path(frame)}", "t": frame.t, "id": frame.frame_id}
                       for frame in frames],
        }}
