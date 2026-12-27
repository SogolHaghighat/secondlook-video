"""
Records how molmo_utils prepares video input for Molmo2 (array format, metadata keys,
processor kwargs), so the server can build the same inputs from frames the agent chooses.

The package ships the contract recorded for the submission (molmo_video_contract.json).
Run this only after changing the model stack, then point MOLMO_CONTRACT at the new file:

    python -m secondlook_video.server.contract /path/to/sample.mp4 [--out FILE]

Read the printed output: it is the only place where the server's assumptions
about Molmo2's video input are checked against the real library.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
from molmo_utils import process_vision_info


def as_dict(meta):
    if isinstance(meta, dict):
        return dict(meta)
    if dataclasses.is_dataclass(meta):
        return dataclasses.asdict(meta)
    return dict(vars(meta))


def short(v):
    if isinstance(v, np.ndarray):
        return f"ndarray shape={v.shape} dtype={v.dtype} head={v.ravel()[:5].tolist()}"
    if isinstance(v, (list, tuple)):
        return f"{type(v).__name__} len={len(v)} head={list(v)[:5]}"
    return repr(v)


def main(path: str, output_path: Path) -> None:
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "Describe the video."},
        {"type": "video", "video": path},
    ]}]
    _, videos, video_kwargs = process_vision_info(messages)
    video, meta = videos[0]
    video_type = type(video).__name__
    arr = np.asarray(video)
    m = as_dict(meta)
    video_kwargs = video_kwargs or {}

    print(f"video type: {video_type}, shape {arr.shape}, dtype {arr.dtype}")
    print(f"metadata type: {type(meta).__name__}")
    for k, v in m.items():
        print(f"  {k}: {short(v)}")
    print(f"video_kwargs: {video_kwargs!r}")

    fi, fps = m.get("frames_indices"), m.get("fps")
    if fi is not None and fps:
        print("implied timestamps, frames_indices / fps (first 10):",
              (np.asarray(fi)[:10] / fps).round(2).tolist())

    try:
        json.dumps(video_kwargs)
    except TypeError:
        sys.exit(f"video_kwargs is not JSON-serializable: {video_kwargs!r}. Hard-code it in app.py.")

    contract = {
        "video_type": video_type,
        "dtype": str(arr.dtype),
        "ndim": arr.ndim,
        "channels_last": arr.ndim == 4 and arr.shape[-1] == 3,
        "metadata_type": type(meta).__name__,
        "metadata_keys": list(m.keys()),
        "metadata_example": {k: short(v) for k, v in m.items()},
        "frames_indices_type": type(fi).__name__ if fi is not None else None,
        "video_backend_value": m.get("video_backend"),
        "video_kwargs": video_kwargs,
        "observed_sample_fps": (len(fi) / m["duration"]) if fi is not None and m.get("duration") else None,
    }
    output_path.write_text(json.dumps(contract, indent=2))
    print(f"wrote {output_path}; start the server with MOLMO_CONTRACT={output_path}")


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(description=__doc__,
                                              formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("video", help="a local video file")
    argument_parser.add_argument("--out", default="molmo_video_contract.json",
                                 help="where to write the contract (default: ./molmo_video_contract.json)")
    parsed_arguments = argument_parser.parse_args()
    main(parsed_arguments.video, Path(parsed_arguments.out))