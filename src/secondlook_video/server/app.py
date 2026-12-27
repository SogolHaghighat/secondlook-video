"""
Minimal OpenAI-compatible server for Molmo2 on Hugging Face transformers.
Part of the optional server extra: pip install 'secondlook-video[server]'.

Why this exists: the caller decides exactly which frames the model sees, so the
keyframe IDs stored as evidence are exactly the model's input.

Endpoints
  POST /v1/chat/completions   (non-streaming)
  GET  /v1/models
  GET  /health

Content parts accepted in messages
  {"type": "text", "text": "..."}
  {"type": "image_url", "image_url": {"url": "file:///abs/path.jpg" | "data:image/jpeg;base64,..."}}
  {"type": "video_frames", "video_frames": {
      "source_fps": 25.0,
      "frames": [{"url": "file:///abs/kf_000123.jpg", "t": 61.52, "id": "kf_000123"}, ...]}}
At most one video_frames part per request, and image_url and video_frames are not mixed.
Frame timestamps `t` are seconds in the SOURCE video and must be strictly increasing.

One request runs on the GPU at a time (no batching).

Start it with `secondlook-video serve-vlm`, which reads the same .env as the agent and
lets the server read frames under the data root. Equivalent by hand:
  MOLMO_ALLOWED_ROOT=<data root> uvicorn secondlook_video.server.app:app --host 127.0.0.1 --port 8001

Settings come from MOLMO_* environment variables (below). The molmo_utils contract that
ships with the package (molmo_video_contract.json) is used unless MOLMO_CONTRACT is set;
`python -m secondlook_video.server.contract VIDEO` records a new one.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import transformers
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForImageTextToText, AutoProcessor

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("molmo_server")

# ----------------------------------------------------------------------------- config
# Caps from the sweep: prompt tokens = 90 per frame + prompt text, independent of resolution.
# MAX_FRAMES = 384, the most frames molmo_utils sampled (15-min video).
# MAX_INPUT_TOKENS = 90 * 384 + 1000 for question text.
MODEL_ID = os.environ.get("MOLMO_MODEL_ID", "allenai/Molmo2-4B")
REVISION = os.environ.get("MOLMO_REVISION")                 # pin a commit hash for reproducibility
DTYPE = os.environ.get("MOLMO_DTYPE", "auto")               # "auto" as in the model card, or "bfloat16"
MAX_FRAMES = int(os.environ.get("MOLMO_MAX_FRAMES", "384"))
MAX_SIDE = int(os.environ.get("MOLMO_MAX_SIDE", "0"))                      # 0 = no resize, as molmo_utils
MAX_INPUT_TOKENS = int(os.environ.get("MOLMO_MAX_INPUT_TOKENS", "35560"))
MAX_NEW_TOKENS = int(os.environ.get("MOLMO_MAX_NEW_TOKENS", "2048"))
CONTRACT_PATH = Path(os.environ.get(
    "MOLMO_CONTRACT", Path(__file__).with_name("molmo_video_contract.json")))
ALLOWED_ROOT = Path(os.environ.get("MOLMO_ALLOWED_ROOT", "/")).resolve()   # frames must live under this

STATE: dict = {}

# Metadata fields this server knows how to fill for frames it did not decode itself.
SUPPORTED_METADATA_KEYS = {
    "width", "height", "fps", "total_num_frames", "duration", "frames_indices", "video_backend",
}


# ----------------------------------------------------------------------------- request schema
class FrameRef(BaseModel):
    url: str                  # file:///abs/path, /abs/path, or data:image/...;base64,...
    t: float                  # timestamp in seconds in the source video
    id: str | None = None     # your stable keyframe ID, echoed back in the response


class VideoFrames(BaseModel):
    frames: list[FrameRef]
    source_fps: float         # fps of the source video; used to build frame indices
    source_total_frames: int | None = None   # optional; reported in metadata like molmo_utils does


class ContentPart(BaseModel):
    type: Literal["text", "image_url", "video_frames"]
    text: str | None = None
    image_url: dict | None = None
    video_frames: VideoFrames | None = None


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[ContentPart]


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[Message]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = 0.0     # 0 or None -> greedy decoding
    top_p: float | None = 1.0
    seed: int | None = None
    stream: bool | None = False
    n: int | None = 1


def bad(msg: str) -> None:
    raise HTTPException(status_code=400, detail=msg)


# ----------------------------------------------------------------------------- startup
def load_contract() -> dict:
    if not CONTRACT_PATH.exists():
        raise RuntimeError(f"{CONTRACT_PATH} not found. Run "
                           "`python -m secondlook_video.server.contract VIDEO` on a sample video first.")
    c = json.loads(CONTRACT_PATH.read_text())
    unknown = set(c["metadata_keys"]) - SUPPORTED_METADATA_KEYS
    if unknown:
        raise RuntimeError(
            f"molmo_utils metadata has keys this server does not fill: {sorted(unknown)}. "
            "Extend build_metadata() before serving.")
    if not (c["video_type"] == "ndarray" and c["dtype"] == "uint8"
            and c["ndim"] == 4 and c["channels_last"]):
        raise RuntimeError(f"Unexpected video format from molmo_utils: {c}. Adapt build_video().")
    return c


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["contract"] = load_contract()
    dtype = "auto" if DTYPE == "auto" else getattr(torch, DTYPE)
    STATE["processor"] = AutoProcessor.from_pretrained(
        MODEL_ID, revision=REVISION, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, revision=REVISION, trust_remote_code=True, dtype=dtype, device_map="auto")
    model.eval()
    STATE["model"] = model
    STATE["lock"] = asyncio.Lock()
    STATE["commit"] = getattr(model.config, "_commit_hash", None) or REVISION
    log.info("Loaded %s (commit %s, dtype %s, transformers %s)",
             MODEL_ID, STATE["commit"], model.dtype, transformers.__version__)
    yield
    STATE.clear()


app = FastAPI(lifespan=lifespan)


# ----------------------------------------------------------------------------- inputs
def load_image(url: str) -> Image.Image:
    if url.startswith("data:"):
        try:
            _, b64 = url.split(",", 1)
            return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        except Exception as e:
            bad(f"could not decode data URL: {e}")
    if url.startswith(("http://", "https://")):
        bad("remote URLs are not fetched; pass a local file path or a data URL")
    path = Path(url.removeprefix("file://")).resolve()
    if not path.is_relative_to(ALLOWED_ROOT):
        bad(f"{path} is outside MOLMO_ALLOWED_ROOT")
    if not path.exists():
        bad(f"{path} does not exist")
    return Image.open(path).convert("RGB")


def resize(img: Image.Image) -> Image.Image:
    if MAX_SIDE <= 0 or max(img.size) <= MAX_SIDE:
        return img
    s = MAX_SIDE / max(img.size)
    return img.resize((round(img.width * s), round(img.height * s)), Image.BICUBIC)


def build_metadata(video: np.ndarray, indices: list[float], fps: float,
                   total_frames: int | None) -> dict:
    """Mirror the metadata molmo_utils produces, but for frames we chose."""
    _, h, w, _ = video.shape
    total = total_frames or int(indices[-1]) + 1
    c = STATE["contract"]
    # molmo_utils returns float64 indices (e.g. 12.5 for 2 fps sampling of a 25 fps video)
    fi = (np.asarray(indices, dtype=np.float64) if c.get("frames_indices_type") == "ndarray"
          else list(indices))
    values = {
        "width": w, "height": h, "fps": fps, "frames_indices": fi,
        "total_num_frames": total, "duration": total / fps,
        "video_backend": c.get("video_backend_value"),
    }
    return {k: values[k] for k in c["metadata_keys"]}


def build_video(vf: VideoFrames):
    frames = vf.frames
    if not frames:
        bad("video_frames.frames is empty")
    if len(frames) > MAX_FRAMES:
        bad(f"{len(frames)} frames sent, limit is {MAX_FRAMES}")
    if vf.source_fps <= 0:
        bad("source_fps must be positive")
    ts = [f.t for f in frames]
    if any(b <= a for a, b in zip(ts, ts[1:])):
        bad("frame timestamps must be strictly increasing")
    # Unrounded, as molmo_utils does: timestamps are recovered exactly as index / fps.
    indices = [t * vf.source_fps for t in ts]

    imgs = [resize(load_image(f.url)) for f in frames]
    w, h = imgs[0].size
    imgs = [im if im.size == (w, h) else im.resize((w, h), Image.BICUBIC) for im in imgs]
    video = np.stack([np.asarray(im, dtype=np.uint8) for im in imgs])   # (T, H, W, 3)
    meta = build_metadata(video, indices, vf.source_fps, vf.source_total_frames)
    return video, meta, [f.id for f in frames], ts, indices


def to_hf_messages(messages: list[Message]):
    """Convert OpenAI-style messages to the format in the Molmo2 model card."""
    hf, n_images, video = [], 0, None
    for m in messages:
        if isinstance(m.content, str):
            hf.append({"role": m.role, "content": [{"type": "text", "text": m.content}]})
            continue
        parts = []
        for p in m.content:
            if p.type == "text":
                parts.append({"type": "text", "text": p.text or ""})
            elif p.type == "image_url":
                url = (p.image_url or {}).get("url")
                if not url:
                    bad("image_url part without a url")
                parts.append({"type": "image", "image": resize(load_image(url))})
                n_images += 1
            else:
                if video is not None:
                    bad("only one video_frames part per request")
                if p.video_frames is None:
                    bad("video_frames part without a video_frames object")
                video = p.video_frames
                parts.append({"type": "video", "video": "frames"})   # placeholder for the template
        hf.append({"role": m.role, "content": parts})
    if video is not None and n_images:
        bad("do not mix image_url and video_frames in one request")
    return hf, video


def to_device(v, model):
    if not torch.is_tensor(v):
        return v
    v = v.to(model.device)
    return v.to(model.dtype) if v.is_floating_point() else v


# ----------------------------------------------------------------------------- generation
@torch.inference_mode()
def run_generation(req: ChatRequest) -> dict:
    t0 = time.perf_counter()
    proc, model = STATE["processor"], STATE["model"]
    hf_messages, vf = to_hf_messages(req.messages)

    frames_info: dict = {}
    if vf is None:
        inputs = proc.apply_chat_template(
            hf_messages, tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True)
    else:
        video, meta, ids, ts, indices = build_video(vf)
        text = proc.apply_chat_template(hf_messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(
            videos=[video], video_metadata=[meta], text=text,
            padding=True, return_tensors="pt", **STATE["contract"]["video_kwargs"])
        frames_info = {
            "frame_ids": ids, "frame_timestamps": ts, "frames_indices": indices,
            "frame_size": [int(video.shape[2]), int(video.shape[1])],
        }

    n_in = int(inputs["input_ids"].shape[1])
    if n_in > MAX_INPUT_TOKENS:
        bad(f"input is {n_in} tokens, limit is {MAX_INPUT_TOKENS}; send fewer or smaller frames")
    inputs = {k: to_device(v, model) for k, v in dict(inputs).items()}

    max_new = min(req.max_completion_tokens or req.max_tokens or MAX_NEW_TOKENS, MAX_NEW_TOKENS)
    gen = {"max_new_tokens": max_new}
    if req.temperature and req.temperature > 0:
        gen.update(do_sample=True, temperature=req.temperature, top_p=req.top_p or 1.0)
    else:
        gen.update(do_sample=False)
    if req.seed is not None:
        torch.manual_seed(req.seed)

    torch.cuda.reset_peak_memory_stats()
    try:
        out = model.generate(**inputs, **gen)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        bad(f"CUDA out of memory at {n_in} input tokens; send fewer or smaller frames")
    new_tokens = out[0, n_in:]
    content = proc.tokenizer.decode(new_tokens, skip_special_tokens=True)
    n_out = int(new_tokens.shape[0])

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "length" if n_out >= max_new else "stop",
        }],
        "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
        # Non-standard block: everything the cache key and the evidence links need.
        "secondlook": {
            **frames_info,
            "model_revision": STATE["commit"],
            "dtype": str(model.dtype),
            "transformers_version": transformers.__version__,
            "generation": gen,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        },
    }


# ----------------------------------------------------------------------------- routes
@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    if req.stream:
        bad("streaming is not supported")
    if req.n not in (None, 1):
        bad("only n=1 is supported")
    async with STATE["lock"]:
        return await asyncio.to_thread(run_generation, req)


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_ID, "revision": STATE.get("commit"),
            "max_frames": MAX_FRAMES, "max_side": MAX_SIDE, "max_input_tokens": MAX_INPUT_TOKENS}