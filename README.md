# SecondLook

SecondLook is an inspectable video agent that indexes long videos without being given a query. It glances over the whole video, notices what looks inconsistent, recurring or missing, and goes back to those stretches with targeted questions to a vision-language model. The results go into an evidence-linked memory of moments, events and a summary, and every step is written to a trace.

This is the system from the ECIR 2027 demo paper *Glance, Notice, Attend: Agentic Query-Agnostic Indexing of Long Videos*.

- Paper: TBC
- Demo video: [video recording](https://drive.google.com/file/d/12Tqm-DaTEQf9AmFQ6ukA0WtoGxEta-8F/view?usp=sharing)
- Precomputed runs / viewer: TBC
- Exact package versions at the time of submission in `requirements-submission.txt`

> **Status:** research code. The demo recording shows precomputed runs. Search over the memory is not implemented yet.

## How it works

SecondLook runs a phase-scaffolded loop. The code fixes the order of the phases. A reasoning LLM (the planner) makes the decisions inside each phase about what deserves a second look and raises questions, and a vision-language model (VLM) answers questions using the frames from the targeted area of the video.

1. **Glance.** The VLM describes the video in equal time windows, and the planner writes a video profile.
2. **Plan and segment.** The planner writes a short plan and chooses a segmentation strategy.
3. **Survey.** One VLM question per segment produces a coarse (survey) moment.
4. **Notice and attend.** The planner raises prioritised open questions and answers the top one with a targeted VLM look, which writes a fine (detailed) moment.
5. **Critic.** Every N rounds, the critic decides whether to continue or stop, and it can raise a gap question about an uncovered stretch.
6. **Consolidation.** The planner closes questions, groups moments into events and writes the final summary.

The planner never sees raw frames. It receives text views of the memory that the code builds, and its writes are validated before they are committed. Moments without valid frame evidence are rejected. A moment's time range is the window that was examined, not a content boundary.

![SecondLook indexing one video](secondlook-video.svg)


| Role | Model | Served by |
| --- | --- | --- |
| VLM | `allenai/Molmo2-4B` (revision `042abfa7a38879a376cec03d949eff0aefaa0600`) | This package's own OpenAI-compatible server on HF transformers (`serve-vlm`) |
| Planner | `zai-org/GLM-5.3-Flash` | A hosted OpenAI-compatible API |

## Requirements

- Python 3.12 or later (runs were made with 3.12.16)
- ffmpeg and ffprobe on `PATH` (needed for video ingestion)
- For the VLM server: a CUDA GPU. Runs were made on one H100 (95 GB). Peak VRAM was about 65.6 GB at 384 frames in float32. Minimum hardware: TBC
- API access to the planner model

## Installation

The package has two parts. The agentic workflow itself needs no GPU. The VLM server is an optional extra, it depends on torch and transformers and needs a GPU. The planner is an LLM that is accessible via API. This model can be replaced by any reasoning tool calling LLM exposed via an API.

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/SogolHaghighat/secondlook-video.git
cd secondlook-video
uv sync                    # the agent
uv sync --extra server     # the agent and the VLM server (GPU machine)
```

`uv sync` creates `.venv` and installs from `uv.lock`. Run commands with `uv run secondlook-video ...`, or activate `.venv`.

With pip:

```bash
pip install -e .              # the agent
pip install -e ".[server]"    # the agent and the VLM server
```

Once the package is on PyPI, use `pip install secondlook-video` or `pip install "secondlook-video[server]"`.

## Configuration

Secrets and machine paths go in a `.env` file in the folder you run commands from. It is git-ignored.

```bash
cp .env.example .env
```

| Variable | Meaning |
| --- | --- |
| `SECONDLOOK_DATA_ROOT` | Data folder: videos, frames, the database (`secondlook.db`) and traces. Required |
| `SECONDLOOK_MOLMO_URL` | VLM server URL including `/v1`. Default `http://127.0.0.1:8001/v1` |
| `SECONDLOOK_PLANNER_BASE_URL` | Planner API base URL |
| `SECONDLOOK_PLANNER_API_KEY` | Planner API key |

Every command accepts `--env-file PATH` to read another file, and `--data-root PATH` in place of `SECONDLOOK_DATA_ROOT`.

**Run settings** (budgets, round caps, critic interval, reasoning effort, glance windows) have committed defaults in `src/secondlook_video/config.py`. To change them for a run, pass a JSON file with only the settings to change:

```bash
secondlook-video run <video_id> --config configs/vlog_long.json
```

```json
{"max_notice_attend_rounds": 20, "critic_every_n_rounds": 3, "max_vlm_calls": 40}
```

Paths, URLs and keys are refused in a config file. Every run records all of its run settings in its trace (the `run_start` record).

**Prompts.** All texts the planner and the critic receive are in `src/secondlook_video/agent/phases.py`. Changing one changes the agent's behaviour.

## Quick start
For a quick test either activate the environment `.venv` or use `uv run` to run the following commands.

**1. Start the VLM server.** It must be running before `run` and `ask`. On the GPU machine:

```bash
secondlook-video serve-vlm            # http://127.0.0.1:8001, reads .env
```

The server reads frames from disk by path, so it runs on a machine that sees the data folder. By default it may only read files under `SECONDLOOK_DATA_ROOT`. If it runs somewhere else, set `SECONDLOOK_MOLMO_URL` for the agent. See [VLM server settings](#vlm-server-settings).

**2. Check the setup:**

```bash
secondlook-video check
```

This checks the data root, ffmpeg, the VLM server and the planner settings.

**3. Ingest a video.** This re-encodes it to a constant frame rate, hashes it and indexes frames at 2 fps:

```bash
secondlook-video ingest path/to/video.mp4 --title "..." --source-url URL --license CC-BY-4.0
secondlook-video videos                       # list ingested videos and their short IDs
```

**4. Run the agent** on a video, by its ID or a prefix of it (16 characters are enough):

```bash
secondlook-video run <video_id>
secondlook-video run <video_id> --config configs/my_run.json
```

The run prints one line per step and ends with the final memory, a trace summary and the run ID. Its trace is in `<data root>/traces/<run_id>.jsonl`.

**5. Build the report** of the run:

```bash
secondlook-video report <run_id> --open
```

This writes a self-contained HTML file next to the trace. It contains the summary, the events, a timeline of moments with evidence thumbnails, every open question and the full step log, including prompts and the planner's reasoning. Use `--no-prompts` and `--no-reasoning` to leave those out.

## Commands

| Command | What it does |
| --- | --- |
| `check` | Checks the data root, ffmpeg, the VLM server and the planner settings |
| `serve-vlm [--host --port]` | Starts the Molmo2 server (needs the `server` extra) |
| `ingest VIDEO [--title --source-url --license --base-rate --format --quality --crf --force]` | Ingests a local file or an http(s) URL |
| `videos` | Lists ingested videos |
| `ask VIDEO_ID [--question --start --end --frames --max-tokens]` | Asks the VLM one question about a video, to test the server |
| `run VIDEO_ID [--config --no-consolidation]` | Runs the agent |
| `consolidate RUN_ID [--phases ... --config]` | Runs only the consolidation of a stored run |
| `report RUN_ID_OR_TRACE [--out --no-prompts --no-reasoning --open]` | Builds the HTML report |

Commands that use the database also accept `--db PATH` (default `<data root>/secondlook.db`). `secondlook-video COMMAND --help` lists every option, and `python -m secondlook_video` works the same as `secondlook-video`.

### Redoing the consolidation of a run

`consolidate` runs tidy, events and summary on a stored run without exploring again. It needs no VLM server. It continues the run's step numbers, restores its plan from the original trace and uses the **current** settings. It writes a separate trace (`<run_id>_consolidation_<timestamp>.jsonl`) and does not change the run's stored status. It refuses to run the events phase on a run that already has events.

To tune the consolidation prompts without repeating the exploration:

```bash
secondlook-video run <video_id> --no-consolidation
cp data/secondlook.db data/before_consolidation.db
cp data/before_consolidation.db data/try1.db
secondlook-video consolidate <run_id> --db data/try1.db
secondlook-video report <run_id>_consolidation_<timestamp> --db data/try1.db
# change the prompts, then repeat with a fresh copy (try2.db, ...)
```

## VLM server settings

The server (`src/secondlook_video/server/app.py`) reads `MOLMO_*` environment variables, which can also go in `.env`. The defaults are those of the submission runs. The agent's trace does **not** record these settings.

| Variable | Default | Used for the submission |
| --- | --- | --- |
| `MOLMO_MODEL_ID` | `allenai/Molmo2-4B` | default |
| `MOLMO_REVISION` | none (the revision in the Hugging Face cache) | not set; the cache held `042abfa7a38879a376cec03d949eff0aefaa0600` |
| `MOLMO_DTYPE` | `auto` | default (resolved to float32) |
| `MOLMO_MAX_FRAMES` | `384` | default |
| `MOLMO_MAX_SIDE` | `0` (no resize) | default |
| `MOLMO_MAX_INPUT_TOKENS` | `35560` | default |
| `MOLMO_MAX_NEW_TOKENS` | `2048` | `2048` |
| `MOLMO_ALLOWED_ROOT` | `SECONDLOOK_DATA_ROOT` when started with `serve-vlm` | the data folder |
| `MOLMO_CONTRACT` | the `molmo_video_contract.json` shipped with the package | default |

transformers version: 4.57.1. To reproduce the submission, pin the revision:

```bash
MOLMO_REVISION=042abfa7a38879a376cec03d949eff0aefaa0600 secondlook-video serve-vlm
```

The server can also be started directly: `uvicorn secondlook_video.server.app:app --host 127.0.0.1 --port 8001`. In that case `MOLMO_ALLOWED_ROOT` defaults to `/`, so set it.

`molmo_video_contract.json` records how `molmo_utils` prepares video input. The server uses it to build the same input from the frames the agent chooses. Record a new contract only after changing the model stack: `python -m secondlook_video.server.contract VIDEO --out FILE`, then set `MOLMO_CONTRACT=FILE`.

**Known issue:** the server settings live only in environment variables and code defaults. A future version will load them from a config file, require a pinned revision and report its settings, so that each run's trace can store them.

## Outputs

All outputs are under the data root:

| Output | Where |
| --- | --- |
| Memory (SQLite: videos, frames, runs, profile, moments, events, open questions) | `secondlook.db` |
| Trace (one JSON record per step) | `traces/<run_id>.jsonl` |
| Constant-frame-rate video and indexed frames | `videos/<short id>/` |
| HTML report | next to the trace (`.html`) |

## Repository layout

```
src/secondlook_video/
  cli.py            the secondlook-video command
  config.py         settings (.env, run settings, JSON overrides)
  ingest.py         re-encoding, hashing, frame extraction
  vlm_client.py     HTTP client for the VLM server
  storage/          SQLite tables, database opening, frame index
  memory/           write operations (validated) and text views
  tools/            the planner's tools and the tool registry (read_memory and finish are
                    registered for future agents; no phase offers them yet)
  agent/            planner client, prompts (phases.py), loop, critic, consolidation, runner
  tracing/          trace writing and reading
  viewer/           the HTML run report
  server/           the Molmo2 VLM server (optional extra)
configs/            example run-setting overrides
```

## Limitations

- No search over the memory yet.
- Entities and edges exist in the schema, but the runs do not populate them.
- The coverage can vary between runs of the same video.
- Captions are only as reliable as the VLM. Times inside captions are VLM estimates, while frame times are exact.



## Citation

If you use SecondLook, please cite the paper (see also `CITATION.cff`):

```bibtex
TBC
```


