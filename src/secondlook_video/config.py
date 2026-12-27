"""All configuration in one place. Load once with load_settings().

Machine-specific values and secrets come from the environment or a .env file (not
committed). Run settings are committed defaults, so the code shows what produced a run;
a JSON file of overrides can change them (--config). Every run records its run settings
in the trace (Settings.for_trace()).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import get_type_hints

from dotenv import find_dotenv, load_dotenv

ENV_PREFIX = "SECONDLOOK_"
DEFAULT_MOLMO_URL = "http://127.0.0.1:8001/v1"   # matches `secondlook-video serve-vlm` defaults


class ConfigurationError(RuntimeError):
    """A missing or invalid setting: .env values, the config file, paths."""


def _local(**field_options):
    """Mark a field as machine-specific: read from .env, never written to the trace."""
    return field(metadata={"local": True}, **field_options)


@dataclass(frozen=True)
class Settings:
    # machine-specific / secret (from .env)
    data_root: Path = _local()
    molmo_url: str = _local(default=DEFAULT_MOLMO_URL)
    planner_base_url: str = _local(default="")
    planner_api_key: str = _local(default="", repr=False)   # repr=False: never printed

    # run settings
    molmo_model: str = "allenai/Molmo2-4B"
    vlm_max_tokens: int = 2048
    glance_max_output_tokens: int = 768   # good windows used at most 232 tokens; looped ones burn 2048 (TODO: placeholder - this needs further experiments)
    vlm_timeout_seconds: float = 900.0 # for long videos at a cap of 384 frames,300 s fails

    planner_model: str = "zai-org/GLM-5.3-Flash"
    planner_reasoning_effort: str = "high"   # set explicitly, the model defaults to max
    planner_timeout_seconds: float = 900.0   # high reasoning effort can take minutes per call

    glance_lines_per_minute: float = 1.0   # placeholder for now
    glance_min_lines: int = 8 # placeholder for now
    glance_max_lines: int = 30 # placeholder for now
    glance_chunk_seconds: float = 300.0     # target length of one glance window (placeholder, TBD)
    glance_frames_per_chunk: int = 64       # frames sent per window (placeholder, TBD)

    # agent loop (placeholders, TBD; every value is recorded in the trace)
    max_notice_attend_rounds: int = 7         # hard cap; the critic can stop earlier
    segment_fallback_seconds: float = 120.0    # used when the planner's segmentation fails
    ask_vlm_default_frames: int = 32           # frames per Attend call unless the planner sets frame_count
    notice_max_new_questions_first: int = 3    # the first Notice seeds the queue
    notice_max_new_questions_later: int = 1    # later Notices follow the latest answer

    critic_gap_question_priority: int = 5      # placeholder; TODO to verify later
    critic_max_gap_questions: int = 1          # placeholder; TODO to verify later
    attend_after_critic: bool = True           # after a "continue" review with a gap question, skip Notice once
    critic_min_gap_seconds: int = 60           # placeholder: TODO a good estimate could be the length of the segment which should be calculated from each run
    critic_reasoning_effort: str = "high"
    critic_every_n_rounds: int = 3             # 0 switches the critic off (useful as a baseline run); TODO verify this value

    consolidation_max_attempts_per_phase: int = 2        # first try plus one retry; placeholder
    consolidation_reasoning_effort: str = "low"

    # budget settings
    max_steps: int = 100 # these are the maximum allowed steps for the planner (GLM model)
    max_vlm_calls: int = 70
    max_planner_tokens: int = 1_000_000
    survey_budget_share: float = 0.5   # TBD: share of remaining VLM calls the survey may use; the rest is for Attend
    consolidation_max_planner_tokens: int = 400_000     # placeholder; TODO to verify later, consolidation has its own budget, so a
                                                        # run that used its whole exploration budget can still consolidate

    trace_prompts: bool = True   # store the full prompts each planner call received

    config_file: str = ""   # JSON file the overrides came from; set by load_settings, empty = defaults

    def for_trace(self) -> dict:
        """Run settings only. Fields marked local (paths, URLs, keys) are left out."""
        return {settings_field.name: getattr(self, settings_field.name)
                for settings_field in fields(self) if not settings_field.metadata.get("local")}

    @property
    def database_path(self) -> Path:
        return self.data_root / "secondlook.db"

    @property
    def traces_directory(self) -> Path:
        return self.data_root / "traces"

    def require_planner(self) -> None:
        """Call before building the planner client."""
        if not (self.planner_base_url and self.planner_api_key):
            raise ConfigurationError(
                f"Set {ENV_PREFIX}PLANNER_BASE_URL and {ENV_PREFIX}PLANNER_API_KEY in .env"
            )


def _env(name: str, default: str | None = None) -> str:
    value = os.environ.get(ENV_PREFIX + name, "")
    if value:
        return value
    if default is not None:
        return default
    raise ConfigurationError(
        f"Missing {ENV_PREFIX}{name}. Copy .env.example to .env and fill it in, "
        f"or pass the value on the command line."
    )


def load_environment(env_file: str | Path | None = None) -> None:
    """Read a .env file into the environment. Variables already set in the shell win.
    Without env_file, look for .env in the current directory and its parents (not next to
    the installed package)."""
    if env_file is not None:
        env_path = Path(env_file)
        if not env_path.is_file():
            raise ConfigurationError(f"env file not found: {env_path}")
        load_dotenv(env_path)
    else:
        load_dotenv(find_dotenv(usecwd=True))


def _check_setting_type(config_path: Path, name: str, value, expected_type):
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type is bool and isinstance(value, bool):
        return value
    if expected_type is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if expected_type is float and is_number:
        return float(value)
    if expected_type is str and isinstance(value, str):
        return value
    raise ConfigurationError(f"{config_path}: setting {name} must be of type "
                       f"{expected_type.__name__}, got {value!r}")


def read_overrides(config_file: str | Path) -> dict:
    """A config file is one JSON object holding only the run settings to change."""
    config_path = Path(config_file)
    if not config_path.is_file():
        raise ConfigurationError(f"Config file not found: {config_path}")
    with open(config_path, encoding="utf-8") as config_handle:
        overrides = json.load(config_handle)
    if not isinstance(overrides, dict):
        raise ConfigurationError(f"{config_path} must hold one JSON object of settings")

    type_hints = get_type_hints(Settings)
    allowed_names = {settings_field.name for settings_field in fields(Settings)
                     if not settings_field.metadata.get("local")
                     and settings_field.name != "config_file"}
    unknown_names = sorted(set(overrides) - allowed_names)
    if unknown_names:
        raise ConfigurationError(
            f"{config_path}: unknown settings {unknown_names}. Paths, URLs and keys "
            f"belong in .env, not in a config file.")
    return {name: _check_setting_type(config_path, name, value, type_hints[name])
            for name, value in overrides.items()}


def load_settings(env_file: str | Path | None = None, config_file: str | Path | None = None,
                  data_root: str | Path | None = None) -> Settings:
    """Settings from the environment (.env), optional JSON overrides and an optional data
    root that replaces SECONDLOOK_DATA_ROOT."""
    load_environment(env_file)
    overrides = read_overrides(config_file) if config_file else {}
    return Settings(
        data_root=Path(data_root or _env("DATA_ROOT")).resolve(),
        molmo_url=_env("MOLMO_URL", DEFAULT_MOLMO_URL),
        planner_base_url=_env("PLANNER_BASE_URL", ""),
        planner_api_key=_env("PLANNER_API_KEY", ""),
        config_file=str(config_file or ""),
        **overrides,
    )
