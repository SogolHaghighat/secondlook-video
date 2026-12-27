"""The planner's tools. Importing this package registers every tool with the registry:
each module's @register_tool decorator runs on import.

Registered is not the same as offered: each phase in agent/phases.py lists the tools the
planner may call there. read_memory and finish are registered but offered by no phase.
"""
from . import (  # noqa: F401
    ask_vlm,
    critic_review,
    finish,
    glance,
    read_memory,
    segment,
    write_memory,
)
