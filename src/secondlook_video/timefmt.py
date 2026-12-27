import math


def floor_seconds(value: float, decimals: int = 2) -> float:
    factor = 10 ** decimals
    return math.floor(value * factor + 1e-6) / factor     # the epsilon keeps 1825.43 from becoming 1825.42


def format_seconds(value: float, decimals: int = 2) -> str:
    """Seconds as text, rounded DOWN, so a time near the end of the video never reads as past it."""
    return f"{floor_seconds(value, decimals):.{decimals}f}"