"""Time-based coverage of the video by fine moments: the critic's progress report."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CoverageReport:
    covered_seconds: float
    duration_seconds: float
    uncovered_ranges: list[tuple[float, float]]   # gaps of at least min_gap_seconds

    @property
    def covered_fraction(self) -> float:
        return self.covered_seconds / self.duration_seconds


def compute_fine_coverage(moments, duration_seconds: float, min_gap_seconds: float) -> CoverageReport:
    """Coverage by fine moments that were not merged away.

    `moments` need t_start, t_end, level and merged_into (the Moment model fields)."""
    fine_ranges = sorted(
        (max(0.0, moment.t_start), min(duration_seconds, moment.t_end))
        for moment in moments
        if moment.level == "fine" and moment.merged_into is None
    )
    merged_ranges: list[list[float]] = []
    for range_start, range_end in fine_ranges:
        if merged_ranges and range_start <= merged_ranges[-1][1]:
            merged_ranges[-1][1] = max(merged_ranges[-1][1], range_end)
        else:
            merged_ranges.append([range_start, range_end])

    covered_seconds = sum(end - start for start, end in merged_ranges)

    uncovered_ranges = []
    previous_end = 0.0
    for range_start, range_end in merged_ranges + [[duration_seconds, duration_seconds]]:
        if range_start - previous_end >= min_gap_seconds:
            uncovered_ranges.append((previous_end, range_start))
        previous_end = max(previous_end, range_end)

    return CoverageReport(covered_seconds, duration_seconds, uncovered_ranges)