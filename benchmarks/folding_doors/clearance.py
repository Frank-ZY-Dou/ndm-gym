"""Straight passage through a planar opening. All geometric inputs are in metres."""

from dataclasses import dataclass
from math import hypot, isfinite


@dataclass(frozen=True)
class Panel:
    """A rectangular footprint between two hinge centres, with a nonzero thickness."""

    start: tuple[float, float]
    end: tuple[float, float]
    thickness: float

    def shadow(self, near, far):
        """Project only the part inside the probe's depth interval onto the width axis."""
        x, y = self.start
        u, v = self.end
        length = hypot(u - x, v - y)
        if not all(map(isfinite, (x, y, u, v, self.thickness, length))) or length <= 0 or self.thickness <= 0:
            raise ValueError("Expected a finite panel with positive length and thickness")
        scale = 0.5 * self.thickness / length
        a, b = (y - v) * scale, (u - x) * scale
        corners = [(x + a, y + b), (u + a, v + b), (u - a, v - b), (x - a, y - b)]
        xs = [px for px, py in corners if near <= py <= far]
        for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
            for depth in (near, far):
                if min(y0, y1) < depth < max(y0, y1):
                    xs.append(x0 + (depth - y0) * (x1 - x0) / (y1 - y0))
        return (min(xs), max(xs)) if xs else None


@dataclass(frozen=True)
class Aperture:
    """Fixture-only metric. The arm is excluded. Supply the measured best reachable width."""

    width: float
    near: float
    far: float
    margin: float = 0.0

    def __post_init__(self):
        if not all(map(isfinite, (self.width, self.near, self.far, self.margin))):
            raise ValueError("Nonfinite aperture")
        if not self.near < self.far or not 0 <= self.margin < self.width / 2:
            raise ValueError("Invalid depth interval, width or side margin")

    def widest(self, panels):
        """Largest contiguous probe width along a fixed straight path, in metres."""
        shadows = (panel.shadow(self.near, self.far) for panel in panels)
        right = best = 0.0
        for lo, hi in sorted(span for span in shadows if span is not None):
            best = max(best, min(self.width, lo) - right)
            right = max(right, hi)
        return max(0.0, max(best, self.width - right) - 2 * self.margin)

    def measure(self, panels, max_gap):
        """Return centimetres and fraction of the calibrated maximum for this fixture."""
        gap = self.widest(panels)
        if not 0 < max_gap <= self.width - 2 * self.margin or gap > max_gap + 1e-9:
            raise ValueError("Inconsistent maximum reachable gap")
        return 100 * gap, min(1.0, gap / max_gap)
