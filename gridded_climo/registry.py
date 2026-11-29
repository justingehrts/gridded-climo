"""Metric registry: each product is a config entry, not a script."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

KINDS = {"climatology", "period", "storm", "sun"}
ELEMENTS = {"mint", "maxt", "pcpn", "snow", "snwd", "avgt", "hdd", "cdd", "gdd", "sunrise", "sunset", "daylen"}
SUN_ELEMENTS = {"sunrise", "sunset", "daylen"}
DERIVED = {"avgt", "hdd", "cdd", "gdd"}   # computed from daily max/min grids
OPS = {"le", "lt", "ge", "gt"}
DIRECTIONS = {"first", "last"}
STATS = {"mean", "median", "percentile", "min", "max"}  # min/max = earliest/latest date on record
PERIOD_REDUCES = {"sum", "mean", "max", "min", "count", "pct"}   # count/pct = number / percent of days meeting `threshold`
SOURCES = {"acis_grid1", "acis_stn", "nohrsc", "astro", "mrms"}


class RegistryError(ValueError):
    pass


@dataclass
class Style:
    ramp: str = "Viridis"
    reverse: bool = False
    mode: str = "stepped"  # stepped | smooth
    steps: int = 6
    vmin: float | None = None
    vmax: float | None = None
    hide_below: float | None = None  # values below this render fully transparent
    symmetric: bool = False  # diverging data: range is +/- max(|p2|, |p98|) around 0
    # --- user styling (all optional; defaults reproduce the automatic look) ---
    date_mode: str = "auto"  # first/last-date maps: auto | weekly | thirds | half | custom (see binning.py)
    custom_starts: str = ""  # date_mode == custom: "Oct 1, Oct 8, Oct 15, Nov 1" (bin start dates, season order)
    palette: list | None = None  # [[r,g,b,a], ...] imported palette, sampled by position across the bins
    bin_colors: dict | None = None  # {bin label: [r,g,b,a]} manual per-bin overrides (date bins)
    dropped_bins: list | None = None  # date bins the user deleted, as bin start dates "10-7"; the rest keep their starts (see render/style.py)
    legend_rows: list | None = None  # numeric custom legend: [[from, to, r,g,b,a], ...], see render/legend.py (old [value,r,g,b,a] rows also load)
    units_label: str = ""
    smooth_edges: bool = True   # render from a finer, interpolated grid so band edges are smooth curves instead of cell stair-steps
    mask_water: bool = True     # leave oceans and large lakes (the Great Lakes) uncolored


@dataclass
class Metric:
    name: str
    kind: str
    source: str
    element: str | None = None
    title: str = ""
    # climatology
    threshold: dict[str, Any] | None = None  # {op, value}
    direction: str | None = None
    season: dict[str, list[int]] | None = None  # {start:[m,d], end:[m,d]}
    cross_year: dict[str, Any] = field(default_factory=lambda: {"stat": "mean"})
    min_years_frac: float = 0.5
    # period
    reduce: str | None = None
    change: bool = False  # sun: change between the two dates instead of the value on one date
    normal: str | None = None  # None | "departure"
    style: Style = field(default_factory=Style)

    def validate(self) -> "Metric":
        def bad(msg):
            raise RegistryError(f"metric '{self.name}': {msg}")

        if self.kind not in KINDS:
            bad(f"kind must be one of {sorted(KINDS)}")
        if self.source not in SOURCES:
            bad(f"source must be one of {sorted(SOURCES)}")
        if self.kind in ("climatology", "period") and self.element not in ELEMENTS - SUN_ELEMENTS:
            bad(f"element must be one of {sorted(ELEMENTS - SUN_ELEMENTS)}")
        if self.kind == "climatology":
            if not self.threshold or self.threshold.get("op") not in OPS or "value" not in self.threshold:
                bad("threshold needs {op: le|lt|ge|gt, value: <number>}")
            if self.direction not in DIRECTIONS:
                bad("direction must be first|last")
            if not self.season or set(self.season) != {"start", "end"}:
                bad("season needs {start: [m, d], end: [m, d]}")
            if self.cross_year.get("stat") not in STATS:
                bad(f"cross_year.stat must be one of {sorted(STATS)}")
            if self.cross_year["stat"] == "percentile" and not 0 <= self.cross_year.get("p", -1) <= 100:
                bad("cross_year.p (0-100) required for percentile")
        if self.kind == "sun" and self.element not in SUN_ELEMENTS:
            bad(f"sun maps need element one of {sorted(SUN_ELEMENTS)}")
        if self.kind == "period":
            if self.reduce not in PERIOD_REDUCES:
                bad(f"reduce must be one of {sorted(PERIOD_REDUCES)}")
            if self.threshold is not None and (self.threshold.get("op") not in OPS or "value" not in self.threshold):
                bad("threshold needs {op: le|lt|ge|gt, value: <number>}")
            if self.reduce in ("count", "pct") and not self.threshold:
                bad("count/pct need a threshold")
            if self.normal not in (None, "departure", "average"):
                bad("normal must be null, 'departure' (specific dates minus normal) or 'average' (same month/days averaged over the normal period)")
        if self.style.mode not in ("stepped", "smooth"):
            bad("style.mode must be stepped|smooth")
        return self


def _build(name: str, raw: dict[str, Any]) -> Metric:
    raw = dict(raw)
    style = Style(**raw.pop("style", {}))
    try:
        return Metric(name=name, style=style, **raw).validate()
    except TypeError as e:
        raise RegistryError(f"metric '{name}': {e}") from None


def load_registry(path: str | Path | None = None) -> dict[str, Metric]:
    path = Path(path) if path else Path(__file__).with_name("metrics.yaml")
    data = yaml.safe_load(path.read_text()) or {}
    return {name: _build(name, raw) for name, raw in data.items()}
