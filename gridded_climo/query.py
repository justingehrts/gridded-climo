"""A UI-level request (When x What x options) -> registry Metric. Shared by the CLI and Streamlit."""
from __future__ import annotations

import calendar
import datetime as dt
import os
from dataclasses import dataclass, field

from .precomputed import DATA_DIR, has_occurrence, shipped_years
from .regions import PRESAVED_REGION, max_live_days, presaved_bbox
from .registry import Metric, Style

WHENS = ("first", "last", "range_specific", "range_normal", "sun")
SUN_ELEMENTS = {"sunrise": "Sunrise", "sunset": "Sunset", "daylen": "Length of day"}
DERIVED_ELEMENTS = ("avgt", "hdd", "cdd", "gdd")
RANGE_ELEMENTS = {"maxt": "High temperature", "mint": "Low temperature", "avgt": "Average temperature", "pcpn": "Precipitation",
                  "snow": "Snowfall", "hdd": "Heating degree days (base 65)", "cdd": "Cooling degree days (base 65)",
                  "gdd": "Growing degree days (base 50)"}
RANGE_REDUCES = {"mean": "Average", "sum": "Total", "max": "Maximum", "min": "Minimum", "count": "Number of days", "pct": "Percent of days"}
TEMP_ELEMENTS = {"mint": "Low (min) temperature", "maxt": "High (max) temperature"}
# Pre-saved temperature thresholds (grid AND stations): every 10 degrees, plus 28, 32 and 36 for the cold-side (<=) maps.
# The grid method can ONLY use these (its first/last dates can't be computed on demand in the hosted app); the station method
# serves these instantly and fetches any other whole degree from ACIS on demand (~15-30 s).
def _menu(lo: int, hi: int, extras: tuple[int, ...] = ()) -> tuple[int, ...]:
    return tuple(sorted(set(range(lo, hi + 1, 10)) | set(extras)))


_COLD_EXTRAS = (28, 32, 36)
MENU: dict[tuple[str, str], tuple[int, ...]] = {
    ("mint", "le"): _menu(-10, 50, _COLD_EXTRAS), ("maxt", "le"): _menu(-10, 50, _COLD_EXTRAS),
    ("maxt", "ge"): _menu(50, 100), ("mint", "ge"): _menu(40, 80),
}
GRID_RANGES: dict[tuple[str, str], tuple[int, int]] = {k: (v[0], v[-1]) for k, v in MENU.items()}   # field bounds only
STATION_MENU: dict[tuple[str, str], tuple[float, ...]] = {**MENU, ("snow", "ge"): (0.1, 1.0, 3.0)}
DEFAULT_THRESHOLD: dict[tuple[str, str], int] = {("mint", "le"): 32, ("maxt", "le"): 32, ("maxt", "ge"): 90, ("mint", "ge"): 70}
NOHRSC_START = dt.datetime(2008, 10, 1)


def last_complete_year(season: dict, today: dt.date | None = None) -> int:
    """Latest season-start year whose season has finished (>5 days ago), so shipped/live data never reaches a season in progress."""
    today = today or dt.date.today()
    (sm, sd), (em, ed) = season["start"], season["end"]
    y = today.year
    while dt.date(y + (1 if (em, ed) < (sm, sd) else 0), em, ed) >= today - dt.timedelta(days=5):
        y -= 1
    return y


STATION_FIRST_YEAR = 1850   # sanity floor; the real limit is the area's period of record (type POR), and coverage is dense only from ~1895
SPARSE_BEFORE = 1895
NORMALS_PERIOD = (1991, 2020)  # daily-normal files are shipped for this period only


def allow_live() -> bool:
    return os.environ.get("GRIDDED_CLIMO_ALLOW_LIVE") == "1"


def default_season(op: str, direction: str, element: str | None = None) -> dict[str, list[int]]:
    """Cold-side thresholds (<=) run on a Jul-Jun cool season (first = fall, last = spring); snow always does;
    warm-side thresholds (>=) use the calendar year."""
    if element == "snow":
        return {"start": [7, 1], "end": [6, 30]}
    if op in ("le", "lt"):
        return {"start": [7, 1], "end": [6, 30]} if direction == "first" else {"start": [1, 1], "end": [6, 30]}
    return {"start": [1, 1], "end": [12, 31]}


@dataclass
class Query:
    when: str                      # first | last | range_specific | range_normal
    element: str                   # mint | maxt | pcpn | snow
    op: str | None = None          # le | ge   (first/last only)
    value: float | None = None     # threshold X (first/last only)
    reduce: str = "mean"           # mean|sum|max|min|count|pct (range modes); count/pct (and optionally the others) use op/value as a day filter
    start: dt.datetime | dt.date | None = None
    end: dt.datetime | dt.date | None = None
    departure: bool = False        # range_specific only
    stat: str = "mean"             # cross-year: mean|median|percentile
    percentile: float = 50.0
    normal_period: tuple[int, int] = (1991, 2020)
    season: dict[str, list[int]] | None = None   # override default_season
    method: str = "grid"           # first/last only: grid (ACIS Grid 1) | station (MultiStnData, interpolated)
    smooth_km: float = 3.0         # station maps: blur radius after interpolation (0 = hugs each station exactly)
    extra: dict = field(default_factory=dict)


OUTSIDE_PRESAVED = "pre-saved for the Columbus-centered region only"


def unsupported_reason(q: Query, bbox=None) -> str | None:
    """None if runnable, else a short user-facing explanation (UI disables / CLI errors). `bbox` is the map area
    (default: the pre-saved Columbus-centered region); data that is only pre-saved for that region is limited to it."""
    bbox = tuple(bbox) if bbox else PRESAVED_REGION
    if q.when not in WHENS:
        return f"unknown 'when': {q.when}"
    if q.when == "sun":
        if q.element not in SUN_ELEMENTS:
            return f"unsupported element '{q.element}'"
        if not q.start:
            return "Choose a date."
        if q.end is not None and q.end <= q.start:
            return "The end date must be after the start date."
        from .tz import covered
        if not covered(bbox):
            return "Sun maps are available for the United States and nearby areas only (local time zones are needed)."
        return None
    if q.when in ("first", "last"):
        method = "station" if q.element == "snow" else q.method
        if method not in ("grid", "station"):
            return f"unknown method '{q.method}'"
        if q.element == "snow" and q.op != "ge":
            return "Snowfall first/last dates use 'at or above' an amount."
        if q.element not in TEMP_ELEMENTS and q.element != "snow":
            return "First/last dates are available for temperature and snowfall thresholds."
        if q.op not in ("le", "ge") or q.value is None:
            return "Choose 'at or below' / 'at or above' and a threshold."
        if q.element == "snow":
            if abs(q.value * 10 - round(q.value * 10)) > 1e-6:
                return "Snowfall amounts go in tenths of an inch (for example 0.5 or 2.5)."
        elif q.value != round(q.value):
            return "Temperature thresholds must be whole degrees."
        if method == "station":
            lo, hi = (-60, 140) if q.element != "snow" else (0.1, 60)
            if not lo <= q.value <= hi:
                return f"Threshold should be between {lo} and {hi}."
            last = last_complete_year(q.season or default_season(q.op, q.when, q.element))
            if not 0 <= q.smooth_km <= 30:
                return "Smoothing should be between 0 and 30 km."
            if q.normal_period[0] < STATION_FIRST_YEAR:
                return f"Station data is used from {STATION_FIRST_YEAR} onward."
            if q.normal_period[1] > last:
                return f"The latest completed season is {last}; choose an end year of {last} or earlier."
            return None
        if presaved_bbox(bbox) is None and not allow_live():
            return (f"Grid first/last dates are {OUTSIDE_PRESAVED}. For this area use the Stations method "
                    "(it works anywhere in the lower 48).")
        cover = shipped_years(DATA_DIR).get("grid")  # grid first/last dates come only from shipped data (GridData has no server-side first/last)
        if cover and q.season is None and not allow_live():
            if q.normal_period[0] < cover[0] or q.normal_period[1] > cover[1]:
                return f"Grid data ships for {cover[0]}-{cover[1]}; choose Stations to use other years."
        menu = MENU[(q.element, q.op)]
        if q.season is None and not allow_live() and q.value not in menu:
            return (f"The grid method only has pre-saved thresholds at {', '.join(str(v) for v in menu)}°F for this variable; "
                    "use Stations for any other value.")
        if q.season is None and not allow_live() and not has_occurrence(DATA_DIR, q.element, q.op, q.value, q.when):
            return f"{q.value:g}°F isn't pre-saved for the grid method yet; use Stations (any value works)."
        return None
    if q.element == "snow":
        if q.when == "range_normal":
            if tuple(q.normal_period) != NORMALS_PERIOD:
                return f"Snowfall normals are NCEI's official {NORMALS_PERIOD[0]}-{NORMALS_PERIOD[1]} values; use that period."
            if not (q.start and q.end):
                return "Choose a start and end month."
            if q.start.day != 1 or q.end.day != calendar.monthrange(2001, q.end.month)[1]:
                return "Average snowfall uses whole months (official monthly normals)."
            return None
        if q.departure:
            if tuple(q.normal_period) != NORMALS_PERIOD:
                return f"Snowfall departures use NCEI's official {NORMALS_PERIOD[0]}-{NORMALS_PERIOD[1]} normals; use that period."
            if not (q.start and q.end):
                return "Choose a start and end date."
            if q.end < q.start:
                return "The end date is before the start date."
            if (q.end - q.start).days > 366:
                return "Choose a range of one year or less."
            return None
        if q.extra.get("source") == "stations":
            if not (q.start and q.end):
                return "Choose a start and end date."
            if q.end < q.start:
                return "The end date is before the start date."
            if (q.end - q.start).days > 366:
                return "Choose a range of one year or less."
            return None
        if not (q.start and q.end):
            return "Choose a start and end time."
        if isinstance(q.start, dt.datetime) and q.start < NOHRSC_START:
            return "NOHRSC snowfall analyses begin Oct 2008; choose Stations + reports for earlier storms."
        return None
    if q.element not in ("mint", "maxt", "pcpn") + DERIVED_ELEMENTS:
        return f"unsupported element '{q.element}'"
    if q.reduce not in RANGE_REDUCES:
        return f"unknown summary '{q.reduce}'"
    if q.element == "pcpn" and q.extra.get("source") == "mrms":
        return _mrms_reason(q, bbox)
    filtered = q.reduce in ("count", "pct") or q.value is not None
    if filtered:
        if q.op not in ("le", "ge", "lt", "gt") or q.value is None:
            return "Choose 'at or below' / 'at or above' and a threshold for the days to include."
        if q.when == "range_normal" or q.departure:
            return "Day counts and thresholded summaries work for specific dates only (the shipped daily normals are averages)."
    if q.element in DERIVED_ELEMENTS and (q.when == "range_normal" or q.departure):
        return "Average temperature and degree days work for specific dates only for now."
    if (q.when == "range_normal" or q.departure) and tuple(q.normal_period) != NORMALS_PERIOD and not allow_live():
        return f"Daily normals are shipped for {NORMALS_PERIOD[0]}-{NORMALS_PERIOD[1]} only; use that normal period."
    if (q.when == "range_normal" or q.departure) and presaved_bbox(bbox) is None:      # normals can't be computed live, so no escape hatch
        return f"Departure from normal and normal-period averages use daily normals that are {OUTSIDE_PRESAVED}."
    if q.when == "range_normal" and q.reduce not in ("mean", "sum"):
        return "Averaging over the normal period supports mean and total only (not max/min)."
    if q.departure and q.reduce not in ("mean", "sum"):
        return "Departure from normal supports mean and total only (not max/min)."
    if q.when == "range_specific" and not (q.start and q.end):
        return "Choose a start and end date."
    if q.when == "range_specific" and (q.end - q.start).days > 366:
        return "Choose a range of one year or less."
    if q.when == "range_specific" and q.end < q.start:
        return "The end date is before the start date."
    if q.when == "range_specific":
        days = (q.end - q.start).days + 1
        if q.element in DERIVED_ELEMENTS:
            days *= 2                                  # max and min grids are both pulled
        if days > max_live_days(bbox):
            return (f"This area is large, so a map can use at most {max_live_days(bbox)} days of daily data "
                    f"(you chose {days}). Shorten the range or pick a smaller region.")
    if q.when == "range_normal" and not (q.start and q.end):
        return "Choose a month/day start and end."
    return None


def _mrms_reason(q: Query, bbox) -> str | None:
    """Rules for the MRMS (radar + gauge) precipitation source: specific dates only, totals / wettest day / day counts."""
    from . import mrms
    from .tz import covered
    if q.when != "range_specific":
        return "MRMS precipitation works for specific dates only (it has no daily normals)."
    if q.reduce not in ("sum", "max", "count", "pct"):
        return "MRMS precipitation supports total, wettest day, and day counts."
    if q.departure and q.reduce != "sum":
        return "Departure from normal supports totals only."
    if q.reduce in ("count", "pct") and (q.op not in ("ge", "le") or q.value is None):
        return "Choose a rainfall amount for the days to count."
    if q.departure and q.reduce in ("count", "pct"):
        return "Departure from normal supports totals only."
    if not (q.start and q.end):
        return "Choose a start and end date."
    if q.end < q.start:
        return "The end date is before the start date."
    if q.start < mrms.MRMS_START:
        return f"MRMS data begins {mrms.MRMS_START:%b} {mrms.MRMS_START.day}, {mrms.MRMS_START.year}; choose later dates or the ACIS gauge grid."
    if q.end >= dt.date.today():
        return "MRMS needs the whole day to have ended; choose an end date of yesterday or earlier."
    days = (q.end - q.start).days + 1
    if days > mrms.MAX_DAYS:
        return f"MRMS maps use up to {mrms.MAX_DAYS} days at a time (you chose {days}); shorten the range or use the ACIS gauge grid."
    if not covered(bbox):
        return "MRMS maps cover the lower 48 and nearby areas only."
    w, s, e, n = bbox
    if (e - w) * (n - s) > mrms.MAX_AREA_SQ_DEG:
        return "This area is too large for MRMS (about 1 km cells); pick a smaller region or use the ACIS gauge grid."
    if q.departure:
        if tuple(q.normal_period) != NORMALS_PERIOD and not allow_live():
            return f"Daily normals are shipped for {NORMALS_PERIOD[0]}-{NORMALS_PERIOD[1]} only; use that normal period."
        if presaved_bbox(bbox) is None:
            return f"Departure from normal uses daily normals that are {OUTSIDE_PRESAVED}."
    return None


def _style(q: Query) -> Style:
    if q.when == "sun":
        if q.end is not None:
            return Style(ramp="coolwarm", mode="stepped", steps=6, units_label="min")
        return Style(ramp="YlOrBr" if q.element == "daylen" else "Spectral", reverse=q.element != "daylen", mode="stepped", steps=6,
                     units_label="time" if q.element != "daylen" else "hours:min")
    if q.when in ("first", "last"):
        # Warmer = red. Later first-<=X and earlier last-<=X are warmer; the reverse holds for >=X.
        return Style(ramp="RdYlBu", reverse=(q.when == "first") == (q.op == "le"), mode="stepped", steps=6, units_label="date")
    if q.element == "snow" and q.departure:
        return Style(ramp="RdBu", mode="stepped", steps=8, symmetric=True, units_label="in")     # blue = more snow than normal
    if q.element == "snow":
        return Style(ramp="Blues", mode="stepped", steps=10, vmin=0.5, vmax=24, hide_below=0.1, units_label="in")
    if q.reduce == "count" and q.when != "first":
        return Style(ramp="YlOrRd", mode="stepped", steps=6, units_label="days")
    if q.reduce == "pct":
        return Style(ramp="YlOrRd", mode="stepped", steps=6, units_label="%")
    if q.element in ("hdd", "cdd", "gdd"):
        return Style(ramp={"hdd": "Blues", "cdd": "YlOrRd", "gdd": "YlGn"}[q.element], mode="stepped", steps=6,
                     units_label="°F-days" if q.reduce != "max" else "°F-days")
    if q.departure:
        return Style(ramp="coolwarm", mode="stepped", steps=6, symmetric=True,
                     units_label="in" if q.element == "pcpn" else "°F")
    if q.element == "pcpn":
        return Style(ramp="YlGnBu", mode="stepped", steps=10, units_label="in")
    return Style(ramp="Spectral", reverse=True, mode="stepped", steps=6, units_label="°F")


def _stat_prefix(q: Query) -> str:
    return {"mean": "Average Date of", "median": "Median Date of", "min": "Earliest", "max": "Latest",
            "percentile": f"{q.percentile:g}th Percentile Date of"}[q.stat]


def describe(q: Query) -> str:
    if q.when == "sun":
        name = SUN_ELEMENTS[q.element]
        d = lambda x: f"{x:%b} {x.day}, {x.year}"
        if q.end is None:
            return f"{name} on {d(q.start)}" if q.element != "daylen" else f"Length of Day on {d(q.start)}"
        return f"Change in {name if q.element != 'daylen' else 'Day Length'}, {d(q.start)} to {d(q.end)}"
    el = {"mint": "Low", "maxt": "High", "pcpn": "Precipitation", "snow": "Snowfall", "avgt": "Average Temperature",
          "hdd": "Heating Degree Days", "cdd": "Cooling Degree Days", "gdd": "Growing Degree Days"}[q.element]
    if q.when in ("first", "last"):
        what = (f"Snowfall of {q.value:g}\" or More" if q.element == "snow"
                else f"{el} of {q.value:g}°F or {'Colder' if q.op == 'le' else 'Warmer'}")
        title = f"{_stat_prefix(q)} {q.when.title()} {what}"
        return title + (" on Record" if q.stat in ("min", "max") else "")
    kind = {"mean": "Average", "sum": "Total", "max": "Maximum", "min": "Minimum"}.get(q.reduce)
    if q.element == "snow":
        if q.when == "range_normal" and q.start and q.end:
            from .snow_normals import window_label
            return f"Average {window_label(q.start.month, q.end.month)} Snowfall"
        if q.departure:
            return "Snowfall Departure from Normal"
        if q.extra.get("source") == "stations":
            return "Storm Total Snowfall (Stations + Reports)"
        return "Snowfall Total"
    unit = "in" if q.element == "pcpn" else "°F"
    if q.value is not None and q.op:
        rel = f"{'≤' if q.op in ('le', 'lt') else '≥'} {q.value:g}{unit}"
        if q.reduce in ("count", "pct"):
            return f"{'Number' if q.reduce == 'count' else 'Percent'} of Days with {el} {rel}"
        return f"{kind} {el} on Days {rel}"
    label = f"{kind} {el}" if q.element != "pcpn" else f"{kind if q.reduce != 'mean' else 'Average'} Precipitation"
    return label + (" Departure from Normal" if q.departure else "")


def metric_from_query(q: Query) -> Metric:
    why = unsupported_reason(q)
    if why:
        raise ValueError(why)
    style, title = _style(q), describe(q)
    if q.when in ("first", "last"):
        return Metric(
            name=f"{q.when}_{q.element}_{q.op}{q.value:g}", kind="climatology", element=q.element,
            source="acis_stn" if (q.element == "snow" or q.method == "station") else "acis_grid1",
            title=title, threshold={"op": q.op, "value": q.value}, direction=q.when,
            season=q.season or default_season(q.op, q.when, q.element),
            cross_year={"stat": q.stat, **({"p": q.percentile} if q.stat == "percentile" else {})}, style=style,
        ).validate()
    if q.when == "sun":
        return Metric(name=f"sun_{q.element}{'_change' if q.end else ''}", kind="sun", source="astro", element=q.element, title=title,
                      change=q.end is not None, style=style).validate()
    if q.element == "snow" and q.when == "range_normal":
        return Metric(name="snow_normal_window", kind="period", source="acis_stn", element="snow", title=title, reduce="sum",
                      normal="average", style=Style(**{**style.__dict__, "vmin": None, "vmax": None})).validate()
    if q.element == "snow" and q.departure:
        return Metric(name="snow_departure", kind="period", source="acis_stn", element="snow", title=title, reduce="sum",
                      normal="departure", style=style).validate()
    if q.element == "snow" and q.extra.get("source") == "stations":
        return Metric(name="storm_total_snow_stations", kind="period", source="acis_stn", element="snow", title=title, reduce="sum",
                      style=style).validate()
    if q.element == "snow":
        return Metric(name="storm_total_snow", kind="storm", source="nohrsc", element="snow", title=title, style=style).validate()
    normal = "average" if q.when == "range_normal" else ("departure" if q.departure else None)
    source = "mrms" if q.element == "pcpn" and q.extra.get("source") == "mrms" else "acis_grid1"
    return Metric(name=f"{q.element}_{q.reduce}_{q.when}" + ("_mrms" if source == "mrms" else ""), kind="period", source=source, element=q.element,
                  title=title, reduce=q.reduce, normal=normal, style=style,
                  threshold={"op": q.op, "value": q.value} if q.value is not None else None).validate()
