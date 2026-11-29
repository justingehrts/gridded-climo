"""Execute a Metric/Query and return a renderable result. The single code path used by the CLI and Streamlit."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from .acis import ACISClient
from .cache import Cache
from .config import Settings
from .grid import Grid
from .nohrsc import NOHRSC
from .precomputed import DATA_DIR
from .products.climatology import climatology
from .products.period import normal_window_average, period_summary
from .query import Query, metric_from_query
from .registry import Metric, Style


@dataclass
class Result:
    grid: Grid
    name: str
    style: Style
    label_fmt: Callable[[float], str] | None
    slug: str
    note: str = ""
    points: dict | None = None  # station markers for the preview (station method)
    ref: tuple[int, int] | None = None  # (month, day) of offset 0 for first/last-date maps (enables date bins)
    label_kind: str | None = None       # "clock" | "duration" | "delta" for sun maps (how legend numbers are written)


def _to_date(d) -> dt.date:
    return d.date() if isinstance(d, dt.datetime) else d


def run_metric(metric: Metric, st: Settings, start=None, end=None, method: str = "auto", data_dir=DATA_DIR,
               allow_live: bool = True, log=print, reports: bool = False, smooth_km: float = 3.0) -> Result:
    cache = Cache(st.cache_dir)
    client = ACISClient(st.acis_base_url, cache) if allow_live else None  # None = shipped data only
    name, label_fmt, note, points, ref_md = metric.title or metric.name, None, "", None, None

    if metric.kind == "climatology":
        grid, info = climatology(metric, client, st.bbox, st.normal_period, data_dir, log, smooth_km)
        ref = dt.date(2001, info["ref_month"], info["ref_day"])  # non-leap reference year
        label_fmt = lambda v: (ref + dt.timedelta(days=int(round(v)))).strftime("%b %-d")
        ref_md = (info["ref_month"], info["ref_day"])
        name += f" ({info['years'][0]}-{info['years'][1]})"
        points = info.get("points")
        if info["source"] == "station":
            note = (f"Station-based: {len(points['value'])} stations interpolated (IDW + {info['smooth_km']:g} km smoothing, up to {info['reach_km']:.0f} km from a station); blank where no station is close enough or "
                    "the threshold is reached in fewer than half of the years; "
                    + ("pre-saved data" if info["data_source"] == "shipped" else "fetched live from ACIS"))
        else:
            note = "ACIS Grid 1 (precomputed)" if info["source"] == "precomputed" else "ACIS Grid 1, computed live"
    elif metric.kind == "period":
        if not (start and end):
            raise ValueError("period metrics need a start and end")
        s, e = _to_date(start), _to_date(end)
        if metric.normal == "average" and metric.element == "snow":
            from .products.snow_normals import snow_normal_window
            from .snow_normals import window_months
            grid, info = snow_normal_window(st.bbox, window_months(s.month, e.month), client, data_dir, smooth_km)
            name += " (1991-2020 normal)"
            points = info["points"]
            label_fmt = lambda v: f'{round(v, 2):g}"'
            from .sun import tidy_style
            metric = replace(metric, style=tidy_style(metric.style, grid.data, symmetric=False, floor0=True,
                                                      nice=(0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50)))
            note = (f"NCEI 1991-2020 snowfall normals at {len(points['value'])} stations, interpolated (IDW + {info['smooth_km']:g} km "
                    f"smoothing, up to {info['reach_km']:.0f} km from a station); "
                    + ("pre-saved data" if info["data_source"] == "shipped" else "fetched live from ACIS"))
        elif metric.name == "storm_total_snow_stations":
            from .products.snow_storm import snow_station_total_map
            from .sun import tidy_style
            grid, info = snow_station_total_map(st.bbox, s, e, client, reports, smooth_km)
            name += f" ({s} to {e}, stations + reports)"
            points = info["points"]
            label_fmt = lambda v: f'{round(v, 2):g}"'
            metric = replace(metric, style=tidy_style(metric.style, grid.data, symmetric=False, floor0=True,
                                                      nice=(0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50)))
            note = (f"ACIS station snowfall summed over calendar days ({info['n_stations']} stations; station days end in the morning, "
                    f"so this is not an exact hour window)"
                    + (f" plus {info['n_reports']} NWS storm reports not near a station" if reports and not info["lsr_note"] else "")
                    + f", interpolated (IDW + {info['smooth_km']:g} km smoothing, up to {info['reach_km']:.0f} km from a point)"
                    + (f"; {info['lsr_note']}" if info["lsr_note"] else "") + "; fetched live")
        elif metric.normal == "departure" and metric.element == "snow":
            from .products.snow_normals import snow_departure_map
            from .sun import tidy_style
            grid, info = snow_departure_map(st.bbox, s, e, client, smooth_km)
            name += f" ({s} to {e}, vs 1991-2020 normal)"
            points = info["points"]
            label_fmt = lambda v: f'{round(v, 2):+g}"' if round(v, 2) else '0"'
            metric = replace(metric, style=tidy_style(metric.style, grid.data, symmetric=True,
                                                      nice=(0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50)))
            note = (f"Observed snowfall minus the 1991-2020 normal (ACIS daily normals) at {len(points['value'])} stations, interpolated "
                    f"(IDW + {info['smooth_km']:g} km smoothing, up to {info['reach_km']:.0f} km from a station); station days end in the "
                    "morning, so a date's snow is mostly the 24 h before ~7 AM; fetched live from ACIS")
        elif metric.source == "mrms":
            if not allow_live:
                raise RuntimeError("live data access is disabled")
            from . import mrms
            from .precomputed import actual_indices, load_normals
            from .products.period import weighted_reduce
            from .regions import presaved_bbox
            eff = (presaved_bbox(tuple(st.bbox)) or st.bbox) if metric.normal == "departure" else st.bbox
            thr = (metric.threshold["op"], float(metric.threshold["value"])) if metric.threshold else None
            grid, info = mrms.period_total(eff, s, e, metric.reduce, st.cache_dir, thr, log=log)
            if metric.normal == "departure":
                normals, _, ntemplate = load_normals(data_dir, "pcpn", st.normal_period)
                norm = weighted_reduce(normals[actual_indices(s, e)], np.ones(len(actual_indices(s, e)), "float32"), "sum")
                grid = grid.with_data(grid.data - mrms.resample_to(ntemplate.with_data(norm), grid))
            name += f" ({s} to {e}, MRMS)" + (f", vs {st.normal_period[0]}-{st.normal_period[1]} normal" if metric.normal else "")
            note = (f"NOAA MRMS gauge-corrected radar estimate (Pass 2, ~1 km), summed over local calendar days (midnight to midnight in each "
                    f"cell's own time zone); {info['files']} files"
                    + (f"; {info['spikes']} isolated radar {'spike' if info['spikes'] == 1 else 'spikes'} smoothed out" if info["spikes"] else "")
                    + (f"; departure is measured against the {st.normal_period[0]}-{st.normal_period[1]} ACIS daily normals" if metric.normal else "")
                    + "; fetched live")
        elif metric.normal == "average":
            grid, info = normal_window_average(metric, st.bbox, (s.month, s.day), (e.month, e.day), st.normal_period, data_dir)
            name += f" ({s:%b %-d}–{e:%b %-d}, {info['years'][0]}-{info['years'][1]} average)"
        else:
            if client is None:
                raise RuntimeError("live ACIS access is disabled")
            from .regions import presaved_bbox
            eff = (presaved_bbox(tuple(st.bbox)) or st.bbox) if metric.normal == "departure" else st.bbox   # normals exist for the pre-saved region only
            grid = period_summary(metric, client, eff, s, e, st.normal_period, data_dir, log)
            name += f" ({s} to {e})" + (f", vs {st.normal_period[0]}-{st.normal_period[1]} normal" if metric.normal else "")
    elif metric.kind == "sun":
        if not start:
            raise ValueError("sun maps need a date")
        from .sun import LABEL_KINDS, sun_grid, tidy_style
        s0, e0 = _to_date(start), _to_date(end) if (metric.change and end) else None
        grid, info = sun_grid(metric.element, st.bbox, s0, e0)
        kind = "delta" if metric.change else ("duration" if metric.element == "daylen" else "clock")
        label_fmt = LABEL_KINDS[kind]
        style = tidy_style(metric.style, grid.data, symmetric=False)
        note = "Astronomical sunrise/sunset (upper limb, standard refraction), local clock time"
        if info["dst_shift"]:
            note += f"; the range includes a daylight-saving clock change, so sunrise/sunset changes include a {info['dst_shift'] / 60:g}-hour jump"
        return Result(grid, name, style, label_fmt, metric.name, note, None, None, kind)
    elif metric.kind == "storm":
        if not (start and end):
            raise ValueError("storm metrics need a start and end time")
        s, e = (x if isinstance(x, dt.datetime) else dt.datetime.combine(x, dt.time()) for x in (start, end))
        grid, used = NOHRSC(st.nohrsc_base_url, cache).storm_total(s, e, st.bbox, method)
        name += f" ({s:%b %-d %HZ} – {e:%b %-d %HZ}, NOHRSC)"
        note = f"NOHRSC method: {used}"
        label_fmt = lambda v: f'{v:g}"'
        if reports:
            from .iem import fetch_snow_reports
            try:
                pts = fetch_snow_reports(s, e, st.bbox)
                points = {k: np.array(v) for k, v in pts.items()}
                note += f"; {len(pts['value'])} NWS snow reports (IEM)"
            except Exception as ex:  # overlay is optional: never fail the map over it
                note += f"; storm reports unavailable ({type(ex).__name__})"
    else:
        raise ValueError(metric.kind)
    return Result(grid, name, metric.style, label_fmt, metric.name, note, points, ref_md)


def run_query(q: Query, st: Settings | None = None, data_dir=DATA_DIR, allow_live: bool = True, log=print) -> Result:
    st = st or Settings()
    st = Settings(bbox=st.bbox, normal_period=q.normal_period, cache_dir=st.cache_dir,
                  acis_base_url=st.acis_base_url, nohrsc_base_url=st.nohrsc_base_url)
    return run_metric(metric_from_query(q), st, q.start, q.end, q.extra.get("method", "auto"), data_dir, allow_live, log,
                      reports=bool(q.extra.get("reports")), smooth_km=q.smooth_km)
