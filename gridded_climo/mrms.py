"""NOAA MRMS gauge-corrected radar precipitation (multi-sensor QPE, Pass 2) as an alternative to the ACIS gauge grid.

Source: the public NOAA bucket https://noaa-mrms-pds.s3.amazonaws.com (no login), 24-hour accumulations that are re-issued every hour as
GRIB2 (gzip), 0.01 degree (about 1 km) CONUS grid, available from mid-Oct 2020. (verified 2026-11)

Calendar days: every pixel uses the 24-hour file that ends at *its own* local midnight (zone from the shipped tz grid), so a map
covers true local calendar days, not 12Z-12Z. A region that spans two time zones needs two files per day.

Radar occasionally produces a lone absurd cell (one test month had a 46 in cell with neighbors at 5-10 in), so each 24-hour grid and
each multi-day total is despiked: a cell far above both the local median and 3x the local median is replaced by that median.
"""
from __future__ import annotations

import datetime as dt
import gzip
import threading
import zoneinfo
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from .cache import Cache
from .grid import Grid

MRMS_BASE = "https://noaa-mrms-pds.s3.amazonaws.com/CONUS/MultiSensor_QPE_24H_Pass2_00.00"
MRMS_START = dt.date(2020, 10, 15)      # first local day with complete files (the archive begins 2020-10-14)
MAX_DAYS = 92                           # about 3 months: ~180 files, a few minutes cold, instant once cached
MAX_AREA_SQ_DEG = 200.0                 # keeps the per-day arrays small enough for a hosted app
# the archive's grid (verified against the .wld/GRIB headers): 7000 x 3500 cells of 0.01 degree, outer edges 130W / 55N
_NI, _NJ, _D, _W0, _N0 = 7000, 3500, 0.01, -130.0, 55.0
SPIKE_ABS_IN, SPIKE_RATIO, SPIKE_WINDOW = 3.0, 3.0, 5
TOTAL_SPIKE_IN = 5.0                    # the same test applied to multi-day totals
_DECODE_LOCK = threading.Lock()         # ecCodes isn't promised thread-safe: downloads run in threads, decoding one at a time


class MRMSUnavailable(RuntimeError):
    """A needed file isn't in the archive (too recent, or before the archive starts)."""


def _crop(bbox) -> tuple[int, int, int, int]:
    """(row0, row1, col0, col1) of the cells lying inside bbox (west, south, east, north)."""
    w, s, e, n = bbox
    c0, c1 = int(np.ceil((w - _W0) / _D - 1e-6)), int(np.floor((e - _W0) / _D + 1e-6))
    r0, r1 = int(np.ceil((_N0 - n) / _D - 1e-6)), int(np.floor((_N0 - s) / _D + 1e-6))
    c0, r0 = max(c0, 0), max(r0, 0)
    c1, r1 = min(c1, _NI), min(r1, _NJ)
    if c1 <= c0 or r1 <= r0:
        raise ValueError(f"bbox {bbox} is outside the MRMS grid")
    return r0, r1, c0, c1


def template(bbox) -> Grid:
    r0, r1, c0, c1 = _crop(bbox)
    return Grid(np.full((r1 - r0, c1 - c0), np.nan, "float32"), _W0 + c0 * _D, _N0 - r0 * _D, _D, _D)


def despike(a: np.ndarray, floor_in: float = SPIKE_ABS_IN) -> tuple[np.ndarray, int]:
    """-> (grid with isolated spikes replaced by the local median, number of cells replaced). `a` is inches, NaN = no data.
    A cell is a spike when it is more than `floor_in` above, and more than SPIKE_RATIO times, its local median."""
    cand = np.isfinite(a) & (a > floor_in)
    if not cand.any():
        return a, 0
    from scipy.ndimage import median_filter
    med = median_filter(np.where(np.isfinite(a), a, 0.0), size=SPIKE_WINDOW, mode="nearest")
    bad = cand & (a > med + floor_in) & (a > med * SPIKE_RATIO)
    return (np.where(bad, med, a).astype("float32"), int(bad.sum())) if bad.any() else (a, 0)


def _url(end_utc: dt.datetime) -> str:
    return f"{MRMS_BASE}/{end_utc:%Y%m%d}/MRMS_MultiSensor_QPE_24H_Pass2_00.00_{end_utc:%Y%m%d-%H}0000.grib2.gz"


def _download(end_utc: dt.datetime, session: requests.Session) -> bytes:
    url = _url(end_utc)
    for attempt in range(4):
        try:
            r = session.get(url, timeout=90)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 3:
                raise
            continue
        if r.status_code in (403, 404):
            raise MRMSUnavailable(f"MRMS has no file for {end_utc:%Y-%m-%d %H}Z yet" if end_utc > dt.datetime.utcnow() - dt.timedelta(days=2)
                                  else f"MRMS has no file for {end_utc:%Y-%m-%d %H}Z")
        if r.status_code >= 500 and attempt < 3:
            continue
        r.raise_for_status()
        return r.content
    raise MRMSUnavailable(f"could not download {url}")


def _decode(gz: bytes, bbox) -> tuple[np.ndarray, int]:
    """GRIB2.gz bytes -> (cropped inches, spike cells fixed)."""
    import eccodes
    with _DECODE_LOCK:
        g = eccodes.codes_new_from_message(gzip.decompress(gz))
        try:
            ni, nj = eccodes.codes_get(g, "Ni"), eccodes.codes_get(g, "Nj")
            if (ni, nj) != (_NI, _NJ):
                raise RuntimeError(f"unexpected MRMS grid {ni}x{nj}")
            mm = eccodes.codes_get_double_array(g, "values").reshape(nj, ni)
        finally:
            eccodes.codes_release(g)
    r0, r1, c0, c1 = _crop(bbox)
    sub = mm[r0:r1, c0:c1].astype("float32")
    sub[(sub < 0) | (sub > 5000)] = np.nan          # negative = no radar coverage / missing
    return despike(sub / 25.4)


def _zone_masks(bbox) -> tuple[dict[str, np.ndarray], list[str]]:
    """Per-zone boolean masks over the crop (cells with no zone, such as lake water, take the nearest zone)."""
    from scipy.ndimage import distance_transform_edt
    from .tz import zone_index
    g = template(bbox)
    h, w = g.data.shape
    lat = g.north - (np.arange(h) + 0.5) * g.dy
    lon = g.west + (np.arange(w) + 0.5) * g.dx
    zi, names = zone_index(np.repeat(lat[:, None], w, axis=1), np.repeat(lon[None, :], h, axis=0))
    if (zi < 0).any():
        if (zi >= 0).sum() == 0:
            raise ValueError("no time-zone data for this area")
        _, (ri, ci) = distance_transform_edt(zi < 0, return_indices=True)
        zi = zi[ri, ci]
    return {names[z]: zi == z for z in np.unique(zi)}, names


def _end_hours(masks: dict[str, np.ndarray], day: dt.date) -> dict[dt.datetime, np.ndarray]:
    """UTC end time of local-day `day` -> the cells that use it."""
    out: dict[dt.datetime, np.ndarray] = {}
    for zone, m in masks.items():
        end_local = dt.datetime.combine(day + dt.timedelta(days=1), dt.time(0), zoneinfo.ZoneInfo(zone))
        end = end_local.astimezone(dt.timezone.utc).replace(tzinfo=None)
        out[end] = out[end] | m if end in out else m
    return out


def files_needed(bbox, start: dt.date, end: dt.date) -> int:
    masks, _ = _zone_masks(bbox)
    return len({e for d in _days(start, end) for e in _end_hours(masks, d)})


def _days(start, end):
    return [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]


def _ensure_cached(unique, bbox, cache: Cache, key, workers: int, log) -> None:
    """Download (threads, a bounded chunk at a time) and decode (one at a time) every file that isn't cached yet."""
    todo = [e for e in unique if not cache.path("mrms", key(e)).exists()]
    log(f"MRMS: {len(unique)} 24-hour files ({len(unique) - len(todo)} already cached)")
    session = requests.Session()
    step = max(workers * 2, 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(todo), step):
            chunk = todo[i:i + step]
            for e, raw in zip(chunk, pool.map(lambda e: _download(e, session), chunk)):
                cache.get_or_compute("mrms", key(e), lambda: (lambda r: {"inches": r[0], "spikes": np.array([r[1]])})(_decode(raw, bbox)))
            log(f"MRMS: {min(i + step, len(todo))}/{len(todo)} files downloaded")


def period_total(bbox, start: dt.date, end: dt.date, how: str, cache_dir, threshold: tuple[str, float] | None = None,
                 workers: int = 6, log=print) -> tuple[Grid, dict]:
    """Local-calendar-day MRMS summary over [start, end] -> (Grid in inches, days or %, info).
    how: sum | max | count | pct (count/pct use threshold=("ge"|"le", inches) applied to each day's total)."""
    if how in ("count", "pct") and not threshold:
        raise ValueError("count/pct need a threshold")
    masks, _ = _zone_masks(bbox)
    days = _days(start, end)
    needs = {d: _end_hours(masks, d) for d in days}
    unique = sorted({e for v in needs.values() for e in v})
    cache = Cache(cache_dir)
    crop_key = [round(float(x), 4) for x in bbox]

    def key(e):
        return {"end": f"{e:%Y%m%d%H}", "bbox": crop_key, "v": 1, "spike": [SPIKE_ABS_IN, SPIKE_RATIO, SPIKE_WINDOW]}

    _ensure_cached(unique, bbox, cache, key, workers, log)
    last_use = {e: i for i, d in enumerate(days) for e in needs[d]}
    shape = template(bbox).data.shape
    acc = np.zeros(shape, "float32")
    seen = np.zeros(shape, "int32")           # days with data in each cell
    best = np.full(shape, np.nan, "float32")
    held: dict[dt.datetime, np.ndarray] = {}
    spikes = 0
    for e in unique:                          # spike counts for the note (tiny arrays; the big ones load per day below)
        with np.load(cache.path("mrms", key(e))) as z:
            spikes += int(z["spikes"][0])
    for i, d in enumerate(days):
        day = np.full(shape, np.nan, "float32")
        for e, m in needs[d].items():
            if e not in held:
                with np.load(cache.path("mrms", key(e))) as z:
                    held[e] = z["inches"]
            day = np.where(m, held[e], day)
        ok = np.isfinite(day)
        seen += ok
        if how == "sum":
            acc += np.nan_to_num(day)
        elif how == "max":
            best = np.fmax(best, day)
        else:
            op, thr = threshold
            with np.errstate(invalid="ignore"):
                acc += ok & ((day >= thr) if op in ("ge", "gt") else (day <= thr))
        for e in [e for e in held if last_use[e] == i]:
            del held[e]
    if how == "sum" and len(days) > 3:
        # some radar cells run 2-3x their neighbors on every wet day, so no single day looks wrong but the total does
        acc, hot = despike(acc, TOTAL_SPIKE_IN)
        spikes += hot
    if how == "max":
        out = best
    elif how == "pct":
        out = np.where(seen > 0, 100.0 * acc / np.maximum(seen, 1), np.nan)
    else:
        out = np.where(seen > 0, acc, np.nan)
    return template(bbox).with_data(out.astype("float32")), {"files": len(unique), "days": len(days), "spikes": spikes}


def resample_to(src: Grid, target: Grid) -> np.ndarray:
    """Bilinear resample of a coarser grid (e.g. ACIS 1/24 degree normals) onto `target`'s cells; voids stay voids."""
    from scipy.ndimage import map_coordinates
    h, w = target.data.shape
    lat = target.north - (np.arange(h) + 0.5) * target.dy
    lon = target.west + (np.arange(w) + 0.5) * target.dx
    rows = (src.north - lat) / src.dy - 0.5
    cols = (lon - src.west) / src.dx - 0.5
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    ok = np.isfinite(src.data)
    val = map_coordinates(np.where(ok, src.data, 0.0).astype("float64"), [rr, cc], order=1, mode="nearest")
    wgt = map_coordinates(ok.astype("float64"), [rr, cc], order=1, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wgt > 0.5, val / wgt, np.nan).astype("float32")
