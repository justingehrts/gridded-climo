"""MRMS (radar + gauge) precipitation source: grid alignment, local-day composition, despiking, rules. No network: files are faked."""
import datetime as dt

import numpy as np
import pytest

from gridded_climo import mrms
from gridded_climo.config import DEFAULT_BBOX, Settings
from gridded_climo.grid import Grid
from gridded_climo.query import Query, describe, metric_from_query, unsupported_reason
from gridded_climo.runner import run_query

BBOX = (-90.0, 38.0, -80.0, 40.0)        # Illinois (Central) to Ohio (Eastern)


def fake_files(monkeypatch, value=lambda end: end.hour / 10.0):
    """24-hour files whose every cell equals value(end time), so the zone that supplied a cell shows in its number."""
    monkeypatch.setattr(mrms, "_download", lambda end, session: end.isoformat().encode())

    def decode(raw, bbox):
        end = dt.datetime.fromisoformat(raw.decode())
        return np.full(mrms.template(bbox).data.shape, value(end), "float32"), 0
    monkeypatch.setattr(mrms, "_decode", decode)


def test_crop_matches_the_archive_grid():
    r0, r1, c0, c1 = mrms._crop((-88.0, 37.0, -74.75, 43.0))
    assert (r1 - r0, c1 - c0) == (600, 1325)
    g = mrms.template((-88.0, 37.0, -74.75, 43.0))
    assert (g.west, g.north, round(g.dx, 6)) == (pytest.approx(-88.0), pytest.approx(43.0), 0.01)
    with pytest.raises(ValueError):
        mrms._crop((10.0, 10.0, 11.0, 11.0))


def test_each_cell_uses_its_own_local_midnight():
    masks, _ = mrms._zone_masks(BBOX)
    ends = mrms._end_hours(masks, dt.date(2026, 8, 3))
    assert sorted(e.hour for e in ends) == [4, 5]                       # Eastern then Central daylight midnight
    assert {e.date() for e in ends} == {dt.date(2026, 8, 4)}
    assert sum(int(m.sum()) for m in ends.values()) == masks[next(iter(masks))].size          # every cell used exactly once
    winter = mrms._end_hours(masks, dt.date(2026, 1, 15))
    assert sorted(e.hour for e in winter) == [5, 6]


def test_total_uses_the_right_file_per_zone_and_counts_days(monkeypatch, tmp_path):
    fake_files(monkeypatch)
    g, info = mrms.period_total(BBOX, dt.date(2026, 8, 3), dt.date(2026, 8, 6), "sum", tmp_path, log=lambda *a: None)
    east, west = g.data[:, -5], g.data[:, 5]                              # Ohio side / Illinois side
    assert np.allclose(east, 4 * 0.4) and np.allclose(west, 4 * 0.5)
    assert info["files"] == 8 and info["days"] == 4
    mx, _ = mrms.period_total(BBOX, dt.date(2026, 8, 3), dt.date(2026, 8, 6), "max", tmp_path, log=lambda *a: None)
    assert np.allclose(mx.data[:, -5], 0.4) and np.allclose(mx.data[:, 5], 0.5)
    n, _ = mrms.period_total(BBOX, dt.date(2026, 8, 3), dt.date(2026, 8, 6), "count", tmp_path, ("ge", 0.45), log=lambda *a: None)
    assert np.all(n.data[:, -5] == 0) and np.all(n.data[:, 5] == 4)
    pct, _ = mrms.period_total(BBOX, dt.date(2026, 8, 3), dt.date(2026, 8, 6), "pct", tmp_path, ("ge", 0.45), log=lambda *a: None)
    assert np.all(pct.data[:, 5] == 100)


def test_cached_files_are_not_fetched_twice(monkeypatch, tmp_path):
    fake_files(monkeypatch)
    mrms.period_total(BBOX, dt.date(2026, 8, 3), dt.date(2026, 8, 4), "sum", tmp_path, log=lambda *a: None)
    monkeypatch.setattr(mrms, "_download", lambda *a: pytest.fail("downloaded again"))
    mrms.period_total(BBOX, dt.date(2026, 8, 3), dt.date(2026, 8, 4), "sum", tmp_path, log=lambda *a: None)


def test_a_lone_spike_is_replaced_but_a_wide_storm_is_kept():
    a = np.full((40, 40), 1.0, "float32")
    a[20, 20] = 30.0
    fixed, n = mrms.despike(a)
    assert n == 1 and fixed[20, 20] == pytest.approx(1.0)
    storm = np.full((40, 40), 8.0, "float32")
    storm[10:30, 10:30] = 12.0
    assert mrms.despike(storm)[1] == 0
    nan = a.copy(); nan[0, 0] = np.nan
    assert np.isnan(mrms.despike(nan)[0][0, 0])


def test_a_cell_that_runs_high_every_day_is_caught_in_the_total(monkeypatch, tmp_path):
    fake_files(monkeypatch, value=lambda end: 0.5)
    real = mrms._decode

    def decode(raw, bbox):
        a, n = real(raw, bbox)
        a[100, 100] = 1.6                                                  # over 3x its neighbors each day, yet only 1.1 in above them
        return a, n
    monkeypatch.setattr(mrms, "_decode", decode)
    g, info = mrms.period_total(BBOX, dt.date(2026, 8, 1), dt.date(2026, 8, 20), "sum", tmp_path, log=lambda *a: None)
    assert info["spikes"] >= 1 and g.data[100, 100] == pytest.approx(g.data[99, 99])


def test_resample_normals_onto_the_fine_grid():
    coarse = Grid(np.array([[1.0, 2.0], [3.0, np.nan]], "float32"), -90.0, 40.0, 0.5, 0.5)
    fine = Grid(np.zeros((100, 100), "float32"), -90.0, 40.0, 0.01, 0.01)
    out = mrms.resample_to(coarse, fine)
    assert out[0, 0] == pytest.approx(1.0, abs=0.05) and out[0, 99] == pytest.approx(2.0, abs=0.05)
    assert np.isnan(out[99, 99])                                          # the void stays void


# ------------------------------------------------------------------------------------------------------------------ rules
def mq(**kw):
    end = dt.date.today() - dt.timedelta(days=3)
    base = dict(when="range_specific", element="pcpn", reduce="sum", start=end - dt.timedelta(days=6), end=end, extra={"source": "mrms"})
    return Query(**{**base, **kw})


def test_rules():
    assert unsupported_reason(mq()) is None and unsupported_reason(mq(departure=True)) is None
    assert unsupported_reason(mq(reduce="count", op="ge", value=1.0)) is None
    assert "Choose a rainfall amount" in unsupported_reason(mq(reduce="count"))
    assert "totals only" in unsupported_reason(mq(departure=True, reduce="max"))
    assert "begins" in unsupported_reason(mq(start=dt.date(2019, 1, 1)))
    assert "yesterday" in unsupported_reason(mq(end=dt.date.today()))
    assert "92 days" in unsupported_reason(mq(start=dt.date.today() - dt.timedelta(days=200)))
    assert "specific dates" in unsupported_reason(mq(when="range_normal"))
    assert "lower 48" in unsupported_reason(mq(), bbox=(-170.0, 55.0, -150.0, 70.0))
    assert "too large" in unsupported_reason(mq(), bbox=(-105.0, 28.0, -85.0, 42.0))
    assert "daily normals" in unsupported_reason(mq(departure=True), bbox=(-98.0, 28.0, -96.0, 30.0))      # normals are pre-saved only


def test_metric_and_title():
    m = metric_from_query(mq())
    assert m.source == "mrms" and m.name.endswith("_mrms") and describe(mq()) == "Total Precipitation"
    assert metric_from_query(Query(when="range_specific", element="pcpn", reduce="sum", start=dt.date(2024, 6, 1),
                                   end=dt.date(2024, 6, 3))).source == "acis_grid1"


def test_run_query_total_and_departure(monkeypatch, tmp_path):
    fake_files(monkeypatch, value=lambda end: 0.5)
    st = Settings(bbox=DEFAULT_BBOX, cache_dir=tmp_path)
    r = run_query(mq(), st, log=lambda *a: None)
    assert "MRMS" in r.name and r.grid.data.shape == (600, 1325) and np.allclose(r.grid.data, 3.5) and "7 days" not in r.note
    d = run_query(mq(departure=True), st, log=lambda *a: None)
    assert "vs 1991-2020 normal" in d.name and np.nanmax(np.abs(d.grid.data)) < 3.5 + 1.0 and np.isfinite(d.grid.data).mean() > 0.9
    with pytest.raises(RuntimeError):
        run_query(mq(), st, allow_live=False)
