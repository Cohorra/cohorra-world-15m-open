"""Deterministic NYSE session clock (2026-2028) and UTC cyclical time covariates."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

NY_TZ = ZoneInfo("America/New_York")

NYSE_HOLIDAYS: frozenset[str] = frozenset({
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
    # 2028
    "2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19",
    "2028-07-04", "2028-09-04", "2028-11-23", "2028-12-25",
})

NYSE_HALF_DAYS: frozenset[str] = frozenset({
    "2026-11-27", "2026-12-24",
    "2027-11-26",
    "2028-07-03", "2028-11-24",
})


def compute_session_clock(ts_ns_arr: np.ndarray) -> np.ndarray:
    """Compute exact deterministic [T, 6] session covariates.

    Columns:
      0: is_us_cash  (1.0 during NYSE regular cash hours 09:30-16:00 ET, or 09:30-13:00 ET on half-days)
      1: is_weekend  (1.0 on Saturday/Sunday in America/New_York)
      2: tod_sin     (UTC time-of-day sine)
      3: tod_cos     (UTC time-of-day cosine)
      4: dow_sin     (America/New_York day-of-week sine)
      5: dow_cos     (America/New_York day-of-week cosine)
    """
    ts_sec = np.asarray(ts_ns_arr, dtype=np.int64) // 1_000_000_000
    n_steps = len(ts_sec)
    sec_of_day = (ts_sec % 86400).astype(np.float64)
    is_weekend = np.zeros(n_steps, dtype=np.float32)
    is_us_cash = np.zeros(n_steps, dtype=np.float32)
    dow_ny = np.zeros(n_steps, dtype=np.float64)

    for ti in range(n_steps):
        dt_ny = datetime.fromtimestamp(int(ts_sec[ti]), tz=NY_TZ)
        wd = dt_ny.weekday()
        dow_ny[ti] = float(wd)
        if wd >= 5:
            is_weekend[ti] = 1.0
        else:
            d_iso = dt_ny.strftime("%Y-%m-%d")
            if d_iso not in NYSE_HOLIDAYS:
                mins = dt_ny.hour * 60 + dt_ny.minute
                close_m = 13 * 60 if d_iso in NYSE_HALF_DAYS else 16 * 60
                if 9 * 60 + 30 <= mins < close_m:
                    is_us_cash[ti] = 1.0

    tod_sin = np.sin(2.0 * np.pi * sec_of_day / 86400.0).astype(np.float32)
    tod_cos = np.cos(2.0 * np.pi * sec_of_day / 86400.0).astype(np.float32)
    dow_sin = np.sin(2.0 * np.pi * dow_ny / 7.0).astype(np.float32)
    dow_cos = np.cos(2.0 * np.pi * dow_ny / 7.0).astype(np.float32)
    return np.stack([is_us_cash, is_weekend, tod_sin, tod_cos, dow_sin, dow_cos], axis=-1).astype(np.float32)
