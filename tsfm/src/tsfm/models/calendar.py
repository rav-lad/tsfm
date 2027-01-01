"""Universal calendar, period-duration, and weekend features for TSFM V8.1.

Produces ``CALENDAR_DIM = 14`` bounded continuous cyclic features per timestep in ``[-1, 1]``
with strict **sub-Nyquist masking** (higher-frequency phases that are aliased or constant at
the series' sampling interval are zeroed out!) and **zero frequency fingerprinting**:
    0..1   sin/cos(2pi * minute / 60)                     [0 if dt >= 1h]
    2..3   sin/cos(2pi * hour / 24)                       [0 if dt >= 1d]
    4..5   sin/cos(2pi * day_of_week / 7)                 [0 if dt >= 7d]
    6..7   sin/cos(2pi * (day_of_month - 1) / dim)        [0 if dt >= 27d]
    8..9   sin/cos(2pi * day_of_year / 365.25)            [0 if dt >= 360d]
    10..11 sin/cos(2pi * (month - 1) / 12)                [0 if dt >= 360d]
    12     (days_in_month / 30.4375) - 1.0                [ONLY for monthly 27..32d, 0 otherwise!]
    13     is_weekend (1.0 Sat/Sun else 0.0)              [0 if dt >= 7d]

Placeholder dates before ``MIN_REAL_YEAR = 1800`` (e.g. M4's synthetic ``1750-01-01``) are
detected and return ``None`` so anonymized series are never fed fake calendar phases.

Implemented in vectorized NumPy using Howard Hinnant's exact civil-from-days calendar
algorithm (exact Gregorian leap years, ~100x faster than pandas Timestamp loops inside
DataLoader workers).
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

CALENDAR_DIM = 14
MIN_REAL_YEAR = 1800
MIN_REAL_EPOCH_S = -5_364_662_400.0  # 1800-01-01T00:00:00Z
MIN_CALENDAR_DT_S = 60.0  # Skip calendar injection on sub-minute telemetry (e.g. 10S bizitobs/BOOM)

_DAYS_IN_MONTH_COMMON = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int32)
_CUM_DAYS_COMMON = np.array([0, 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], dtype=np.int32)


def _civil_from_days(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Gregorian (year, month[1..12], day[1..31]) from days since 1970-01-01."""
    z = z.astype(np.int64) + 719468
    era = np.where(z >= 0, z, z - 146096) // 146097
    doe = z - era * 146097  # [0, 146096]
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365  # [0, 399]
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)  # [0, 365]
    mp = (5 * doy + 2) // 153  # [0, 11]
    d = doy - (153 * mp + 2) // 5 + 1  # [1, 31]
    m = np.where(mp < 10, mp + 3, mp - 9)  # [1, 12]
    y = y + (m <= 2).astype(np.int64)
    return y, m, d


def _is_leap(year: np.ndarray) -> np.ndarray:
    return ((year % 4 == 0) & (year % 100 != 0)) | (year % 400 == 0)


def calendar_features_from_epoch_s(
    epoch_s: np.ndarray,
    freq_seconds: float,
    days_in_period: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized [T] UNIX seconds -> [T, 14] float32 sub-Nyquist-clean calendar features."""
    ts = np.asarray(epoch_s, dtype=np.float64)
    T = ts.shape[0]
    if T == 0:
        return np.zeros((0, CALENDAR_DIM), dtype=np.float32)

    dt_s = max(float(freq_seconds), 1.0)
    if dt_s < MIN_CALENDAR_DT_S or dt_s >= 360.0 * 86400.0:
        return np.zeros((T, CALENDAR_DIM), dtype=np.float32)
    dt_days = dt_s / 86400.0
    is_monthly = 27.0 <= dt_days <= 32.0

    days = np.floor(ts / 86400.0).astype(np.int64)
    sec_of_day = ts - days * 86400.0
    hour = sec_of_day / 3600.0
    minute = (sec_of_day % 3600.0) / 60.0
    dow = ((days + 3) % 7).astype(np.float64)  # 1970-01-01 was Thursday (3); Mon=0..Sun=6

    year, month, day = _civil_from_days(days)
    leap = _is_leap(year)
    dim = _DAYS_IN_MONTH_COMMON[month].astype(np.float64) + ((month == 2) & leap).astype(np.float64)
    doy = _CUM_DAYS_COMMON[month].astype(np.float64) + (day - 1).astype(np.float64) + ((month > 2) & leap).astype(np.float64)

    two_pi = 2.0 * math.pi
    out = np.zeros((T, CALENDAR_DIM), dtype=np.float32)
    if dt_s < 3600.0:
        out[:, 0] = np.sin(two_pi * minute / 60.0)
        out[:, 1] = np.cos(two_pi * minute / 60.0)
    if dt_s < 86400.0:
        out[:, 2] = np.sin(two_pi * hour / 24.0)
        out[:, 3] = np.cos(two_pi * hour / 24.0)
    if dt_days < 6.5:
        out[:, 4] = np.sin(two_pi * dow / 7.0)
        out[:, 5] = np.cos(two_pi * dow / 7.0)
        out[:, 13] = (dow >= 5.0).astype(np.float32)
    if dt_days < 27.0:
        out[:, 6] = np.sin(two_pi * (day - 1.0) / np.maximum(dim, 28.0))
        out[:, 7] = np.cos(two_pi * (day - 1.0) / np.maximum(dim, 28.0))
    if dt_days < 360.0:
        out[:, 8] = np.sin(two_pi * doy / 365.25)
        out[:, 9] = np.cos(two_pi * doy / 365.25)
        out[:, 10] = np.sin(two_pi * (month - 1.0) / 12.0)
        out[:, 11] = np.cos(two_pi * (month - 1.0) / 12.0)
    if is_monthly:
        dip = np.asarray(days_in_period, dtype=np.float64) if days_in_period is not None else dim
        out[:, 12] = np.clip(dip / 30.4375 - 1.0, -0.15, 0.15)
    return out


def calendar_features_monthly_steps(
    start_epoch_s: float,
    start_idx: int,
    length: int,
    stride: int = 1,
) -> np.ndarray:
    """Exact Gregorian monthly calendar features without 30.4375-day floating-point drift."""
    if length <= 0:
        return np.zeros((0, CALENDAR_DIM), dtype=np.float32)
    d0 = np.array([int(math.floor(start_epoch_s / 86400.0))], dtype=np.int64)
    y0, m0, _ = _civil_from_days(d0)
    total_m = (int(y0[0]) * 12 + (int(m0[0]) - 1)) + start_idx + np.arange(length, dtype=np.int64) * int(stride)
    year = total_m // 12
    month = (total_m % 12) + 1
    leap = _is_leap(year)
    dim = _DAYS_IN_MONTH_COMMON[month].astype(np.float64) + ((month == 2) & leap).astype(np.float64)
    doy = _CUM_DAYS_COMMON[month].astype(np.float64) + ((month > 2) & leap).astype(np.float64)

    two_pi = 2.0 * math.pi
    out = np.zeros((length, CALENDAR_DIM), dtype=np.float32)
    out[:, 8] = np.sin(two_pi * doy / 365.25)
    out[:, 9] = np.cos(two_pi * doy / 365.25)
    out[:, 10] = np.sin(two_pi * (month - 1.0) / 12.0)
    out[:, 11] = np.cos(two_pi * (month - 1.0) / 12.0)
    if stride == 1:
        out[:, 12] = np.clip(dim / 30.4375 - 1.0, -0.15, 0.15)
    return out


_FIXED_UNIT_SECONDS = {
    "s": 1.0,
    "sec": 1.0,
    "t": 60.0,
    "min": 60.0,
    "h": 3600.0,
    "d": 86400.0,
    "b": 86400.0,
    "w": 7.0 * 86400.0,
}


def approx_freq_seconds(freq: str) -> tuple[int, str, float]:
    """Parse frequency string -> (mult, canonical_base, approx_seconds)."""
    raw = str(freq or "H").strip()
    m = re.fullmatch(r"(\d*)([A-Za-z]+)(-.*)?", raw)
    if m is None:
        return 1, "H", 3600.0
    n = int(m.group(1) or 1)
    unit = m.group(2)
    if unit in ("MS", "ME", "M"):
        return n, "M", n * 30.4375 * 86400.0
    if unit in ("QS", "QE", "Q"):
        return n, "Q", n * 91.3125 * 86400.0
    if unit in ("AS", "AE", "YS", "YE", "A", "Y"):
        return n, "A", n * 365.25 * 86400.0
    low = unit.lower()
    if low in _FIXED_UNIT_SECONDS:
        base = "T" if low in ("t", "min") else low[0].upper()
        return n, base, n * _FIXED_UNIT_SECONDS[low]
    if len(low) >= 2 and low[-1] in ("s", "e") and low[:-1] in _FIXED_UNIT_SECONDS:
        b = low[:-1]
        base = "T" if b in ("t", "min") else b[0].upper()
        return n, base, n * _FIXED_UNIT_SECONDS[b]
    return n, "H", 3600.0


def calendar_features_from_start_freq(
    start: Any,
    freq: str,
    length: int,
    min_dt_seconds: float = MIN_CALENDAR_DT_S,
) -> np.ndarray | None:
    """Compute exact [length, 14] calendar features from ``(start_timestamp, freq)``.

    Returns ``None`` for anonymized placeholder timestamps (``year < 1800``, e.g. M4 ``1750-01-01``),
    sub-minute telemetry (``dt < min_dt_seconds``), or annual frequencies.
    """
    if length <= 0:
        return np.zeros((0, CALENDAR_DIM), dtype=np.float32)
    import pandas as pd

    n, base, dt_s = approx_freq_seconds(freq)
    if dt_s < float(min_dt_seconds) or dt_s >= 360.0 * 86400.0:
        return None
    t0 = pd.Timestamp(start)
    if t0.tzinfo is not None:
        t0 = t0.tz_convert("UTC").tz_localize(None)
    if t0.year < MIN_REAL_YEAR:
        return None
    if base in ("S", "T", "H", "D", "W"):
        start_s = float(t0.value) / 1e9
        epoch_s = start_s + np.arange(length, dtype=np.float64) * dt_s
        return calendar_features_from_epoch_s(epoch_s, dt_s)

    if base == "M" and n == 1:
        return calendar_features_monthly_steps(float(t0.value) / 1e9, 0, length, stride=1)

    # Calendar-irregular frequencies (multi-M, Q, B): use pandas date_range for exact boundaries
    pd_freq = {"M": f"{n}MS", "Q": f"{n}QS", "A": f"{n}YS", "B": f"{n}B"}.get(base, f"{n}h")
    try:
        idx = pd.date_range(start=t0, periods=length + 1, freq=pd_freq)
        epoch_all = idx.asi8.astype(np.float64) / 1e9
        epoch_s = epoch_all[:-1]
        dip = np.maximum((epoch_all[1:] - epoch_all[:-1]) / 86400.0, 1.0)
        return calendar_features_from_epoch_s(epoch_s, dt_s, days_in_period=dip)
    except Exception:  # noqa: BLE001
        start_s = float(t0.value) / 1e9
        epoch_s = start_s + np.arange(length, dtype=np.float64) * dt_s
        return calendar_features_from_epoch_s(epoch_s, dt_s)


def synthetic_calendar_features(rng: np.random.Generator, length: int) -> np.ndarray:
    """Draw a plausible random calendar grid matching sequence length (for synthetic training)."""
    if length <= 128:
        dt_choices = (91.3125 * 86400.0, 30.4375 * 86400.0, 7.0 * 86400.0, 86400.0)
    elif length <= 1024:
        dt_choices = (30.4375 * 86400.0, 7.0 * 86400.0, 86400.0, 3600.0, 900.0)
    else:
        dt_choices = (86400.0, 3600.0, 1800.0, 900.0, 600.0, 300.0, 60.0, 10.0)
    dt_s = float(dt_choices[int(rng.integers(0, len(dt_choices)))])
    # Random start between 1995-01-01 and 2024-01-01
    start_s = float(rng.uniform(788_918_400.0, 1_704_067_200.0))
    if 27.0 * 86400.0 <= dt_s <= 32.0 * 86400.0:
        return calendar_features_monthly_steps(start_s, 0, length, stride=1)
    epoch_s = start_s + np.arange(length, dtype=np.float64) * dt_s
    return calendar_features_from_epoch_s(epoch_s, dt_s)
