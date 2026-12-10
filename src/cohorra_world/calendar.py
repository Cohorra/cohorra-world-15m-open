"""Shared deterministic NYSE holiday, half-day, DST, cash-boundary, US Tier-1 macro, and HIP-3 earnings clock (2018-2028)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import numpy as np

NY_TZ = ZoneInfo("America/New_York")

NYSE_HOLIDAYS = frozenset({
    # 2018 (incl. Dec 5 George H.W. Bush National Day of Mourning)
    "2018-01-01", "2018-01-15", "2018-02-19", "2018-03-30", "2018-05-28",
    "2018-07-04", "2018-09-03", "2018-11-22", "2018-12-05", "2018-12-25",
    # 2019
    "2019-01-01", "2019-01-21", "2019-02-18", "2019-04-19", "2019-05-27",
    "2019-07-04", "2019-09-02", "2019-11-28", "2019-12-25",
    # 2020
    "2020-01-01", "2020-01-20", "2020-02-17", "2020-04-10", "2020-05-25",
    "2020-07-03", "2020-09-07", "2020-11-26", "2020-12-25",
    # 2021
    "2021-01-01", "2021-01-18", "2021-02-15", "2021-04-02", "2021-05-31",
    "2021-07-05", "2021-09-06", "2021-11-25", "2021-12-24",
    # 2022 (Juneteenth observed starting 2022)
    "2022-01-17", "2022-02-21", "2022-04-15", "2022-05-30", "2022-06-20",
    "2022-07-04", "2022-09-05", "2022-11-24", "2022-12-26",
    # 2023
    "2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07", "2023-05-29",
    "2023-06-19", "2023-07-04", "2023-09-04", "2023-11-23", "2023-12-25",
    # 2024
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27",
    "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25",
    # 2025 (incl. Jan 9 Jimmy Carter National Day of Mourning)
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18",
    "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27",
    "2025-12-25",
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

NYSE_HALF_DAYS = frozenset({
    # 2018
    "2018-07-03", "2018-11-23", "2018-12-24",
    # 2019
    "2019-07-03", "2019-11-29", "2019-12-24",
    # 2020
    "2020-11-27", "2020-12-24",
    # 2021
    "2021-11-26",
    # 2022
    "2022-11-25",
    # 2023
    "2023-07-03", "2023-11-24",
    # 2024
    "2024-07-03", "2024-11-29", "2024-12-24",
    # 2025
    "2025-07-03", "2025-11-28", "2025-12-24",
    # 2026
    "2026-11-27", "2026-12-24",
    # 2027
    "2027-11-26",
    # 2028
    "2028-07-03", "2028-11-24",
})

# Unscheduled emergency COVID FOMC cuts: NEVER known ex-ante, so excluded from deterministic
# forward calendar features by default (`exclude_unscheduled=True`).
US_MACRO_UNSCHEDULED_EVENTS_NY: frozenset[str] = frozenset({
    "2020-03-03 10:00",
    "2020-03-15 17:00",
})

# Deterministic public-domain SCHEDULED US Tier-1 macro release schedule (America/New_York: YYYY-MM-DD HH:MM).
# Verified against Federal Reserve FOMC, BLS NFP/CPI, and archived ForexFactory release_ts (2018-2027):
US_MACRO_EVENTS_NY: tuple[str, ...] = (
    # 2018
    "2018-01-05 08:30", "2018-01-12 08:30", "2018-01-31 14:00",
    "2018-02-02 08:30", "2018-02-14 08:30",
    "2018-03-09 08:30", "2018-03-13 08:30", "2018-03-21 14:00",
    "2018-04-06 08:30", "2018-04-11 08:30",
    "2018-05-02 14:00", "2018-05-04 08:30", "2018-05-10 08:30",
    "2018-06-01 08:30", "2018-06-12 08:30", "2018-06-13 14:00",
    "2018-07-06 08:30", "2018-07-12 08:30",
    "2018-08-01 14:00", "2018-08-03 08:30", "2018-08-10 08:30",
    "2018-09-07 08:30", "2018-09-13 08:30", "2018-09-26 14:00",
    "2018-10-05 08:30", "2018-10-11 08:30",
    "2018-11-02 08:30", "2018-11-08 14:00", "2018-11-14 08:30",
    "2018-12-07 08:30", "2018-12-12 08:30", "2018-12-19 14:00",
    # 2019
    "2019-01-04 08:30", "2019-01-11 08:30", "2019-01-30 14:00",
    "2019-02-01 08:30", "2019-02-13 08:30",
    "2019-03-08 08:30", "2019-03-12 08:30", "2019-03-20 14:00",
    "2019-04-05 08:30", "2019-04-10 08:30",
    "2019-05-01 14:00", "2019-05-03 08:30", "2019-05-10 08:30",
    "2019-06-07 08:30", "2019-06-12 08:30", "2019-06-19 14:00",
    "2019-07-05 08:30", "2019-07-11 08:30", "2019-07-31 14:00",
    "2019-08-02 08:30", "2019-08-13 08:30",
    "2019-09-06 08:30", "2019-09-12 08:30", "2019-09-18 14:00",
    "2019-10-04 08:30", "2019-10-10 08:30", "2019-10-30 14:00",
    "2019-11-01 08:30", "2019-11-13 08:30",
    "2019-12-06 08:30", "2019-12-11 08:30", "2019-12-11 14:00",
    # 2020 (scheduled only; unscheduled emergency COVID FOMC cuts Mar 3 & Mar 15 live in US_MACRO_UNSCHEDULED_EVENTS_NY)
    "2020-01-10 08:30", "2020-01-14 08:30", "2020-01-29 14:00",
    "2020-02-07 08:30", "2020-02-13 08:30",
    "2020-03-06 08:30", "2020-03-11 08:30",
    "2020-04-03 08:30", "2020-04-10 08:30", "2020-04-29 14:00",
    "2020-05-08 08:30", "2020-05-12 08:30",
    "2020-06-05 08:30", "2020-06-10 08:30", "2020-06-10 14:00",
    "2020-07-02 08:30", "2020-07-14 08:30", "2020-07-29 14:00",
    "2020-08-07 08:30", "2020-08-12 08:30",
    "2020-09-04 08:30", "2020-09-11 08:30", "2020-09-16 14:00",
    "2020-10-02 08:30", "2020-10-13 08:30",
    "2020-11-05 14:00", "2020-11-06 08:30", "2020-11-12 08:30",
    "2020-12-04 08:30", "2020-12-10 08:30", "2020-12-16 14:00",
    # 2021
    "2021-01-08 08:30", "2021-01-13 08:30", "2021-01-27 14:00",
    "2021-02-05 08:30", "2021-02-10 08:30",
    "2021-03-05 08:30", "2021-03-10 08:30", "2021-03-17 14:00",
    "2021-04-02 08:30", "2021-04-13 08:30", "2021-04-28 14:00",
    "2021-05-07 08:30", "2021-05-12 08:30",
    "2021-06-04 08:30", "2021-06-10 08:30", "2021-06-16 14:00",
    "2021-07-02 08:30", "2021-07-13 08:30", "2021-07-28 14:00",
    "2021-08-06 08:30", "2021-08-11 08:30",
    "2021-09-03 08:30", "2021-09-14 08:30", "2021-09-22 14:00",
    "2021-10-08 08:30", "2021-10-13 08:30",
    "2021-11-03 14:00", "2021-11-05 08:30", "2021-11-10 08:30",
    "2021-12-03 08:30", "2021-12-10 08:30", "2021-12-15 14:00",
    # 2022
    "2022-01-07 08:30", "2022-01-12 08:30", "2022-01-26 14:00",
    "2022-02-04 08:30", "2022-02-10 08:30",
    "2022-03-04 08:30", "2022-03-10 08:30", "2022-03-16 14:00",
    "2022-04-01 08:30", "2022-04-12 08:30",
    "2022-05-04 14:00", "2022-05-06 08:30", "2022-05-11 08:30",
    "2022-06-03 08:30", "2022-06-10 08:30", "2022-06-15 14:00",
    "2022-07-08 08:30", "2022-07-13 08:30", "2022-07-27 14:00",
    "2022-08-05 08:30", "2022-08-10 08:30",
    "2022-09-02 08:30", "2022-09-13 08:30", "2022-09-21 14:00",
    "2022-10-07 08:30", "2022-10-13 08:30",
    "2022-11-02 14:00", "2022-11-04 08:30", "2022-11-10 08:30",
    "2022-12-02 08:30", "2022-12-13 08:30", "2022-12-14 14:00",
    # 2023
    "2023-01-06 08:30", "2023-01-12 08:30",
    "2023-02-01 14:00", "2023-02-03 08:30", "2023-02-14 08:30",
    "2023-03-10 08:30", "2023-03-14 08:30", "2023-03-22 14:00",
    "2023-04-07 08:30", "2023-04-12 08:30",
    "2023-05-03 14:00", "2023-05-05 08:30", "2023-05-10 08:30",
    "2023-06-02 08:30", "2023-06-13 08:30", "2023-06-14 14:00",
    "2023-07-07 08:30", "2023-07-12 08:30", "2023-07-26 14:00",
    "2023-08-04 08:30", "2023-08-10 08:30",
    "2023-09-01 08:30", "2023-09-13 08:30", "2023-09-20 14:00",
    "2023-10-06 08:30", "2023-10-12 08:30",
    "2023-11-01 14:00", "2023-11-03 08:30", "2023-11-14 08:30",
    "2023-12-08 08:30", "2023-12-12 08:30", "2023-12-13 14:00",
    # 2024
    "2024-01-05 08:30", "2024-01-11 08:30", "2024-01-31 14:00",
    "2024-02-02 08:30", "2024-02-13 08:30",
    "2024-03-08 08:30", "2024-03-12 08:30", "2024-03-20 14:00",
    "2024-04-05 08:30", "2024-04-10 08:30",
    "2024-05-01 14:00", "2024-05-03 08:30", "2024-05-15 08:30",
    "2024-06-07 08:30", "2024-06-12 08:30", "2024-06-12 14:00",
    "2024-07-05 08:30", "2024-07-11 08:30", "2024-07-31 14:00",
    "2024-08-02 08:30", "2024-08-14 08:30",
    "2024-09-06 08:30", "2024-09-11 08:30", "2024-09-18 14:00",
    "2024-10-04 08:30", "2024-10-10 08:30",
    "2024-11-01 08:30", "2024-11-07 14:00", "2024-11-13 08:30",
    "2024-12-06 08:30", "2024-12-11 08:30", "2024-12-18 14:00",
    # 2025
    "2025-01-10 08:30", "2025-01-15 08:30", "2025-01-29 14:00",
    "2025-02-07 08:30", "2025-02-12 08:30",
    "2025-03-07 08:30", "2025-03-12 08:30", "2025-03-19 14:00",
    "2025-04-04 08:30", "2025-04-10 08:30",
    "2025-05-02 08:30", "2025-05-07 14:00", "2025-05-13 08:30",
    "2025-06-06 08:30", "2025-06-11 08:30", "2025-06-18 14:00",
    "2025-07-03 08:30", "2025-07-15 08:30", "2025-07-30 14:00",
    "2025-08-01 08:30", "2025-08-12 08:30",
    "2025-09-05 08:30", "2025-09-11 08:30", "2025-09-17 14:00",
    "2025-10-24 08:30", "2025-10-29 14:00",
    "2025-11-20 08:30",
    "2025-12-10 14:00", "2025-12-16 08:30",
    # 2026 FOMC (14:00 ET), NFP (08:30 ET), CPI (08:30 ET)
    "2026-01-09 08:30", "2026-01-13 08:30", "2026-01-28 14:00",
    "2026-02-11 08:30", "2026-02-13 08:30",
    "2026-03-06 08:30", "2026-03-11 08:30", "2026-03-18 14:00",
    "2026-04-03 08:30", "2026-04-10 08:30", "2026-04-29 14:00",
    "2026-05-08 08:30", "2026-05-13 08:30",
    "2026-06-05 08:30", "2026-06-10 08:30", "2026-06-17 14:00",
    "2026-07-02 08:30", "2026-07-14 08:30", "2026-07-29 14:00",
    "2026-08-07 08:30", "2026-08-12 08:30",
    "2026-09-04 08:30", "2026-09-11 08:30", "2026-09-16 14:00",
    "2026-10-02 08:30", "2026-10-13 08:30", "2026-10-28 14:00",
    "2026-11-06 08:30", "2026-11-12 08:30",
    "2026-12-04 08:30", "2026-12-09 14:00", "2026-12-10 08:30",
    # 2027 FOMC (14:00 ET, revised official schedule), NFP (08:30 ET), CPI (08:30 ET)
    "2027-01-08 08:30", "2027-01-13 08:30", "2027-01-27 14:00",
    "2027-02-05 08:30", "2027-02-11 08:30",
    "2027-03-05 08:30", "2027-03-10 08:30", "2027-03-17 14:00",
    "2027-04-02 08:30", "2027-04-13 08:30", "2027-04-28 14:00",
    "2027-05-07 08:30", "2027-05-12 08:30",
    "2027-06-04 08:30", "2027-06-09 14:00", "2027-06-10 08:30",
    "2027-07-02 08:30", "2027-07-14 08:30", "2027-07-28 14:00",
    "2027-08-06 08:30", "2027-08-11 08:30",
    "2027-09-03 08:30", "2027-09-14 08:30", "2027-09-15 14:00",
    "2027-10-08 08:30", "2027-10-14 08:30",
    "2027-11-05 08:30", "2027-11-10 08:30", "2027-11-17 14:00",
    "2027-12-03 08:30", "2027-12-10 08:30",
)

# Standard pre-announced earnings session anchors (America/New_York):
# ALWAYS use canonical session anchors (BMO = 07:30 ET, AMC = 16:15 ET) — NEVER actual SEC filing minute!
EARNINGS_SESSION_TIME_NY: dict[str, tuple[int, int]] = {
    "BMO": (7, 30),
    "AMC": (16, 15),
}

# Public-domain SEC EDGAR / corporate IR quarterly earnings release calendar (2020-2027)
# covering all 19 US public equities in the HIP-3 universe.
# Format: symbol -> ((YYYY-MM-DD, "BMO" | "AMC"), ...)
HIP3_EARNINGS_EVENTS_NY: dict[str, tuple[tuple[str, str], ...]] = {
    "NVDA": (
        ("2020-02-13", "AMC"), ("2020-05-21", "AMC"), ("2020-08-19", "AMC"), ("2020-11-18", "AMC"),
        ("2021-02-24", "AMC"), ("2021-05-26", "AMC"), ("2021-08-18", "AMC"), ("2021-11-17", "AMC"),
        ("2022-02-16", "AMC"), ("2022-05-25", "AMC"), ("2022-08-24", "AMC"), ("2022-11-16", "AMC"),
        ("2023-02-22", "AMC"), ("2023-05-24", "AMC"), ("2023-08-23", "AMC"), ("2023-11-21", "AMC"),
        ("2024-02-21", "AMC"), ("2024-05-22", "AMC"), ("2024-08-28", "AMC"), ("2024-11-20", "AMC"),
        ("2025-02-26", "AMC"), ("2025-05-28", "AMC"), ("2025-08-27", "AMC"), ("2025-11-19", "AMC"),
        ("2026-02-25", "AMC"), ("2026-05-20", "AMC"), ("2026-08-26", "AMC"), ("2026-11-18", "AMC"),
        ("2027-02-24", "AMC"), ("2027-05-26", "AMC"), ("2027-08-25", "AMC"), ("2027-11-17", "AMC"),
    ),
    "GOOGL": (
        ("2020-02-03", "AMC"), ("2020-04-28", "AMC"), ("2020-07-30", "AMC"), ("2020-10-29", "AMC"),
        ("2021-02-02", "AMC"), ("2021-04-27", "AMC"), ("2021-07-27", "AMC"), ("2021-10-26", "AMC"),
        ("2022-02-01", "AMC"), ("2022-04-26", "AMC"), ("2022-07-26", "AMC"), ("2022-10-25", "AMC"),
        ("2023-02-02", "AMC"), ("2023-04-25", "AMC"), ("2023-07-25", "AMC"), ("2023-10-24", "AMC"),
        ("2024-01-30", "AMC"), ("2024-04-25", "AMC"), ("2024-07-23", "AMC"), ("2024-10-29", "AMC"),
        ("2025-02-04", "AMC"), ("2025-04-24", "AMC"), ("2025-07-23", "AMC"), ("2025-10-29", "AMC"),
        ("2026-02-04", "AMC"), ("2026-04-28", "AMC"), ("2026-07-28", "AMC"), ("2026-10-27", "AMC"),
        ("2027-02-02", "AMC"), ("2027-04-27", "AMC"), ("2027-07-27", "AMC"), ("2027-10-26", "AMC"),
    ),
    "AAPL": (
        ("2020-01-28", "AMC"), ("2020-04-30", "AMC"), ("2020-07-30", "AMC"), ("2020-10-29", "AMC"),
        ("2021-01-27", "AMC"), ("2021-04-28", "AMC"), ("2021-07-27", "AMC"), ("2021-10-28", "AMC"),
        ("2022-01-27", "AMC"), ("2022-04-28", "AMC"), ("2022-07-28", "AMC"), ("2022-10-27", "AMC"),
        ("2023-02-02", "AMC"), ("2023-05-04", "AMC"), ("2023-08-03", "AMC"), ("2023-11-02", "AMC"),
        ("2024-02-01", "AMC"), ("2024-05-02", "AMC"), ("2024-08-01", "AMC"), ("2024-10-31", "AMC"),
        ("2025-01-30", "AMC"), ("2025-05-01", "AMC"), ("2025-07-31", "AMC"), ("2025-10-30", "AMC"),
        ("2026-01-29", "AMC"), ("2026-04-30", "AMC"), ("2026-07-30", "AMC"), ("2026-10-29", "AMC"),
        ("2027-01-28", "AMC"), ("2027-04-29", "AMC"), ("2027-07-29", "AMC"), ("2027-10-28", "AMC"),
    ),
    "TSLA": (
        ("2020-01-29", "AMC"), ("2020-04-29", "AMC"), ("2020-07-22", "AMC"), ("2020-10-21", "AMC"),
        ("2021-01-27", "AMC"), ("2021-04-26", "AMC"), ("2021-07-26", "AMC"), ("2021-10-20", "AMC"),
        ("2022-01-26", "AMC"), ("2022-04-20", "AMC"), ("2022-07-20", "AMC"), ("2022-10-19", "AMC"),
        ("2023-01-25", "AMC"), ("2023-04-19", "AMC"), ("2023-07-19", "AMC"), ("2023-10-18", "AMC"),
        ("2024-01-24", "AMC"), ("2024-04-23", "AMC"), ("2024-07-23", "AMC"), ("2024-10-23", "AMC"),
        ("2025-01-29", "AMC"), ("2025-04-22", "AMC"), ("2025-07-23", "AMC"), ("2025-10-22", "AMC"),
        ("2026-01-28", "AMC"), ("2026-04-22", "AMC"), ("2026-07-22", "AMC"), ("2026-10-21", "AMC"),
        ("2027-01-27", "AMC"), ("2027-04-21", "AMC"), ("2027-07-21", "AMC"), ("2027-10-20", "AMC"),
    ),
    "META": (
        ("2020-01-29", "AMC"), ("2020-04-29", "AMC"), ("2020-07-30", "AMC"), ("2020-10-29", "AMC"),
        ("2021-01-27", "AMC"), ("2021-04-28", "AMC"), ("2021-07-28", "AMC"), ("2021-10-25", "AMC"),
        ("2022-02-02", "AMC"), ("2022-04-27", "AMC"), ("2022-07-27", "AMC"), ("2022-10-26", "AMC"),
        ("2023-02-01", "AMC"), ("2023-04-26", "AMC"), ("2023-07-26", "AMC"), ("2023-10-25", "AMC"),
        ("2024-02-01", "AMC"), ("2024-04-24", "AMC"), ("2024-07-31", "AMC"), ("2024-10-30", "AMC"),
        ("2025-01-29", "AMC"), ("2025-04-30", "AMC"), ("2025-07-30", "AMC"), ("2025-10-29", "AMC"),
        ("2026-01-28", "AMC"), ("2026-04-29", "AMC"), ("2026-07-29", "AMC"), ("2026-10-28", "AMC"),
        ("2027-01-27", "AMC"), ("2027-04-28", "AMC"), ("2027-07-28", "AMC"), ("2027-10-27", "AMC"),
    ),
    "MSFT": (
        ("2020-01-29", "AMC"), ("2020-04-29", "AMC"), ("2020-07-22", "AMC"), ("2020-10-27", "AMC"),
        ("2021-01-26", "AMC"), ("2021-04-27", "AMC"), ("2021-07-27", "AMC"), ("2021-10-26", "AMC"),
        ("2022-01-25", "AMC"), ("2022-04-26", "AMC"), ("2022-07-26", "AMC"), ("2022-10-25", "AMC"),
        ("2023-01-24", "AMC"), ("2023-04-25", "AMC"), ("2023-07-25", "AMC"), ("2023-10-24", "AMC"),
        ("2024-01-30", "AMC"), ("2024-04-25", "AMC"), ("2024-07-30", "AMC"), ("2024-10-30", "AMC"),
        ("2025-01-29", "AMC"), ("2025-04-30", "AMC"), ("2025-07-30", "AMC"), ("2025-10-29", "AMC"),
        ("2026-01-28", "AMC"), ("2026-04-29", "AMC"), ("2026-07-29", "AMC"), ("2026-10-28", "AMC"),
        ("2027-01-27", "AMC"), ("2027-04-28", "AMC"), ("2027-07-28", "AMC"), ("2027-10-27", "AMC"),
    ),
    "AMZN": (
        ("2020-01-30", "AMC"), ("2020-04-30", "AMC"), ("2020-07-30", "AMC"), ("2020-10-29", "AMC"),
        ("2021-02-02", "AMC"), ("2021-04-29", "AMC"), ("2021-07-29", "AMC"), ("2021-10-28", "AMC"),
        ("2022-02-03", "AMC"), ("2022-04-28", "AMC"), ("2022-07-28", "AMC"), ("2022-10-27", "AMC"),
        ("2023-02-02", "AMC"), ("2023-04-27", "AMC"), ("2023-08-03", "AMC"), ("2023-10-26", "AMC"),
        ("2024-02-01", "AMC"), ("2024-04-30", "AMC"), ("2024-08-01", "AMC"), ("2024-10-31", "AMC"),
        ("2025-02-06", "AMC"), ("2025-05-01", "AMC"), ("2025-07-31", "AMC"), ("2025-10-30", "AMC"),
        ("2026-02-05", "AMC"), ("2026-04-30", "AMC"), ("2026-07-30", "AMC"), ("2026-10-29", "AMC"),
        ("2027-02-04", "AMC"), ("2027-04-29", "AMC"), ("2027-07-29", "AMC"), ("2027-10-28", "AMC"),
    ),
    "AVGO": (
        ("2020-03-12", "AMC"), ("2020-06-04", "AMC"), ("2020-09-03", "AMC"), ("2020-12-10", "AMC"),
        ("2021-03-04", "AMC"), ("2021-06-03", "AMC"), ("2021-09-02", "AMC"), ("2021-12-09", "AMC"),
        ("2022-03-03", "AMC"), ("2022-06-02", "AMC"), ("2022-09-01", "AMC"), ("2022-12-08", "AMC"),
        ("2023-03-02", "AMC"), ("2023-06-01", "AMC"), ("2023-08-31", "AMC"), ("2023-12-07", "AMC"),
        ("2024-03-07", "AMC"), ("2024-06-12", "AMC"), ("2024-09-05", "AMC"), ("2024-12-12", "AMC"),
        ("2025-03-06", "AMC"), ("2025-06-05", "AMC"), ("2025-09-04", "AMC"), ("2025-12-11", "AMC"),
        ("2026-03-05", "AMC"), ("2026-06-04", "AMC"), ("2026-09-03", "AMC"), ("2026-12-10", "AMC"),
        ("2027-03-04", "AMC"), ("2027-06-03", "AMC"), ("2027-09-02", "AMC"), ("2027-12-09", "AMC"),
    ),
    "JPM": (
        ("2020-01-14", "BMO"), ("2020-04-14", "BMO"), ("2020-07-14", "BMO"), ("2020-10-13", "BMO"),
        ("2021-01-15", "BMO"), ("2021-04-14", "BMO"), ("2021-07-13", "BMO"), ("2021-10-13", "BMO"),
        ("2022-01-14", "BMO"), ("2022-04-13", "BMO"), ("2022-07-14", "BMO"), ("2022-10-14", "BMO"),
        ("2023-01-13", "BMO"), ("2023-04-14", "BMO"), ("2023-07-14", "BMO"), ("2023-10-13", "BMO"),
        ("2024-01-12", "BMO"), ("2024-04-12", "BMO"), ("2024-07-12", "BMO"), ("2024-10-11", "BMO"),
        ("2025-01-15", "BMO"), ("2025-04-11", "BMO"), ("2025-07-15", "BMO"), ("2025-10-14", "BMO"),
        ("2026-01-13", "BMO"), ("2026-04-14", "BMO"), ("2026-07-14", "BMO"), ("2026-10-13", "BMO"),
        ("2027-01-15", "BMO"), ("2027-04-14", "BMO"), ("2027-07-14", "BMO"), ("2027-10-13", "BMO"),
    ),
    "XOM": (
        ("2020-01-31", "BMO"), ("2020-05-01", "BMO"), ("2020-07-31", "BMO"), ("2020-10-30", "BMO"),
        ("2021-02-02", "BMO"), ("2021-04-30", "BMO"), ("2021-07-30", "BMO"), ("2021-10-29", "BMO"),
        ("2022-02-01", "BMO"), ("2022-04-29", "BMO"), ("2022-07-29", "BMO"), ("2022-10-28", "BMO"),
        ("2023-01-31", "BMO"), ("2023-04-28", "BMO"), ("2023-07-28", "BMO"), ("2023-10-27", "BMO"),
        ("2024-02-02", "BMO"), ("2024-04-26", "BMO"), ("2024-08-02", "BMO"), ("2024-11-01", "BMO"),
        ("2025-01-31", "BMO"), ("2025-05-02", "BMO"), ("2025-08-01", "BMO"), ("2025-10-31", "BMO"),
        ("2026-01-30", "BMO"), ("2026-05-01", "BMO"), ("2026-07-31", "BMO"), ("2026-10-30", "BMO"),
        ("2027-01-29", "BMO"), ("2027-04-30", "BMO"), ("2027-07-30", "BMO"), ("2027-10-29", "BMO"),
    ),
    "LLY": (
        ("2020-01-30", "BMO"), ("2020-04-23", "BMO"), ("2020-07-30", "BMO"), ("2020-10-27", "BMO"),
        ("2021-01-29", "BMO"), ("2021-04-27", "BMO"), ("2021-08-03", "BMO"), ("2021-10-26", "BMO"),
        ("2022-02-03", "BMO"), ("2022-04-28", "BMO"), ("2022-08-04", "BMO"), ("2022-11-01", "BMO"),
        ("2023-02-02", "BMO"), ("2023-04-27", "BMO"), ("2023-08-08", "BMO"), ("2023-11-02", "BMO"),
        ("2024-02-06", "BMO"), ("2024-04-30", "BMO"), ("2024-08-08", "BMO"), ("2024-10-30", "BMO"),
        ("2025-02-06", "BMO"), ("2025-05-01", "BMO"), ("2025-08-07", "BMO"), ("2025-10-30", "BMO"),
        ("2026-02-05", "BMO"), ("2026-04-30", "BMO"), ("2026-08-06", "BMO"), ("2026-10-29", "BMO"),
        ("2027-02-04", "BMO"), ("2027-04-29", "BMO"), ("2027-08-05", "BMO"), ("2027-10-28", "BMO"),
    ),
    "WMT": (
        ("2020-02-18", "BMO"), ("2020-05-19", "BMO"), ("2020-08-18", "BMO"), ("2020-11-17", "BMO"),
        ("2021-02-18", "BMO"), ("2021-05-18", "BMO"), ("2021-08-17", "BMO"), ("2021-11-16", "BMO"),
        ("2022-02-17", "BMO"), ("2022-05-17", "BMO"), ("2022-08-16", "BMO"), ("2022-11-15", "BMO"),
        ("2023-02-21", "BMO"), ("2023-05-18", "BMO"), ("2023-08-17", "BMO"), ("2023-11-16", "BMO"),
        ("2024-02-20", "BMO"), ("2024-05-16", "BMO"), ("2024-08-15", "BMO"), ("2024-11-19", "BMO"),
        ("2025-02-20", "BMO"), ("2025-05-15", "BMO"), ("2025-08-21", "BMO"), ("2025-11-20", "BMO"),
        ("2026-02-19", "BMO"), ("2026-05-14", "BMO"), ("2026-08-20", "BMO"), ("2026-11-19", "BMO"),
        ("2027-02-18", "BMO"), ("2027-05-20", "BMO"), ("2027-08-19", "BMO"), ("2027-11-18", "BMO"),
    ),
    "V": (
        ("2020-01-30", "AMC"), ("2020-04-30", "AMC"), ("2020-07-28", "AMC"), ("2020-10-28", "AMC"),
        ("2021-01-28", "AMC"), ("2021-04-27", "AMC"), ("2021-07-27", "AMC"), ("2021-10-26", "AMC"),
        ("2022-01-27", "AMC"), ("2022-04-26", "AMC"), ("2022-07-26", "AMC"), ("2022-10-25", "AMC"),
        ("2023-01-26", "AMC"), ("2023-04-25", "AMC"), ("2023-07-25", "AMC"), ("2023-10-24", "AMC"),
        ("2024-01-25", "AMC"), ("2024-04-23", "AMC"), ("2024-07-23", "AMC"), ("2024-10-29", "AMC"),
        ("2025-01-30", "AMC"), ("2025-04-29", "AMC"), ("2025-07-29", "AMC"), ("2025-10-28", "AMC"),
        ("2026-01-29", "AMC"), ("2026-04-28", "AMC"), ("2026-07-28", "AMC"), ("2026-10-27", "AMC"),
        ("2027-01-28", "AMC"), ("2027-04-27", "AMC"), ("2027-07-27", "AMC"), ("2027-10-26", "AMC"),
    ),
    "MU": (
        ("2020-03-25", "AMC"), ("2020-06-29", "AMC"), ("2020-09-29", "AMC"), ("2020-12-22", "AMC"),
        ("2021-03-31", "AMC"), ("2021-06-30", "AMC"), ("2021-09-28", "AMC"), ("2021-12-20", "AMC"),
        ("2022-03-29", "AMC"), ("2022-06-30", "AMC"), ("2022-09-29", "AMC"), ("2022-12-21", "AMC"),
        ("2023-03-28", "AMC"), ("2023-06-28", "AMC"), ("2023-09-27", "AMC"), ("2023-12-20", "AMC"),
        ("2024-03-20", "AMC"), ("2024-06-26", "AMC"), ("2024-09-25", "AMC"), ("2024-12-18", "AMC"),
        ("2025-03-20", "AMC"), ("2025-06-25", "AMC"), ("2025-09-23", "AMC"), ("2025-12-17", "AMC"),
        ("2026-03-19", "AMC"), ("2026-06-24", "AMC"), ("2026-09-24", "AMC"), ("2026-12-16", "AMC"),
        ("2027-03-18", "AMC"), ("2027-06-23", "AMC"), ("2027-09-23", "AMC"), ("2027-12-15", "AMC"),
    ),
    "AMD": (
        ("2020-01-28", "AMC"), ("2020-04-28", "AMC"), ("2020-07-28", "AMC"), ("2020-10-27", "AMC"),
        ("2021-01-26", "AMC"), ("2021-04-27", "AMC"), ("2021-07-27", "AMC"), ("2021-10-26", "AMC"),
        ("2022-02-01", "AMC"), ("2022-05-03", "AMC"), ("2022-08-02", "AMC"), ("2022-11-01", "AMC"),
        ("2023-01-31", "AMC"), ("2023-05-02", "AMC"), ("2023-08-01", "AMC"), ("2023-10-31", "AMC"),
        ("2024-01-30", "AMC"), ("2024-04-30", "AMC"), ("2024-07-30", "AMC"), ("2024-10-29", "AMC"),
        ("2025-02-04", "AMC"), ("2025-05-06", "AMC"), ("2025-08-05", "AMC"), ("2025-11-04", "AMC"),
        ("2026-02-03", "AMC"), ("2026-05-05", "AMC"), ("2026-08-04", "AMC"), ("2026-11-03", "AMC"),
        ("2027-02-02", "AMC"), ("2027-05-04", "AMC"), ("2027-08-03", "AMC"), ("2027-11-02", "AMC"),
    ),
    "INTC": (
        ("2020-01-23", "AMC"), ("2020-04-23", "AMC"), ("2020-07-23", "AMC"), ("2020-10-22", "AMC"),
        ("2021-01-21", "AMC"), ("2021-04-22", "AMC"), ("2021-07-22", "AMC"), ("2021-10-21", "AMC"),
        ("2022-01-26", "AMC"), ("2022-04-28", "AMC"), ("2022-07-28", "AMC"), ("2022-10-27", "AMC"),
        ("2023-01-26", "AMC"), ("2023-04-27", "AMC"), ("2023-07-27", "AMC"), ("2023-10-26", "AMC"),
        ("2024-01-25", "AMC"), ("2024-04-25", "AMC"), ("2024-08-01", "AMC"), ("2024-10-31", "AMC"),
        ("2025-01-30", "AMC"), ("2025-04-24", "AMC"), ("2025-07-24", "AMC"), ("2025-10-23", "AMC"),
        ("2026-01-29", "AMC"), ("2026-04-23", "AMC"), ("2026-07-23", "AMC"), ("2026-10-22", "AMC"),
        ("2027-01-28", "AMC"), ("2027-04-22", "AMC"), ("2027-07-22", "AMC"), ("2027-10-21", "AMC"),
    ),
    # SanDisk Corp (post-WDC spin-off Feb 2025; prior WDC fiscal reporting quarters through Jan 2025)
    "SNDK": (
        ("2020-01-30", "AMC"), ("2020-04-30", "AMC"), ("2020-08-05", "AMC"), ("2020-10-28", "AMC"),
        ("2021-01-28", "AMC"), ("2021-04-29", "AMC"), ("2021-08-04", "AMC"), ("2021-10-28", "AMC"),
        ("2022-01-27", "AMC"), ("2022-04-28", "AMC"), ("2022-08-05", "BMO"), ("2022-10-27", "AMC"),
        ("2023-01-31", "AMC"), ("2023-05-08", "AMC"), ("2023-07-31", "AMC"), ("2023-10-30", "BMO"),
        ("2024-01-25", "AMC"), ("2024-04-25", "AMC"), ("2024-07-31", "AMC"), ("2024-10-24", "AMC"),
        ("2025-01-29", "AMC"), ("2025-05-07", "AMC"), ("2025-08-14", "AMC"), ("2025-11-06", "AMC"),
        ("2026-01-29", "AMC"), ("2026-05-07", "AMC"), ("2026-08-13", "AMC"), ("2026-11-05", "AMC"),
        ("2027-01-28", "AMC"), ("2027-05-06", "AMC"), ("2027-08-12", "AMC"), ("2027-11-04", "AMC"),
    ),
    # Nebius Group N.V. (re-listed Nasdaq Oct 2024; quarterly reporting schedule)
    "NBIS": (
        ("2024-10-31", "BMO"),
        ("2025-02-20", "BMO"), ("2025-05-20", "BMO"), ("2025-08-07", "BMO"), ("2025-11-11", "BMO"),
        ("2026-02-19", "BMO"), ("2026-05-19", "BMO"), ("2026-08-06", "BMO"), ("2026-11-10", "BMO"),
        ("2027-02-18", "BMO"), ("2027-05-18", "BMO"), ("2027-08-05", "BMO"), ("2027-11-09", "BMO"),
    ),
    # Circle Internet Group, Inc. (NYSE IPO Jun 2025; quarterly reporting schedule)
    "CRCL": (
        ("2025-08-12", "BMO"), ("2025-11-12", "BMO"),
        ("2026-02-25", "BMO"), ("2026-05-12", "BMO"), ("2026-08-11", "BMO"), ("2026-11-10", "BMO"),
        ("2027-02-24", "BMO"), ("2027-05-11", "BMO"), ("2027-08-10", "BMO"), ("2027-11-09", "BMO"),
    ),
}

_MACRO_TS_CACHE: dict[bool, np.ndarray] = {}
_EARNINGS_TS_CACHE: dict[str, np.ndarray] = {}
_NY_DST_TRANS_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
_NYSE_HOLIDAY_ORD: frozenset[int] = frozenset(
    datetime.strptime(d, "%Y-%m-%d").toordinal() for d in NYSE_HOLIDAYS
)
_NYSE_HALF_DAY_ORD: frozenset[int] = frozenset(
    datetime.strptime(d, "%Y-%m-%d").toordinal() for d in NYSE_HALF_DAYS
)
_EPOCH_ORD = 719163  # datetime(1970, 1, 1).toordinal()


def _normalize_equity_symbol(sym: str) -> str:
    """Strip exchange/namespace prefix (e.g. 'xyz:NVDA' -> 'NVDA', 'aux:AVGO' -> 'AVGO')."""
    if ":" in sym:
        return sym.split(":", 1)[1].upper()
    return sym.upper()


def _macro_release_ts_s(*, exclude_unscheduled: bool = True) -> np.ndarray:
    key = bool(exclude_unscheduled)
    cached = _MACRO_TS_CACHE.get(key)
    if cached is not None:
        return cached
    events = list(US_MACRO_EVENTS_NY)
    if not key:
        events.extend(sorted(US_MACRO_UNSCHEDULED_EVENTS_NY))
    else:
        events = [e for e in events if e not in US_MACRO_UNSCHEDULED_EVENTS_NY]
    ts_list = [
        int(datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=NY_TZ).timestamp())
        for s in events
    ]
    arr = np.array(sorted(set(ts_list)), dtype=np.int64)
    _MACRO_TS_CACHE[key] = arr
    return arr


def _earnings_release_ts_s(symbol: str) -> np.ndarray:
    norm = _normalize_equity_symbol(symbol)
    cached = _EARNINGS_TS_CACHE.get(norm)
    if cached is not None:
        return cached
    ev_list = HIP3_EARNINGS_EVENTS_NY.get(norm)
    if not ev_list:
        arr = np.empty(0, dtype=np.int64)
        _EARNINGS_TS_CACHE[norm] = arr
        return arr
    ts_list: list[int] = []
    for d_str, sess in ev_list:
        hh, mm = EARNINGS_SESSION_TIME_NY[sess]
        dt_ny = datetime.strptime(d_str, "%Y-%m-%d").replace(hour=hh, minute=mm, tzinfo=NY_TZ)
        ts_list.append(int(dt_ny.timestamp()))
    arr = np.array(sorted(set(ts_list)), dtype=np.int64)
    _EARNINGS_TS_CACHE[norm] = arr
    return arr


def _ny_dst_transitions(y_min: int, y_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact America/New_York UTC transition timestamps & offsets across [y_min, y_max] via ZoneInfo."""
    key = (int(y_min), int(y_max))
    cached = _NY_DST_TRANS_CACHE.get(key)
    if cached is not None:
        return cached

    def _off_at(ts: int) -> int:
        off = datetime.fromtimestamp(ts, tz=NY_TZ).utcoffset()
        assert off is not None
        return int(off.total_seconds())

    t_start = int(datetime(y_min, 1, 1, tzinfo=timezone.utc).timestamp())
    t_end = int(datetime(y_max + 1, 1, 2, tzinfo=timezone.utc).timestamp())
    trans_ts: list[int] = [t_start]
    prev_off = _off_at(t_start)
    trans_off: list[int] = [prev_off]

    # Probe every 7 days; when UTC offset changes, bisect to the exact transition second.
    step = 7 * 86400
    t_prev = t_start
    t_cur = t_start + step
    while t_cur <= t_end:
        off_cur = _off_at(t_cur)
        if off_cur != prev_off:
            lo, hi = t_prev, t_cur
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if _off_at(mid) == prev_off:
                    lo = mid
                else:
                    hi = mid
            trans_ts.append(hi)
            trans_off.append(off_cur)
            prev_off = off_cur
        t_prev = t_cur
        t_cur += step

    res = (np.asarray(trans_ts, dtype=np.int64), np.asarray(trans_off, dtype=np.int64))
    _NY_DST_TRANS_CACHE[key] = res
    return res


def _ny_local_sec(ts_sec: np.ndarray) -> np.ndarray:
    """Vectorized exact conversion of UTC epoch seconds -> America/New_York local epoch seconds."""
    ts_i = np.asarray(ts_sec, dtype=np.int64)
    if ts_i.size == 0:
        return np.empty_like(ts_i)
    y_min = datetime.fromtimestamp(int(ts_i.min()), tz=timezone.utc).year - 1
    y_max = datetime.fromtimestamp(int(ts_i.max()), tz=timezone.utc).year + 1
    trans_ts, trans_off = _ny_dst_transitions(y_min, y_max)
    idx = np.searchsorted(trans_ts, ts_i, side="right") - 1
    idx = np.clip(idx, 0, len(trans_off) - 1)
    return ts_i + trans_off[idx]


def compute_ny_weekly_slot(ts_ns_arr: np.ndarray) -> np.ndarray:
    """DST-aware America/New_York weekly 5-minute slot index in [0, 2016) (weekday*288 + minute//5)."""
    ts_sec = np.asarray(ts_ns_arr, dtype=np.int64) // 1_000_000_000
    if ts_sec.size == 0:
        return np.empty(0, dtype=np.int32)
    local_sec = _ny_local_sec(ts_sec)
    day_num = local_sec // 86400
    # 1970-01-01 was Thursday (weekday=3, where Monday=0..Sunday=6)
    weekday = (day_num + 3) % 7
    min_of_day = (local_sec % 86400) // 60
    slot = weekday * 288 + (min_of_day // 5)
    return slot.astype(np.int32)


def compute_ny_cash_and_weekend(
    ts_ns_arr: np.ndarray,
    *,
    cme_sunday_open: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized exact NYSE cash session and weekend flags matching `compute_session_clock`."""
    ts_sec = np.asarray(ts_ns_arr, dtype=np.int64) // 1_000_000_000
    T = len(ts_sec)
    if T == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty.copy()
    local_sec = _ny_local_sec(ts_sec)
    day_num = local_sec // 86400
    weekday = (day_num + 3) % 7
    mins = (local_sec % 86400) // 60

    is_weekend = np.zeros(T, dtype=np.float32)
    is_weekend[weekday == 5] = 1.0
    if cme_sunday_open:
        is_weekend[(weekday == 6) & (mins < 18 * 60)] = 1.0
    else:
        is_weekend[weekday == 6] = 1.0

    ords = day_num + _EPOCH_ORD
    is_holiday = np.isin(ords, list(_NYSE_HOLIDAY_ORD))
    is_half = np.isin(ords, list(_NYSE_HALF_DAY_ORD))
    open_m = 9 * 60 + 30
    close_m = np.where(is_half, 13 * 60, 16 * 60)
    is_us_cash = ((weekday < 5) & (~is_holiday) & (mins >= open_m) & (mins < close_m)).astype(np.float32)
    return is_us_cash, is_weekend


def _eval_asymmetric_pulse_1d(
    ts_sec: np.ndarray,
    ev_sec: np.ndarray,
    *,
    bwd_tau_s: float = 3600.0,
    bwd_max_s: float = 10800.0,
    fwd_pre_half_width_s: float = 1800.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (bwd_pulse, fwd_pulse) for a sorted event timestamp array `ev_sec`.

    - `bwd_pulse` is STRICTLY CAUSAL (`dt = t - t_ev >= 0`): exponential decay over `[0, +bwd_max_s]`
      and strictly `0.0` for `t < t_ev` (zero look-ahead).
    - `fwd_pulse` is deterministic scheduled proximity peaking at `1.0` at `t == t_ev`, combining
      pre-event Gaussian ramp `[-3*fwd_pre_half_width_s, 0)` with post-event decay `[0, +bwd_max_s]`.
    """
    T = len(ts_sec)
    if T == 0 or len(ev_sec) == 0:
        z = np.zeros(T, dtype=np.float32)
        return z, z.copy()

    # Nearest prior or equal event (strictly causal: ev_sec[idx_l] <= ts_sec)
    idx_r = np.searchsorted(ev_sec, ts_sec, side="right")
    has_left = idx_r > 0
    idx_l = np.maximum(idx_r - 1, 0)
    dt_left = np.where(has_left, (ts_sec - ev_sec[idx_l]).astype(np.float64), 1e12)
    bwd = np.where((dt_left >= 0.0) & (dt_left <= bwd_max_s), np.exp(-dt_left / bwd_tau_s), 0.0)

    # Nearest strictly future event (ev_sec[idx_r] > ts_sec) for pre-event scheduled ramp in fwd only
    has_right = idx_r < len(ev_sec)
    idx_rc = np.minimum(idx_r, len(ev_sec) - 1)
    dt_right = np.where(has_right, (ev_sec[idx_rc] - ts_sec).astype(np.float64), 1e12)
    pre = np.where(
        (dt_right >= 0.0) & (dt_right <= 3.0 * fwd_pre_half_width_s),
        np.exp(-0.5 * (dt_right / fwd_pre_half_width_s) ** 2),
        0.0,
    )
    fwd = np.maximum(bwd, pre)
    return bwd.astype(np.float32), fwd.astype(np.float32)


def compute_asymmetric_event_pulses(
    ts_ns_arr: np.ndarray,
    symbols: Sequence[str | dict[str, Any]],
    *,
    exclude_unscheduled: bool = True,
    bwd_tau_s: float = 3600.0,
    bwd_max_s: float = 10800.0,
    fwd_pre_half_width_s: float = 1800.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute asymmetric causal backward and deterministic forward macro & equity earnings pulses.

    Returns `(macro_bwd[T], macro_fwd[T], earn_bwd[T, A], earn_fwd[T, A])` in `float32`:
      - `*_bwd`: strictly causal `dt >= 0` (`[0, +3h]` exponential decay; strictly `0.0` for `t < t_event`).
      - `*_fwd`: deterministic scheduled pulse peaking at `1.0` at `t_event` (excluding unscheduled
        emergency COVID cuts when `exclude_unscheduled=True`).
    """
    ts_sec = np.asarray(ts_ns_arr, dtype=np.int64) // 1_000_000_000
    T = len(ts_sec)
    sym_list = [s["symbol"] if isinstance(s, dict) else str(s) for s in symbols]
    A = len(sym_list)

    ev_macro = _macro_release_ts_s(exclude_unscheduled=exclude_unscheduled)
    macro_bwd, macro_fwd = _eval_asymmetric_pulse_1d(
        ts_sec, ev_macro,
        bwd_tau_s=bwd_tau_s, bwd_max_s=bwd_max_s, fwd_pre_half_width_s=fwd_pre_half_width_s,
    )

    earn_bwd = np.zeros((T, A), dtype=np.float32)
    earn_fwd = np.zeros((T, A), dtype=np.float32)
    for ai, sym in enumerate(sym_list):
        ev_e = _earnings_release_ts_s(sym)
        if ev_e.size == 0:
            continue
        eb, ef = _eval_asymmetric_pulse_1d(
            ts_sec, ev_e,
            bwd_tau_s=bwd_tau_s, bwd_max_s=bwd_max_s, fwd_pre_half_width_s=fwd_pre_half_width_s,
        )
        earn_bwd[:, ai] = eb
        earn_fwd[:, ai] = ef
    return macro_bwd, macro_fwd, earn_bwd, earn_fwd


def compute_macro_window(
    ts_ns_arr: np.ndarray,
    half_width_s: float = 1800.0,
    *,
    exclude_unscheduled: bool = True,
) -> np.ndarray:
    """Deterministic Gaussian pulse in [0, 1] peaking at 1.0 on scheduled US Tier-1 macro releases."""
    ts_sec = np.asarray(ts_ns_arr, dtype=np.int64) // 1_000_000_000
    ev = _macro_release_ts_s(exclude_unscheduled=exclude_unscheduled)
    if len(ev) == 0 or len(ts_sec) == 0:
        return np.zeros(len(ts_sec), dtype=np.float32)
    idx = np.searchsorted(ev, ts_sec)
    d_right = np.where(idx < len(ev), np.abs(ev[np.minimum(idx, len(ev) - 1)] - ts_sec), 1e12)
    d_left = np.where(idx > 0, np.abs(ts_sec - ev[np.maximum(idx - 1, 0)]), 1e12)
    dt = np.minimum(d_left, d_right).astype(np.float64)
    pulse = np.where(dt <= 3.0 * half_width_s, np.exp(-0.5 * (dt / half_width_s) ** 2), 0.0)
    return pulse.astype(np.float32)


def compute_session_clock(
    ts_ns_arr: np.ndarray,
    *,
    cme_sunday_open: bool = False,
    include_macro: bool = False,
    include_boundary_30m: bool = False,
    exclude_unscheduled: bool = True,
) -> np.ndarray:
    """Compute exact deterministic clock covariates:
      [is_us_cash, is_weekend, tod_sin, tod_cos, dow_sin, dow_cos
       (, is_macro_window) (, is_cash_boundary_30m)].

    Covers full 2018-2028 NYSE holidays, 13:00 ET half-days, DST transitions, CME Sunday 18:00 ET reopen,
    and verified scheduled US Tier-1 macro releases (FOMC/NFP/CPI).
    """
    ts_sec = np.asarray(ts_ns_arr, dtype=np.int64) // 1_000_000_000
    T = len(ts_sec)
    sec_of_day = (ts_sec % 86400).astype(np.float64)
    is_weekend = np.zeros(T, dtype=np.float32)
    is_us_cash = np.zeros(T, dtype=np.float32)
    is_bnd_30m = np.zeros(T, dtype=np.float32) if include_boundary_30m else None
    dow_ny = np.zeros(T, dtype=np.float64)

    for ti in range(T):
        dt_ny = datetime.fromtimestamp(int(ts_sec[ti]), tz=NY_TZ)
        wd = dt_ny.weekday()
        dow_ny[ti] = float(wd)
        if wd == 5:
            is_weekend[ti] = 1.0
        elif wd == 6:
            if not (cme_sunday_open and dt_ny.hour >= 18):
                is_weekend[ti] = 1.0
        else:
            d_iso = f"{dt_ny.year:04d}-{dt_ny.month:02d}-{dt_ny.day:02d}"
            if d_iso not in NYSE_HOLIDAYS:
                mins = dt_ny.hour * 60 + dt_ny.minute
                open_m = 9 * 60 + 30
                close_m = 13 * 60 if d_iso in NYSE_HALF_DAYS else 16 * 60
                if open_m <= mins < close_m:
                    is_us_cash[ti] = 1.0
                if is_bnd_30m is not None:
                    d_open = abs(mins - open_m)
                    d_close = abs(mins - close_m)
                    d_min = d_open if d_open < d_close else d_close
                    if d_min <= 30:
                        is_bnd_30m[ti] = float(1.0 - d_min / 30.0)

    tod_sin = np.sin(2.0 * np.pi * sec_of_day / 86400.0).astype(np.float32)
    tod_cos = np.cos(2.0 * np.pi * sec_of_day / 86400.0).astype(np.float32)
    dow_sin = np.sin(2.0 * np.pi * dow_ny / 7.0).astype(np.float32)
    dow_cos = np.cos(2.0 * np.pi * dow_ny / 7.0).astype(np.float32)
    cols = [is_us_cash, is_weekend, tod_sin, tod_cos, dow_sin, dow_cos]
    if include_macro:
        cols.append(compute_macro_window(ts_ns_arr, exclude_unscheduled=exclude_unscheduled))
    if is_bnd_30m is not None:
        cols.append(is_bnd_30m)
    return np.stack(cols, axis=-1).astype(np.float32)
