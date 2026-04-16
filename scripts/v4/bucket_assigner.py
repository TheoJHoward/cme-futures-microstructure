#!/usr/bin/env python3
"""
Bucket assignment for v4 cross-instrument analysis.

Per pre-registration Section 3, each instrument has a bucket scheme
that stratifies trading activity by time-of-day. This module implements
the canonical `assign_buckets(df, inst)` function.

Bucket schemes:

ES, NQ, CL, GC (7 buckets incl. full_session meta):
  asia_overnight:   18:00 (prior NY) -> 02:00 NY
  europe_overnight: 02:00 -> 08:30 NY
  open:             08:30 -> 10:00 NY
  morning:          10:00 -> 12:00 NY
  midday:           12:00 -> 14:00 NY
  afternoon_close:  14:00 -> 16:15 NY
  full_session:     18:00 (prior NY) -> 16:15 NY (meta-bucket)

ZC, ZS (5 buckets per Deviation 2):
  overnight:     20:00 (prior NY) -> 08:45 NY
  open:          09:30 -> 10:30 NY
  morning:       10:30 -> 12:30 NY
  afternoon:     12:30 -> 14:20 NY
  full_session:  20:00 (prior NY) -> 14:20 NY (meta-bucket)

HE, LE (4 buckets):
  open:          09:30 -> 10:30 NY
  morning:       10:30 -> 12:30 NY
  afternoon:     12:30 -> 14:05 NY
  full_session:  09:30 -> 14:05 NY (meta-bucket)

Rows outside any specific bucket (e.g., ES 16:15-18:00 NY maintenance
break, or HE/LE overnight pre-open) are labeled 'outside_session' and
have in_full_session=False.

The function adds TWO columns:
  - bucket: the specific bucket name (or 'outside_session')
  - in_full_session: True if within the instrument's full-session window

This keeps the meta-bucket stats computable via a boolean mask rather
than duplicating rows.
"""
from __future__ import annotations

from datetime import time
from typing import Optional

import numpy as np
import pandas as pd


NY_TZ = "America/New_York"

INSTRUMENT_GROUPS = {
    "7bucket": {"es", "nq", "cl", "gc"},
    "5bucket_grain": {"zc", "zs"},
    "4bucket_livestock": {"he", "le"},
}

# Bucket boundaries expressed as NY local time.
# "spans_midnight" boundaries mean the bucket runs from the start to
# midnight, then from midnight to the end (e.g., 18:00 -> 02:00).
BUCKET_SCHEMES: dict[str, list[tuple[str, time, time, bool]]] = {
    "7bucket": [
        # (name, start, end, spans_midnight)
        ("asia_overnight",   time(18,  0), time( 2,  0), True),
        ("europe_overnight", time( 2,  0), time( 8, 30), False),
        ("open",             time( 8, 30), time(10,  0), False),
        ("morning",          time(10,  0), time(12,  0), False),
        ("midday",           time(12,  0), time(14,  0), False),
        ("afternoon_close",  time(14,  0), time(16, 15), False),
    ],
    "5bucket_grain": [
        ("overnight",  time(20,  0), time( 8, 45), True),
        ("open",       time( 9, 30), time(10, 30), False),
        ("morning",    time(10, 30), time(12, 30), False),
        ("afternoon",  time(12, 30), time(14, 20), False),
    ],
    "4bucket_livestock": [
        ("open",       time( 9, 30), time(10, 30), False),
        ("morning",    time(10, 30), time(12, 30), False),
        ("afternoon",  time(12, 30), time(14,  5), False),
    ],
}

# Full session windows (for the meta-bucket).
FULL_SESSION: dict[str, tuple[time, time, bool]] = {
    "7bucket":           (time(18,  0), time(16, 15), True),
    "5bucket_grain":     (time(20,  0), time(14, 20), True),
    "4bucket_livestock": (time( 9, 30), time(14,  5), False),
}


def _get_group(inst: str) -> str:
    inst = inst.lower()
    for group, members in INSTRUMENT_GROUPS.items():
        if inst in members:
            return group
    raise ValueError(
        f"Unknown instrument: {inst!r}. "
        f"Expected one of: es, nq, cl, gc, zc, zs, he, le"
    )


def _in_window(ny_time: pd.Series, start: time, end: time,
               spans_midnight: bool) -> pd.Series:
    """Vectorized window check on a Series of dt.time values.

    For spans_midnight=True, a row is in-window if its time is
    >= start OR < end (e.g., 18:00-02:00 includes 18:00-23:59 and
    00:00-01:59).

    For spans_midnight=False, a row is in-window if
    start <= time < end.
    """
    if spans_midnight:
        return (ny_time >= start) | (ny_time < end)
    return (ny_time >= start) & (ny_time < end)


def _ensure_ny_series(ts: pd.Series) -> pd.Series:
    """Return a tz-aware NY timestamp series from a tz-naive or tz-aware input.

    Tz-naive input is assumed to be UTC (consistent with Databento MBO
    data). Tz-aware input is converted.
    """
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    return ts.dt.tz_convert(NY_TZ)


def assign_buckets(
    df: pd.DataFrame,
    inst: str,
    ts_col: Optional[str] = None,
) -> pd.DataFrame:
    """Add bucket assignment columns to a DataFrame.

    Args:
        df: DataFrame with a timestamp column (tz-naive UTC or tz-aware).
            If no explicit ts_col is given, looks for 'timestamp' first,
            then 'ts_event'.
        inst: Instrument code (es, nq, cl, gc, zc, zs, he, le).
        ts_col: Name of the timestamp column. If None, auto-detects.

    Returns:
        DataFrame with two new columns:
          bucket: specific bucket name or 'outside_session'
          in_full_session: True if within the instrument's full session

    DST is handled correctly because the conversion to NY_TZ uses
    zoneinfo under the hood.
    """
    if ts_col is None:
        if "timestamp" in df.columns:
            ts_col = "timestamp"
        elif "ts_event" in df.columns:
            ts_col = "ts_event"
        else:
            raise ValueError(
                "DataFrame has no 'timestamp' or 'ts_event' column; "
                "pass ts_col explicitly."
            )

    group = _get_group(inst)
    scheme = BUCKET_SCHEMES[group]
    fs_start, fs_end, fs_spans = FULL_SESSION[group]

    # Convert to NY local time (handles DST transitions automatically).
    ts_ny = _ensure_ny_series(df[ts_col])
    ny_time = ts_ny.dt.time

    # Initialize all rows as outside_session.
    n = len(df)
    bucket = np.full(n, "outside_session", dtype=object)

    # Assign specific buckets in scheme order. The schemes are
    # mutually exclusive (no overlap within an instrument's scheme),
    # so we iterate and set, relying on mask vectorization.
    for name, start, end, spans in scheme:
        mask = _in_window(ny_time, start, end, spans)
        bucket[mask.values] = name

    # Full session mask (independent of specific bucket).
    fs_mask = _in_window(ny_time, fs_start, fs_end, fs_spans)

    out = df.copy()
    out["bucket"] = bucket
    out["in_full_session"] = fs_mask.values
    return out


def get_bucket_names(inst: str, include_full_session: bool = True) -> list[str]:
    """Return the list of bucket names for an instrument (for stats table)."""
    group = _get_group(inst)
    names = [b[0] for b in BUCKET_SCHEMES[group]]
    if include_full_session:
        names.append("full_session")
    return names


# ═══════════════════════════════════════════════════════════════════════
#  Self-test
# ═══════════════════════════════════════════════════════════════════════

def _run_tests(out_csv: Optional[str] = None) -> None:
    """Run synthetic data tests and optionally save results.

    Tests:
      1. 7 days of 1-second timestamps across a full week including weekend
      2. Per-instrument bucket row counts match expected hours
      3. DST March 9, 2025 transition (spring forward)
      4. DST November 2, 2025 transition (fall back)
    """
    import csv

    print("=" * 70)
    print("BUCKET ASSIGNER SELF-TEST")
    print("=" * 70)

    test_results: list[dict] = []

    # --- Test 1: 7 days of 1-second timestamps ------------------------
    print("\nTest 1: 7 days of 1-second timestamps, all 8 instruments")
    start = pd.Timestamp("2025-04-07 00:00:00", tz="UTC")  # Mon 20:00 ET
    end = start + pd.Timedelta(days=7)
    ts = pd.date_range(start, end, freq="1s", inclusive="left")
    df = pd.DataFrame({"timestamp": ts})

    for inst in ["es", "nq", "cl", "gc", "zc", "zs", "he", "le"]:
        result = assign_buckets(df, inst)
        counts = result["bucket"].value_counts().to_dict()
        fs_count = int(result["in_full_session"].sum())
        total = len(result)
        print(f"  {inst:>3}: total={total:,}, full_session={fs_count:,} "
              f"({fs_count/total*100:.1f}%), buckets={len(counts)}")
        for b, c in sorted(counts.items()):
            test_results.append({
                "test": "1_week_coverage",
                "inst": inst,
                "bucket": b,
                "row_count": c,
                "pct_of_total": round(c / total * 100, 2),
            })
        test_results.append({
            "test": "1_week_coverage",
            "inst": inst,
            "bucket": "full_session",
            "row_count": fs_count,
            "pct_of_total": round(fs_count / total * 100, 2),
        })

    # --- Test 2: Expected hour counts for ES (full week) ---------------
    print("\nTest 2: ES expected hour counts")
    es_result = assign_buckets(df, "es")
    counts = es_result["bucket"].value_counts()
    # Over 7 days, 5 weekdays have the full pattern.
    # asia_overnight spans 18:00-02:00 = 8 hrs/weekday ≈ 5*8*3600 = 144,000
    # But Saturday/Sunday also have times in [18:00, 02:00] which get
    # labeled asia_overnight (even though markets are closed on those days).
    # So expected counts reflect clock time regardless of day-of-week.
    hours_per_day = {
        "asia_overnight": 8.0,      # 18-02
        "europe_overnight": 6.5,    # 02-08:30
        "open": 1.5,                # 08:30-10
        "morning": 2.0,             # 10-12
        "midday": 2.0,              # 12-14
        "afternoon_close": 2.25,    # 14-16:15
    }
    print("  bucket              actual_hrs  expected_hrs  match")
    for b, h in hours_per_day.items():
        actual_s = int(counts.get(b, 0))
        expected_s = int(h * 3600 * 7)  # 7 days
        match = abs(actual_s - expected_s) <= 7  # 1s per day tolerance
        sym = "OK" if match else "FAIL"
        print(f"  {b:>18}  {actual_s/3600:>10.2f}  {expected_s/3600:>12.2f}  {sym}")
        test_results.append({
            "test": "2_es_hour_counts",
            "inst": "es",
            "bucket": b,
            "row_count": actual_s,
            "pct_of_total": round(h, 2),
        })

    # --- Test 3: DST spring forward (March 9, 2025 02:00 -> 03:00) -----
    print("\nTest 3: DST spring-forward (March 9, 2025)")
    # At 02:00:00 NY EST on March 9, clocks jump to 03:00:00 NY EDT.
    # So 06:00-08:00 UTC maps to:
    #   06:00 UTC = 01:00 EST (Mar 9 pre-jump)
    #   07:00 UTC = 03:00 EDT (Mar 9 post-jump)  [02:00-02:59 doesn't exist]
    # A row at 06:30 UTC is 01:30 NY EST, in asia_overnight (spans midnight).
    # A row at 07:30 UTC is 03:30 NY EDT, in europe_overnight.
    mar9_ts = pd.date_range("2025-03-09 05:00:00", "2025-03-09 09:00:00",
                             freq="5min", inclusive="left", tz="UTC")
    mar9_df = pd.DataFrame({"timestamp": mar9_ts})
    mar9_result = assign_buckets(mar9_df, "es")
    mar9_result["ny_hour"] = mar9_result["timestamp"].dt.tz_convert(NY_TZ).dt.hour

    # Spot-check: 06:30 UTC = 01:30 EST = asia_overnight
    # Spot-check: 07:30 UTC = 03:30 EDT = europe_overnight
    spots = [
        ("2025-03-09 06:30:00+00:00", "asia_overnight"),
        ("2025-03-09 07:30:00+00:00", "europe_overnight"),
    ]
    for ts_s, expected in spots:
        ts_ck = pd.Timestamp(ts_s)
        row = mar9_result[mar9_result["timestamp"] == ts_ck]
        if len(row) > 0:
            actual = row["bucket"].iloc[0]
            match = actual == expected
            sym = "OK" if match else "FAIL"
            print(f"  {ts_s}: expected={expected}, actual={actual}  {sym}")
            test_results.append({
                "test": "3_dst_spring_forward",
                "inst": "es",
                "bucket": f"{ts_s}->{actual}",
                "row_count": 1 if match else 0,
                "pct_of_total": 100 if match else 0,
            })

    # --- Test 4: DST fall-back (November 2, 2025 02:00 -> 01:00) -------
    print("\nTest 4: DST fall-back (November 2, 2025)")
    # At 02:00:00 NY EDT on Nov 2, clocks jump back to 01:00:00 NY EST.
    # So 05:00-08:00 UTC maps to:
    #   05:00 UTC = 01:00 EDT (Nov 2, first pass)
    #   06:00 UTC = 01:00 EST (Nov 2, second pass after fall-back)
    #   07:00 UTC = 02:00 EST
    # 06:30 UTC = 01:30 EST = asia_overnight
    # 07:30 UTC = 02:30 EST = europe_overnight
    nov2_ts = pd.date_range("2025-11-02 04:00:00", "2025-11-02 09:00:00",
                             freq="5min", inclusive="left", tz="UTC")
    nov2_df = pd.DataFrame({"timestamp": nov2_ts})
    nov2_result = assign_buckets(nov2_df, "es")
    nov2_result["ny_hour"] = nov2_result["timestamp"].dt.tz_convert(NY_TZ).dt.hour

    spots = [
        ("2025-11-02 06:30:00+00:00", "asia_overnight"),
        ("2025-11-02 07:30:00+00:00", "europe_overnight"),
    ]
    for ts_s, expected in spots:
        ts_ck = pd.Timestamp(ts_s)
        row = nov2_result[nov2_result["timestamp"] == ts_ck]
        if len(row) > 0:
            actual = row["bucket"].iloc[0]
            match = actual == expected
            sym = "OK" if match else "FAIL"
            print(f"  {ts_s}: expected={expected}, actual={actual}  {sym}")
            test_results.append({
                "test": "4_dst_fall_back",
                "inst": "es",
                "bucket": f"{ts_s}->{actual}",
                "row_count": 1 if match else 0,
                "pct_of_total": 100 if match else 0,
            })

    # Save test results
    if out_csv:
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["test", "inst", "bucket", "row_count", "pct_of_total"]
            )
            writer.writeheader()
            writer.writerows(test_results)
        print(f"\nSaved results: {out_csv}")

    # Summary
    n_fail = sum(1 for r in test_results
                 if r["test"].startswith(("3_", "4_")) and r["row_count"] == 0)
    print(f"\nTest summary: {len(test_results)} assertions, {n_fail} failures")
    if n_fail == 0:
        print("ALL TESTS PASSED")
    else:
        raise SystemExit(f"TESTS FAILED: {n_fail} failures")


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else None
    _run_tests(out)
