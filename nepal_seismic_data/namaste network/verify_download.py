"""
Step 1 — Check exact XQ network active window at IRIS
Run this FIRST before re-downloading anything.
Prints exactly which dates have data for XQ stations.
"""

from obspy.clients.fdsn import Client
from obspy import UTCDateTime

client = Client("IRIS")
STATION = "NA050"   # central station — good test case

print("=" * 55)
print("Checking XQ network data availability at IRIS")
print("=" * 55)

# ── Find start date ────────────────────────────────────
print("\n[1] Finding network START date ...")
start_candidates = [
    "2015-05-01", "2015-05-15", "2015-06-01",
    "2015-06-07", "2015-06-14", "2015-06-17",
    "2015-06-21", "2015-06-28", "2015-07-01",
]
confirmed_start = None
for day in start_candidates:
    t = UTCDateTime(day)
    try:
        st = client.get_waveforms("XQ", STATION, "*", "HH*", t, t + 3600)
        if len(st) > 0:
            print(f"  {day}  ✓  DATA EXISTS  ({len(st)} traces)")
            if confirmed_start is None:
                confirmed_start = day
        else:
            print(f"  {day}  ✗  empty stream")
    except Exception as e:
        print(f"  {day}  ✗  {str(e)[:60]}")

# ── Find end date ──────────────────────────────────────
print("\n[2] Finding network END date ...")
end_candidates = [
    "2016-03-01", "2016-04-01", "2016-04-15",
    "2016-05-01", "2016-05-15", "2016-05-31",
    "2016-06-15", "2016-07-01",
]
confirmed_end = None
for day in end_candidates:
    t = UTCDateTime(day)
    try:
        st = client.get_waveforms("XQ", STATION, "*", "HH*", t, t + 3600)
        if len(st) > 0:
            print(f"  {day}  ✓  DATA EXISTS  ({len(st)} traces)")
            confirmed_end = day
        else:
            print(f"  {day}  ✗  empty stream")
    except Exception as e:
        print(f"  {day}  ✗  {str(e)[:60]}")

# ── Summary ────────────────────────────────────────────
print("\n" + "=" * 55)
print("RESULT")
print(f"  Confirmed start : {confirmed_start or 'not found — try earlier dates'}")
print(f"  Confirmed end   : {confirmed_end   or 'not found — try later dates'}")
print("=" * 55)
print("\nUse these dates in step3_redownload.py")