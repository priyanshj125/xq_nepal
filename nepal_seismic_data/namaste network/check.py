"""
Step 1b — Find end date by trying ALL stations, not just NA050
NA050 may have been removed early. This checks every station.
"""

from obspy.clients.fdsn import Client
from obspy import UTCDateTime

client = Client("IRIS")

# All 31 XQ stations
ALL_STATIONS = [
    "NA010","NA020","NA030","NA040","NA050","NA070","NA080","NA090",
    "NA100","NA110","NA130","NA150","NA160","NA170","NA180","NA200",
    "NA210","NA230","NA250","NA270","NA300","NA320","NA330","NA340",
    "NA360","NA370","NA380","NA390","NA400","NA410","NA420"
]

# Dates to check for end
end_candidates = [
    "2015-10-01", "2015-11-01", "2015-12-01",
    "2016-01-01", "2016-02-01", "2016-03-01",
    "2016-04-01", "2016-05-01", "2016-06-01",
    "2016-07-01", "2016-08-01", "2016-09-01",
]

print("=" * 60)
print("Checking END date across ALL XQ stations")
print("=" * 60)

last_confirmed = {}   # station → last date with data

for day in end_candidates:
    t = UTCDateTime(day)
    stations_with_data = []
    for sta in ALL_STATIONS:
        try:
            st = client.get_waveforms("XQ", sta, "*", "HH*", t, t + 3600)
            if len(st) > 0:
                stations_with_data.append(sta)
                last_confirmed[sta] = day
        except:
            pass
    print(f"  {day}  →  {len(stations_with_data):2d} stations active: {stations_with_data}")

print("\n" + "=" * 60)
print("LAST DATE WITH DATA PER STATION")
print("=" * 60)
for sta in sorted(last_confirmed, key=lambda s: last_confirmed[s], reverse=True):
    print(f"  {sta}  →  last data: {last_confirmed[sta]}")

if last_confirmed:
    overall_end = max(last_confirmed.values())
    print(f"\n  Network END date  : {overall_end}")
    print(f"  Network START date: 2015-06-28")
    print(f"\n  Use in step3_redownload.py:")
    print(f"    START = UTCDateTime('2015-06-28')")
    print(f"    END   = UTCDateTime('{overall_end}')")
else:
    print("  No data found on any station after June 2015.")
    print("  Check IRIS availability manually:")
    print("  https://ds.iris.edu/gmap/#network=XQ")