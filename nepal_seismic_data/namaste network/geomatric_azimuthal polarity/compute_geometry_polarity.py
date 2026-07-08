"""
compute_geometry_polarity.py
────────────────────────────
Computes per-event-station geometry features (sin/cos of azimuth and
take-off angle) using only stations that have actual waveform files,
then merges first-motion polarity picks.

Inputs
------
  XQ_inventory.xml        : FDSN StationXML with station coordinates
  catalog_ISC_summary.csv : ISC event catalog (event_id, time, lat, lon, depth_km, ...)
  xq_polarity.csv         : polarity picks (event_folder, event_time, station, polarity, ...)
  waveform_index.txt      : output of `find . -name "*.mseed" | sort`
                            run from the seismicxm-main/ directory

Output
------
  geometry_polarity_waveform.csv : one row per event-station-phase combination
                                   with 4 geometry features + polarity columns

Usage
-----
  python compute_geometry_polarity.py

  Or change the paths in the CONFIG section below.
"""

import re
import numpy as np
import pandas as pd
from collections import defaultdict
from obspy import read_inventory
from obspy.geodetics import gps2dist_azimuth


# ──────────────────────────────────────────────
# CONFIG — change paths here if needed
# ──────────────────────────────────────────────
INVENTORY_PATH    = "XQ_inventory.xml"
CATALOG_PATH      = "catalog_ISC_summary.csv"
POLARITY_PATH     = "xq_polarity.csv"
WAVEFORM_INDEX    = "waveform_index.txt"
OUTPUT_PATH       = "geometry_polarity_waveform.csv"

# Maximum time difference (seconds) to match folder/polarity times to catalog
TIME_TOLERANCE_S  = 10

# Minimum effective depth (km) to avoid division by zero in take-off angle
MIN_DEPTH_KM      = 0.5
# ──────────────────────────────────────────────


def load_stations(inventory_path):
    """Parse StationXML → dict: station_code -> (lat, lon, elev_km)"""
    inv = read_inventory(inventory_path)
    stations = {}
    for net in inv:
        for sta in net.stations:
            stations[sta.code] = (
                sta.latitude,
                sta.longitude,
                sta.elevation / 1000.0   # metres → km
            )
    print(f"  Loaded {len(stations)} stations from inventory")
    return stations


def parse_waveform_index(index_path):
    """
    Parse waveform_index.txt → dict: event_folder -> set of station codes

    Expected line format:
      ./waveforms/20150615T150044_M3.3/XQ.NA270..HH1.mseed
    """
    event_stations = defaultdict(set)
    with open(index_path) as f:
        for line in f:
            line = line.strip()
            m = re.match(r'\./waveforms/([^/]+)/XQ\.([^.]+)\.\.', line)
            if m:
                event_stations[m.group(1)].add(m.group(2))
    print(f"  Parsed {len(event_stations)} event folders from waveform index")
    return event_stations


def match_times_to_catalog(time_series, catalog_times, tolerance_s=10):
    """
    For each timestamp in time_series, find the closest catalog time.
    Returns a list of catalog indices (or None if no match within tolerance).
    """
    matched_idx = []
    for t in time_series:
        diffs = (catalog_times - t).abs()
        idx = diffs.idxmin()
        matched_idx.append(idx if diffs[idx].total_seconds() <= tolerance_s else None)
    return matched_idx


def compute_geometry(event_stations, folder_to_evid, catalog, stations, median_depth):
    """
    For each (event_folder, station) pair that has a real waveform,
    compute azimuth and take-off angle and encode as sin/cos.
    """
    rows = []
    for folder, sta_set in event_stations.items():
        if folder not in folder_to_evid:
            continue

        ev_id  = folder_to_evid[folder]
        ev_row = catalog[catalog['event_id'] == ev_id].iloc[0]

        ev_lat     = ev_row['latitude']
        ev_lon     = ev_row['longitude']
        depth      = ev_row['depth_km'] if pd.notna(ev_row['depth_km']) else median_depth
        depth_flag = 'assumed' if pd.isna(ev_row['depth_km']) else 'measured'

        for sta_code in sta_set:
            if sta_code not in stations:
                continue

            sta_lat, sta_lon, sta_elev_km = stations[sta_code]

            # Epicentral distance and azimuth
            dist_m, az, _ = gps2dist_azimuth(ev_lat, ev_lon, sta_lat, sta_lon)
            dist_km = dist_m / 1000.0

            # Take-off angle from vertical (flat-earth approximation)
            # Account for station elevation relative to hypocenter depth
            eff_depth = max(depth - sta_elev_km, MIN_DEPTH_KM)
            takeoff   = np.degrees(np.arctan2(dist_km, eff_depth))

            rows.append({
                'event_folder':   folder,
                'event_id':       ev_id,
                'event_lat':      ev_lat,
                'event_lon':      ev_lon,
                'event_depth_km': ev_row['depth_km'],   # NaN preserved
                'station':        sta_code,
                'sta_lat':        sta_lat,
                'sta_lon':        sta_lon,
                'dist_km':        round(dist_km, 3),
                'azimuth_deg':    round(az, 4),
                'takeoff_deg':    round(takeoff, 4),
                # ── 4 geometry features ──
                'sin_azimuth':    round(np.sin(np.radians(az)), 6),
                'cos_azimuth':    round(np.cos(np.radians(az)), 6),
                'sin_takeoff':    round(np.sin(np.radians(takeoff)), 6),
                'cos_takeoff':    round(np.cos(np.radians(takeoff)), 6),
                'depth_flag':     depth_flag,
            })

    return pd.DataFrame(rows)


def main():
    print("\n── Loading data ──")
    stations = load_stations(INVENTORY_PATH)
    catalog  = pd.read_csv(CATALOG_PATH)
    polarity = pd.read_csv(POLARITY_PATH)
    event_stations = parse_waveform_index(WAVEFORM_INDEX)
    print(f"  Catalog events:  {len(catalog)}")
    print(f"  Polarity rows:   {len(polarity)}")

    median_depth = catalog['depth_km'].median()
    print(f"  Median depth (fallback for {catalog['depth_km'].isna().sum()} events): {median_depth:.2f} km")

    # ── Match waveform folders to catalog event_ids ──
    print("\n── Matching waveform folders to catalog ──")
    cat_times = pd.to_datetime(catalog['time'])
    folder_to_evid = {}
    unmatched_folders = []
    for folder in event_stations.keys():
        try:
            tstr = folder.split('_')[0]   # e.g. 20150615T150044
            t    = pd.to_datetime(tstr, format='%Y%m%dT%H%M%S', utc=True)
            diffs = (cat_times - t).abs()
            idx   = diffs.idxmin()
            if diffs[idx].total_seconds() <= TIME_TOLERANCE_S:
                folder_to_evid[folder] = catalog.loc[idx, 'event_id']
            else:
                unmatched_folders.append(folder)
        except Exception:
            unmatched_folders.append(folder)

    print(f"  Matched: {len(folder_to_evid)} / {len(event_stations)}")
    if unmatched_folders:
        print(f"  Unmatched folders: {unmatched_folders}")

    # ── Compute geometry ──
    print("\n── Computing geometry ──")
    geom = compute_geometry(event_stations, folder_to_evid, catalog, stations, median_depth)
    print(f"  Geometry rows (real waveform pairs only): {len(geom)}")

    # ── Match polarity event_time to catalog event_id ──
    print("\n── Matching polarity to catalog ──")
    pol_times  = pd.to_datetime(polarity['event_time'])
    pol_cat_times = pd.to_datetime(catalog['time'])
    matched_idx = match_times_to_catalog(pol_times, pol_cat_times, TIME_TOLERANCE_S)
    polarity['event_id'] = [
        catalog.loc[idx, 'event_id'] if idx is not None else None
        for idx in matched_idx
    ]
    unmatched_pol = polarity['event_id'].isna().sum()
    print(f"  Matched: {polarity['event_id'].notna().sum()} / {len(polarity)} polarity rows")
    if unmatched_pol:
        print(f"  WARNING: {unmatched_pol} polarity rows could not be matched")

    # ── Merge polarity onto geometry ──
    print("\n── Merging polarity onto geometry ──")
    merged = geom.merge(
        polarity[['event_id', 'station', 'phase', 'pick_time',
                  'probability', 'polarity', 'pol_prob']],
        on=['event_id', 'station'],
        how='left'
    )
    print(f"  Final rows:            {len(merged)}")
    print(f"  With polarity:         {merged['polarity'].notna().sum()}")
    print(f"  Without polarity:      {merged['polarity'].isna().sum()}")
    print(f"  depth_flag=assumed:    {(merged['depth_flag']=='assumed').sum()}")
    print(f"  depth_flag=measured:   {(merged['depth_flag']=='measured').sum()}")

    # ── Save ──
    merged.to_csv(OUTPUT_PATH, index=False)
    print(f"\n── Saved: {OUTPUT_PATH}  shape={merged.shape} ──\n")


if __name__ == "__main__":
    main()
