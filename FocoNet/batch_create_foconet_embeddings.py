#!/usr/bin/env python3
"""
Batch MiniSEED → FocoNet NPY Embedding Pipeline
=================================================
Converts all seismic waveform events from the `waveforms/` directory into
the NPY dictionary format expected by FocoNet for focal mechanism prediction.

Uses:
  - catalog_ISC_summary.csv for event metadata (lat, lon, depth, mag, time)
  - inventory/XQ_inventory.xml for station coordinates
  - Theoretical P and S picks via TauPyModel (IASP91)
  - Theoretical first-motion polarity from the Z-component

Output format per event (matching FocoNet_Full/Dev/Atest_24stations.npy):
  {
    event_key: {
        'polarities':  np.ndarray shape (N_sta, 11) float64,
        'stationxyz':  np.ndarray shape (N_sta, 4)  <U32,
        'focalmech':   np.ndarray [strike, dip, rake] float64 (zeros for prediction),
        'mag':         float
    }
  }

Usage:
  python batch_create_foconet_embeddings.py
"""

import os
import sys
import glob
import math
import warnings
import numpy as np
import pandas as pd
from obspy import read, read_inventory, UTCDateTime
from obspy.geodetics import gps2dist_azimuth, kilometer2degrees
from obspy.taup import TauPyModel

# Suppress ObsPy warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================================
# Configuration
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WAVEFORMS_DIR = os.path.join(BASE_DIR, "waveforms")
CATALOG_PATH = os.path.join(BASE_DIR, "catalog_ISC_summary.csv")
INVENTORY_PATH = os.path.join(BASE_DIR, "inventory", "XQ_inventory.xml")
OUTPUT_DIR = os.path.join(BASE_DIR, "foconet_embeddings")

# Minimum number of successfully processed stations for an event to be kept
MIN_STATIONS = 3

# Default depth (km) when catalog depth is missing
DEFAULT_DEPTH_KM = 10.0

# TauPy velocity model
VELOCITY_MODEL = "iasp91"

# ============================================================================
# Helper Functions
# ============================================================================

def parse_event_folder_name(folder_name):
    """
    Parse event folder name like '20150721T180052_M3.6' into
    a catalog-matchable time string '2015-07-21T18:00:52'.
    """
    dt_part = folder_name.split("_")[0]  # '20150721T180052'
    year = dt_part[:4]
    month = dt_part[4:6]
    day = dt_part[6:8]
    hour = dt_part[9:11]
    minute = dt_part[11:13]
    sec = dt_part[13:15]
    return f"{year}-{month}-{day}T{hour}:{minute}:{sec}"


def load_catalog(csv_path):
    """Load the ISC catalog CSV."""
    df = pd.read_csv(csv_path)
    return df


def get_event_info(catalog_df, time_str):
    """
    Look up event metadata from the catalog using a partial time match.
    Returns dict with lat, lon, depth_km, mag, time (UTCDateTime).
    """
    row = catalog_df[catalog_df["time"].str.startswith(time_str[:16])]
    if len(row) == 0:
        return None
    row = row.iloc[0]
    return {
        "lat": float(row["latitude"]),
        "lon": float(row["longitude"]),
        "depth_km": float(row["depth_km"]) if pd.notna(row["depth_km"]) else DEFAULT_DEPTH_KM,
        "mag": float(row["magnitude"]),
        "time": UTCDateTime(row["time"]),
    }


def compute_station_geometry(ev_lat, ev_lon, ev_depth, sta_lat, sta_lon):
    """
    Compute station position relative to the event.
    Returns: X (easting km), Y (northing km), depth, dist_km, azimuth, back_azimuth
    """
    dist_m, az, baz = gps2dist_azimuth(ev_lat, ev_lon, sta_lat, sta_lon)
    dist_km = dist_m / 1000.0
    az_rad = math.radians(az)
    X = dist_km * math.sin(az_rad)
    Y = dist_km * math.cos(az_rad)
    return X, Y, ev_depth, dist_km, az, baz


def get_theoretical_arrivals(dist_deg, depth_km, model):
    """
    Get theoretical P and S travel times using TauPyModel.
    Returns (p_travel_time, s_travel_time) in seconds, or (None, None).
    """
    try:
        arrivals = model.get_travel_times(
            source_depth_in_km=depth_km,
            distance_in_degree=dist_deg,
            phase_list=["p", "P", "s", "S"],
        )
    except Exception:
        return None, None

    p_tt, s_tt = None, None
    for arr in arrivals:
        if p_tt is None and arr.name in ("p", "P"):
            p_tt = arr.time
        if s_tt is None and arr.name in ("s", "S"):
            s_tt = arr.time
    return p_tt, s_tt


def get_max_amp(tr, start, end):
    """Get maximum absolute amplitude within a time window."""
    try:
        sl = tr.slice(start, end)
        if sl is None or len(sl.data) == 0:
            return 1e-15
        return float(np.max(np.abs(sl.data))) + 1e-15
    except Exception:
        return 1e-15


def extract_station_features(st, p_time_abs, s_time_abs, baz):
    """
    Extract the 11-feature polarity vector for a single station.
    
    Features:
        0: First-motion polarity (+1 or -1) from vertical component
        1: log(max(S) / max(P))
        2: log(S_R / P_R)     3: log(S_R / P_Z)
        4: log(S_Z / P_R)     5: log(S_Z / P_Z)
        6: log(S_T / P_R)     7: log(S_T / P_Z)
        8: log(P_R / N_R)     9: log(P_Z / N_Z)
       10: log(S_T / N_T)
    """
    # Rename channels ending in 1/2 to N/E for rotation
    for tr in st:
        ch = tr.stats.channel
        if ch.endswith("1"):
            tr.stats.channel = ch[:-1] + "N"
        elif ch.endswith("2"):
            tr.stats.channel = ch[:-1] + "E"

    # Rotate NE → RT
    try:
        st.rotate("NE->RT", back_azimuth=baz)
    except Exception:
        return None

    # Select components
    try:
        tr_z = st.select(component="Z")[0]
        tr_r = st.select(component="R")[0]
        tr_t = st.select(component="T")[0]
    except (IndexError, Exception):
        return None

    # Define time windows
    noise_start = p_time_abs - 3.0
    noise_end = p_time_abs - 0.5
    p_win_start = p_time_abs - 0.5
    p_win_end = p_time_abs + 1.0
    s_win_start = s_time_abs - 0.5
    s_win_end = s_time_abs + 1.5

    # Amplitudes in each window
    P_z = get_max_amp(tr_z, p_win_start, p_win_end)
    P_r = get_max_amp(tr_r, p_win_start, p_win_end)
    P_t = get_max_amp(tr_t, p_win_start, p_win_end)

    S_z = get_max_amp(tr_z, s_win_start, s_win_end)
    S_r = get_max_amp(tr_r, s_win_start, s_win_end)
    S_t = get_max_amp(tr_t, s_win_start, s_win_end)

    N_z = get_max_amp(tr_z, noise_start, noise_end)
    N_r = get_max_amp(tr_r, noise_start, noise_end)
    N_t = get_max_amp(tr_t, noise_start, noise_end)

    # First-motion polarity (theoretical: based on initial Z-component motion after P arrival)
    try:
        p_signal = tr_z.slice(p_time_abs, p_time_abs + 0.1)
        noise_seg = tr_z.slice(noise_start, noise_end)
        if p_signal is not None and len(p_signal.data) > 0:
            noise_mean = float(np.mean(noise_seg.data)) if (noise_seg is not None and len(noise_seg.data) > 0) else 0.0
            polarity = 1.0 if np.mean(p_signal.data) > noise_mean else -1.0
        else:
            polarity = 1.0
    except Exception:
        polarity = 1.0

    abs_P_max = max(P_z, P_r, P_t)
    abs_S_max = max(S_z, S_r, S_t)

    # Build 11-feature vector
    feats = np.zeros(11, dtype=np.float64)
    feats[0] = polarity
    feats[1] = np.log(abs_S_max / abs_P_max)
    feats[2] = np.log(S_r / P_r)
    feats[3] = np.log(S_r / P_z)
    feats[4] = np.log(S_z / P_r)
    feats[5] = np.log(S_z / P_z)
    feats[6] = np.log(S_t / P_r)
    feats[7] = np.log(S_t / P_z)
    feats[8] = np.log(P_r / N_r)
    feats[9] = np.log(P_z / N_z)
    feats[10] = np.log(S_t / N_t)

    # Check for NaN/Inf
    if not np.all(np.isfinite(feats)):
        return None

    return feats


# ============================================================================
# Main Processing
# ============================================================================

def process_single_event(event_folder, catalog_df, inventory, taup_model):
    """
    Process a single event folder and return the FocoNet embedding dict,
    or None if insufficient data.
    """
    event_id = os.path.basename(event_folder)
    time_str = parse_event_folder_name(event_id)

    # Get event metadata from catalog
    ev_info = get_event_info(catalog_df, time_str)
    if ev_info is None:
        print(f"  ⚠ Event {event_id}: Not found in catalog, skipping.")
        return None

    ev_time = ev_info["time"]
    ev_lat = ev_info["lat"]
    ev_lon = ev_info["lon"]
    ev_depth = ev_info["depth_km"]
    ev_mag = ev_info["mag"]

    # Find all Z-component files to identify stations
    z_files = sorted(glob.glob(os.path.join(event_folder, "XQ.*.HHZ.mseed")))
    if not z_files:
        # Try reading the bulk mseed file
        bulk_files = glob.glob(os.path.join(event_folder, f"{event_id}.mseed"))
        if bulk_files:
            z_files = bulk_files  # will handle below
        else:
            print(f"  ⚠ Event {event_id}: No waveform files found, skipping.")
            return None

    # Collect all station codes from individual files
    station_codes = set()
    for f in glob.glob(os.path.join(event_folder, "XQ.*.HHZ.mseed")):
        sta = os.path.basename(f).split(".")[1]
        station_codes.add(sta)

    # If no individual files found, read from bulk
    if not station_codes:
        try:
            st_all = read(os.path.join(event_folder, f"{event_id}.mseed"))
            station_codes = set(tr.stats.station for tr in st_all)
        except Exception:
            print(f"  ⚠ Event {event_id}: Cannot read bulk mseed, skipping.")
            return None

    polarities_list = []
    stationxyz_list = []
    sta_idx = 1

    for sta_code in sorted(station_codes):
        # Read 3 component files for this station
        try:
            st = None
            for comp in ["HHZ", "HH1", "HH2"]:
                fpath = os.path.join(event_folder, f"XQ.{sta_code}..{comp}.mseed")
                if os.path.exists(fpath):
                    tr = read(fpath)
                    if st is None:
                        st = tr
                    else:
                        st += tr

            # If individual files didn't work, try bulk
            if st is None or len(st) < 3:
                bulk_path = os.path.join(event_folder, f"{event_id}.mseed")
                if os.path.exists(bulk_path):
                    st_bulk = read(bulk_path)
                    st = st_bulk.select(station=sta_code).copy()

            if st is None or len(st) < 3:
                continue

        except Exception:
            continue

        # Get station coordinates from inventory
        try:
            seed_id = f"XQ.{sta_code}..HHZ"
            coords = inventory.get_coordinates(seed_id, datetime=ev_time)
        except Exception:
            try:
                # Fallback: try without location code
                seed_id = f"XQ.{sta_code}..HH1"
                coords = inventory.get_coordinates(seed_id, datetime=ev_time)
            except Exception:
                continue

        sta_lat = coords["latitude"]
        sta_lon = coords["longitude"]

        # Compute geometry
        X, Y, depth, dist_km, az, baz = compute_station_geometry(
            ev_lat, ev_lon, ev_depth, sta_lat, sta_lon
        )
        dist_deg = kilometer2degrees(dist_km)

        # Skip stations that are too close or too far
        if dist_deg < 0.01 or dist_deg > 10.0:
            continue

        # Theoretical travel times
        p_tt, s_tt = get_theoretical_arrivals(dist_deg, ev_depth, taup_model)
        if p_tt is None or s_tt is None:
            continue

        p_time_abs = ev_time + p_tt
        s_time_abs = ev_time + s_tt

        # Extract features
        st_copy = st.copy()
        
        # Apply preprocessing (detrend, taper, remove_response to VEL, bandpass)
        try:
            st_copy.detrend('demean')
            st_copy.detrend('linear')
            st_copy.taper(max_percentage=0.05)
            st_copy.remove_response(inventory=inventory, output='VEL', pre_filt=(0.5,1.0,45.0,50.0), water_level=60)
            st_copy.filter('bandpass', freqmin=1.0, freqmax=20.0)
        except Exception as e:
            # Skip if response removal fails for this station
            continue
            
        feats = extract_station_features(st_copy, p_time_abs, s_time_abs, baz)
        if feats is None:
            continue

        polarities_list.append(feats)
        stationxyz_list.append([str(sta_idx), f"{X:.3f}", f"{Y:.3f}", f"{depth}"])
        sta_idx += 1

    if len(polarities_list) < MIN_STATIONS:
        print(f"  ⚠ Event {event_id}: Only {len(polarities_list)} valid stations (min={MIN_STATIONS}), skipping.")
        return None

    polarities = np.array(polarities_list, dtype=np.float64)
    stationxyz = np.array(stationxyz_list, dtype="<U32")

    return {
        "polarities": polarities,       # shape (N_sta, 11)
        "stationxyz": stationxyz,        # shape (N_sta, 4) as strings
        "focalmech": np.array([0.0, 0.0, 0.0], dtype=np.float64),  # placeholder for prediction
        "mag": ev_mag,
    }


# Global variables for workers
_inventory = None
_taup_model = None
_catalog_df = None

def worker_init(catalog_path, inventory_path, velocity_model):
    global _inventory, _taup_model, _catalog_df
    # Suppress warnings in workers
    warnings.filterwarnings("ignore", category=UserWarning)
    
    _catalog_df = load_catalog(catalog_path)
    _inventory = read_inventory(inventory_path)
    _taup_model = TauPyModel(model=velocity_model)

def worker_process(ev_folder):
    try:
        result = process_single_event(ev_folder, _catalog_df, _inventory, _taup_model)
        return os.path.basename(ev_folder), result
    except Exception as e:
        print(f"  ⚠ Event {os.path.basename(ev_folder)}: Failed completely -> {e}")
        return os.path.basename(ev_folder), None

def main():
    print("=" * 70)
    print("  FocoNet Embedding Pipeline — Batch Processing (Parallel)")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n📂 Output directory: {OUTPUT_DIR}")
    
    event_folders = sorted(glob.glob(os.path.join(WAVEFORMS_DIR, "*")))
    event_folders = [f for f in event_folders if os.path.isdir(f)]
    print(f"📡 Found {len(event_folders)} event folders in waveforms/\n")
    
    import concurrent.futures

    combined_dict = {}
    success_count = 0
    fail_count = 0
    event_key = 1
    
    print(f"🚀 Starting parallel processing...")
    
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=os.cpu_count(),
        initializer=worker_init,
        initargs=(CATALOG_PATH, INVENTORY_PATH, VELOCITY_MODEL)
    ) as executor:
        
        future_to_ev = {executor.submit(worker_process, ev): ev for ev in event_folders}
        
        # We want to keep them sorted, so we can just wait for them in order, or process as they complete
        # To maintain exact ordering in output dictionary, let's process them in the original order.
        
    for i, ev_folder in enumerate(event_folders):
        event_id = os.path.basename(ev_folder)
        # Find the future for this folder
        future = [f for f, ev in future_to_ev.items() if ev == ev_folder][0]
        
        print(f"[{i+1:3d}/{len(event_folders)}] Processing {event_id}...", end=" ")
        
        _, result = future.result()

        if result is not None:
            n_sta = result["polarities"].shape[0]
            print(f"✅ {n_sta} stations")

            individual_path = os.path.join(OUTPUT_DIR, f"{event_id}_token.npy")
            np.save(individual_path, {event_id: result})

            combined_dict[str(event_key)] = result
            event_key += 1
            success_count += 1
        else:
            print("❌ Failed or skipped")
            fail_count += 1

    combined_path = os.path.join(OUTPUT_DIR, "Nepal_dataset.npy")
    np.save(combined_path, combined_dict)

    print("\n" + "=" * 70)
    print("  Processing Complete!")
    print("=" * 70)
    print(f"\n  ✅ Successfully processed: {success_count} events")
    print(f"  ❌ Failed/skipped:         {fail_count} events")
    print(f"  📁 Individual NPY files:   {OUTPUT_DIR}/<event>_token.npy")
    print(f"  📦 Combined dataset:       {combined_path}")
    print(f"\n  Combined dataset contains {len(combined_dict)} events")

    if combined_dict:
        sta_counts = [combined_dict[k]["polarities"].shape[0] for k in combined_dict]
        print(f"  Station counts: min={min(sta_counts)}, max={max(sta_counts)}, "
              f"mean={np.mean(sta_counts):.1f}, median={np.median(sta_counts):.1f}")

    print(f"\n  To use for prediction, update FocoNet_Full/config.py:")
    print(f"    DEV_DIR = '{OUTPUT_DIR}/'")
    print(f"    DEV_DATA = DEV_DIR + 'Nepal_dataset.npy'")
    print()


if __name__ == "__main__":
    main()
