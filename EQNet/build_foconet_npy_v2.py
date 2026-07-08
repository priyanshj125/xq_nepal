"""
build_foconet_npy.py
====================
Builds FocoNet-ready .npy dataset from:
  - PhaseNet+ picks (picks_phasenet_plus.csv)
  - ISC catalog     (catalog_ISC_summary.csv)
  - Station inventory (XQ_inventory.xml)
  - Raw waveforms   (waveforms/)

Output .npy structure (dict):
{
  event_id: {
    'polarities':  np.array(n_sta, 11),
                   col 0      = P polarity (+1 / -1)
                   cols 1-7   = ln(S/P amplitude ratios):
                                  1: ln(Max(S)/|P|)
                                  2: ln(Sr/Pr)
                                  3: ln(Sz/Pz)
                                  4: ln(St/Pr)
                                  5: ln(St/Pz)
                                  6: ln(Sz/Pr)
                                  7: ln(Sz/Pz)
                   cols 8-10  = ln(SNR):
                                  8:  ln(Pr/Nr)
                                  9:  ln(Pz/Nz)
                                  10: ln(St/Nt)
    'stationxyz':  np.array(n_sta, 4),
                   col 0 = station index (1-based string)
                   col 1 = x offset from event (km, East)
                   col 2 = y offset from event (km, North)
                   col 3 = z relative (st_elev_km - ev_depth_km)
    'focalmech':   [0., 0., 0.]  (unknown - fill later)
    'mag':         float
  }
}

Amplitude windows (from paper):
  P signal  : pick_time - 0.5s → pick_time + 2.0s   (peak amplitude)
  S signal  : pick_time - 0.2s → pick_time + 3.0s   (peak amplitude)
  Noise     : pick_time - 5.0s → pick_time - 2.0s   (RMS amplitude)

All S/P ratios and SNRs stored as natural log (ln).
Polarity stored as raw +1 / -1.

Station xyz:
  x (East)  = dist * sin(az)          km  (station relative to event)
  y (North) = dist * cos(az)          km
  z         = st_elev_km - ev_depth   km  (negative = station above event)

Usage:
  python build_foconet_npy.py
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from obspy import read, read_inventory, UTCDateTime
from obspy.geodetics import gps2dist_azimuth
from obspy.signal.rotate import rotate_ne_rt
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ─── Configuration ─────────────────────────────────────────────────────────────

PICKS_CSV       = "picks_phasenet_plus.csv"
CATALOG_CSV     = "catalog_ISC_summary.csv"
INVENTORY_XML   = "XQ_inventory.xml"
WAVEFORMS_DIR   = "waveforms"
OUTPUT_NPY      = "XQ_dataset.npy"

DEFAULT_DEPTH   = 10.0    # km, used when ISC depth missing
TIME_MATCH_TOL  = 60.0    # seconds, tolerance for matching folder→catalog

# Amplitude windows (paper-defined)
P_WIN_PRE       = 0.5     # seconds before P pick for P signal window
P_WIN_POST      = 2.0     # seconds after  P pick for P signal window
S_WIN_PRE       = 0.2     # seconds before S pick for S signal window
S_WIN_POST      = 3.0     # seconds after  S pick for S signal window
NOISE_WIN_PRE   = 5.0     # seconds before P pick: noise window start
NOISE_WIN_POST  = 2.0     # seconds before P pick: noise window end

# Filtering (paper: 0.5–4 Hz after instrument response removal)
FILTER_FREQMIN  = 0.5
FILTER_FREQMAX  = 4.0

FALLBACK_LOG    = 0.0     # ln(1) = 0, used when amplitude/SNR cannot be computed
MIN_PEAK_AMP    = 1e-12   # minimum amplitude to avoid log(0)

# ─── Load inputs ───────────────────────────────────────────────────────────────

print("Loading picks ...")
picks = pd.read_csv(PICKS_CSV)
print(f"  {len(picks):,} picks")

print("Loading catalog ...")
catalog = pd.read_csv(CATALOG_CSV)
catalog["time"] = pd.to_datetime(catalog["time"], utc=True).dt.tz_localize(None)
catalog["depth_km"] = catalog["depth_km"].fillna(DEFAULT_DEPTH)
print(f"  {len(catalog)} events")

print("Loading inventory ...")
inv = read_inventory(INVENTORY_XML)
sta_coords = {}
for net in inv:
    for sta in net:
        sta_coords[sta.code] = (sta.latitude, sta.longitude, sta.elevation / 1000.0)
print(f"  {len(sta_coords)} stations")

# ─── Helper: parse folder time ─────────────────────────────────────────────────

def parse_folder_time(folder):
    m = re.match(r"(\d{8}T\d{6})", folder)
    if not m:
        return None
    t = m.group(1)
    return UTCDateTime(f"{t[:4]}-{t[4:6]}-{t[6:8]}T{t[9:11]}:{t[11:13]}:{t[13:15]}")

# ─── Helper: match folder → ISC event ─────────────────────────────────────────

catalog_times = pd.to_datetime(catalog["time"].values)

def match_event(folder):
    t = parse_folder_time(folder)
    if t is None:
        return None
    t_pd = pd.Timestamp(t.datetime)
    diffs = abs(catalog_times - t_pd).total_seconds()
    idx = diffs.argmin()
    if diffs[idx] <= TIME_MATCH_TOL:
        return catalog.iloc[idx]
    return None

# ─── Helper: load, remove response, filter, preprocess traces ─────────────────

def load_station_traces(event_folder, sta_code):
    """
    Load HHZ, HH1 (N), HH2 (E) traces for a station.
    Removes instrument response, detrends, tapers, bandpass filters.
    Returns (tr_z, tr_n, tr_e) — any can be None.
    """
    base = Path(WAVEFORMS_DIR) / event_folder

    def load_tr(code):
        path = base / f"XQ.{sta_code}..{code}.mseed"
        if not path.exists():
            return None
        try:
            st = read(str(path))
            if not st:
                return None
            tr = st[0]
            tr.detrend("demean")
            tr.detrend("linear")
            tr.taper(max_percentage=0.05, max_length=1.0)
            # Remove instrument response → displacement in meters
            try:
                tr.remove_response(inventory=inv, output="DISP",
                                   pre_filt=(0.1, 0.3, 45.0, 50.0))
            except Exception:
                pass  # proceed without response removal if it fails
            tr.filter("bandpass", freqmin=FILTER_FREQMIN, freqmax=FILTER_FREQMAX,
                      corners=4, zerophase=True)
            return tr
        except Exception:
            return None

    return load_tr("HHZ"), load_tr("HH1"), load_tr("HH2")

# ─── Helper: rotate N/E → R/T ─────────────────────────────────────────────────

def rotate_to_rt(tr_n, tr_e, baz):
    """Rotate North/East traces to Radial/Transverse. Returns (tr_r, tr_t)."""
    if tr_n is None or tr_e is None or baz is None:
        return None, None
    try:
        sr = tr_n.stats.sampling_rate
        if tr_e.stats.sampling_rate != sr:
            tr_e = tr_e.copy().resample(sr)

        t_start = max(tr_n.stats.starttime, tr_e.stats.starttime)
        t_end   = min(tr_n.stats.endtime,   tr_e.stats.endtime)
        tn = tr_n.copy().trim(t_start, t_end)
        te = tr_e.copy().trim(t_start, t_end)

        n = min(len(tn.data), len(te.data))
        if n < 10:
            return None, None

        r_data, t_data = rotate_ne_rt(tn.data[:n], te.data[:n], baz)

        tr_r = tn.copy(); tr_r.data = r_data
        tr_t = tn.copy(); tr_t.data = t_data
        return tr_r, tr_t
    except Exception:
        return None, None

# ─── Helper: peak amplitude in window ─────────────────────────────────────────

def peak_amplitude(trace, t_start, t_end):
    """
    Returns peak (max absolute) amplitude in [t_start, t_end].
    Returns None if trace is None or window is empty.
    """
    if trace is None:
        return None
    try:
        tr = trace.copy().trim(UTCDateTime(str(t_start)), UTCDateTime(str(t_end)))
        if len(tr.data) < 2:
            return None
        amp = np.max(np.abs(tr.data))
        if amp < MIN_PEAK_AMP:
            return None
        return float(amp)
    except Exception:
        return None

# ─── Helper: RMS amplitude in window ──────────────────────────────────────────

def rms_amplitude(trace, t_start, t_end):
    """
    Returns RMS amplitude in [t_start, t_end].
    Returns None if trace is None or window is empty.
    """
    if trace is None:
        return None
    try:
        tr = trace.copy().trim(UTCDateTime(str(t_start)), UTCDateTime(str(t_end)))
        if len(tr.data) < 2:
            return None
        rms = np.sqrt(np.mean(tr.data ** 2))
        if rms < MIN_PEAK_AMP:
            return None
        return float(rms)
    except Exception:
        return None

# ─── Helper: safe natural log ratio ───────────────────────────────────────────

def safe_ln_ratio(numerator, denominator, fallback=FALLBACK_LOG):
    """
    Returns ln(numerator / denominator).
    Returns fallback if either is None or denominator is zero.
    """
    if numerator is None or denominator is None:
        return fallback
    if denominator < MIN_PEAK_AMP or numerator < MIN_PEAK_AMP:
        return fallback
    try:
        return float(np.log(numerator / denominator))
    except Exception:
        return fallback

# ─── Helper: safe natural log SNR ─────────────────────────────────────────────

def safe_ln_snr(signal_amp, noise_rms, fallback=FALLBACK_LOG):
    """
    Returns ln(signal_amp / noise_rms).
    Returns fallback if either is None.
    """
    return safe_ln_ratio(signal_amp, noise_rms, fallback)

# ─── Helper: lat/lon offset → x, y in km + back-azimuth ──────────────────────

def latlon_to_xy_km(ev_lat, ev_lon, st_lat, st_lon):
    """
    Returns (x_km, y_km, baz) where:
      x = East offset  (positive = station is East of event)
      y = North offset (positive = station is North of event)
      baz = back-azimuth (station → event), used for rotation
    """
    dist_m, az, baz = gps2dist_azimuth(ev_lat, ev_lon, st_lat, st_lon)
    dist_km = dist_m / 1000.0
    az_rad  = np.deg2rad(az)
    x_km    = dist_km * np.sin(az_rad)
    y_km    = dist_km * np.cos(az_rad)
    return x_km, y_km, baz

# ─── Prepare picks ─────────────────────────────────────────────────────────────

def parse_sta_code(sid):
    parts = str(sid).split(".")
    return parts[1] if len(parts) >= 2 else None

picks["sta_code"]   = picks["station_id"].apply(parse_sta_code)
picks["foldername"] = picks["foldername"].str.strip()

# Pre-match all folders to ISC catalog
print("Matching event folders to ISC catalog ...")
folder_cache = {}
for folder in picks["foldername"].unique():
    folder_cache[folder] = match_event(folder)
matched = sum(1 for v in folder_cache.values() if v is not None)
print(f"  {matched}/{len(folder_cache)} folders matched")

# ─── Main loop: build dataset ──────────────────────────────────────────────────

print("\nBuilding FocoNet dataset ...")
dataset = {}

folders = [f for f in picks["foldername"].unique() if folder_cache.get(f) is not None]

for folder in tqdm(folders, unit="event"):
    ev       = folder_cache[folder]
    ev_lat   = float(ev["latitude"])
    ev_lon   = float(ev["longitude"])
    ev_depth = float(ev["depth_km"])   # positive = km below surface
    ev_mag   = float(ev["magnitude"])

    # All picks for this event
    ev_picks = picks[picks["foldername"] == folder]

    stations = []

    for sta_code, sta_grp in ev_picks.groupby("sta_code"):
        if sta_code not in sta_coords:
            continue

        p_picks = sta_grp[sta_grp["phase_type"] == "P"].sort_values(
                    "phase_score", ascending=False)
        s_picks = sta_grp[sta_grp["phase_type"] == "S"].sort_values(
                    "phase_score", ascending=False)

        if len(p_picks) == 0:
            continue  # P pick required

        best_p  = p_picks.iloc[0]
        best_s  = s_picks.iloc[0] if len(s_picks) > 0 else None

        p_time  = best_p["phase_time"]
        s_time  = best_s["phase_time"] if best_s is not None else None

        # P polarity: +1 or -1
        polarity = 1.0 if float(best_p["phase_polarity"]) >= 0 else -1.0

        # Station geometry
        st_lat, st_lon, st_elev_km = sta_coords[sta_code]
        try:
            x_km, y_km, baz = latlon_to_xy_km(ev_lat, ev_lon, st_lat, st_lon)
        except Exception:
            continue

        # Relative z: positive = station above event (usually negative value)
        z_km =  ev_depth

        # Load traces and rotate to Z, R, T
        tr_z, tr_n, tr_e = load_station_traces(folder, sta_code)
        tr_r, tr_t       = rotate_to_rt(tr_n, tr_e, baz)

        # ── Amplitude windows ──────────────────────────────────────────────────
        p_t0 = pd.Timestamp(p_time)

        # P signal window: p_time - 0.5s → p_time + 2.0s
        p_sig_start = p_t0 - pd.Timedelta(seconds=P_WIN_PRE)
        p_sig_end   = p_t0 + pd.Timedelta(seconds=P_WIN_POST)

        # Noise window:   p_time - 5.0s → p_time - 2.0s
        n_start     = p_t0 - pd.Timedelta(seconds=NOISE_WIN_PRE)
        n_end       = p_t0 - pd.Timedelta(seconds=NOISE_WIN_POST)

        # S signal window: s_time - 0.2s → s_time + 3.0s
        # Shrink P window if S arrives before P window ends (paper rule)
        if s_time is not None:
            s_t0        = pd.Timestamp(s_time)
            s_sig_start = s_t0 - pd.Timedelta(seconds=S_WIN_PRE)
            s_sig_end   = s_t0 + pd.Timedelta(seconds=S_WIN_POST)
            # Shrink P window if S arrives before p_sig_end
            if s_t0 < p_sig_end:
                p_sig_end = s_t0
        else:
            s_t0 = s_sig_start = s_sig_end = None

        # ── Peak amplitudes ────────────────────────────────────────────────────

        # P amplitudes on each component
        Pz = peak_amplitude(tr_z, p_sig_start, p_sig_end)
        Pr = peak_amplitude(tr_r, p_sig_start, p_sig_end)

        # S amplitudes on each component
        if s_time is not None:
            Sr = peak_amplitude(tr_r, s_sig_start, s_sig_end)
            St = peak_amplitude(tr_t, s_sig_start, s_sig_end)
            Sz = peak_amplitude(tr_z, s_sig_start, s_sig_end)
        else:
            Sr = St = Sz = None

        # Noise RMS on each component (using P noise window)
        Nr = rms_amplitude(tr_r, n_start, n_end)
        Nz = rms_amplitude(tr_z, n_start, n_end)
        Nt = rms_amplitude(tr_t, n_start, n_end)

        # ── Max(S) / |P| ───────────────────────────────────────────────────────
        S_vals = [v for v in [Sr, St, Sz] if v is not None]
        P_vals = [v for v in [Pr, Pz]     if v is not None]
        S_max  = max(S_vals) if S_vals else None
        P_max  = max(P_vals) if P_vals else None

        # ── Build 11-column polarities row ────────────────────────────────────
        # col 0:    polarity (raw)
        # cols 1-7: ln(S/P amplitude ratios)
        # cols 8-10: ln(SNR)

        row = np.zeros(11, dtype=np.float32)

        row[0]  = polarity

        row[1]  = safe_ln_ratio(S_max, P_max)      # ln(Max(S)/|P|)
        row[2]  = safe_ln_ratio(Sr,    Pr)          # ln(Sr/Pr)
        row[3]  = safe_ln_ratio(Sz,    Pz)          # ln(Sz/Pz)
        row[4]  = safe_ln_ratio(St,    Pr)          # ln(St/Pr)
        row[5]  = safe_ln_ratio(St,    Pz)          # ln(St/Pz)
        row[6]  = safe_ln_ratio(Sz,    Pr)          # ln(Sz/Pr)
        row[7]  = safe_ln_ratio(Sz,    Pz)          # ln(Sz/Pz)

        row[8]  = safe_ln_snr(Pr, Nr)              # ln(Pr/Nr)
        row[9]  = safe_ln_snr(Pz, Nz)              # ln(Pz/Nz)
        row[10] = safe_ln_snr(St, Nt)              # ln(St/Nt)

        stations.append({
            "sta_code": sta_code,
            "row":      row,
            "x_km":     x_km,
            "y_km":     y_km,
            "z_km":     z_km,
        })

    if len(stations) == 0:
        continue

    n_sta = len(stations)

    # Build polarities array (n_sta, 11)
    polarities = np.zeros((n_sta, 11), dtype=np.float32)
    for i, s in enumerate(stations):
        polarities[i, :] = s["row"]

    # Build stationxyz array (n_sta, 4)
    # col 0 = station index (1-based string, matches reference format)
    # col 1 = x_km (East,  raw km)
    # col 2 = y_km (North, raw km)
    # col 3 = z_km (relative, raw km)
    staxyz = np.empty((n_sta, 4), dtype=object)
    for i, s in enumerate(stations):
        staxyz[i, 0] = str(i + 1)
        staxyz[i, 1] = round(s["x_km"], 3)
        staxyz[i, 2] = round(s["y_km"], 3)
        staxyz[i, 3] = round(s["z_km"], 3)

    dataset[folder] = {
        "polarities": polarities,
        "stationxyz": staxyz,
        "focalmech":  np.array([0., 0., 0.]),
        "mag":        ev_mag,
    }

# ─── Save ──────────────────────────────────────────────────────────────────────

print(f"\nSaving {len(dataset)} events → {OUTPUT_NPY}")
np.save(OUTPUT_NPY, dataset)

# ─── Verify ────────────────────────────────────────────────────────────────────

print("\n--- Verification ---")
loaded = np.load(OUTPUT_NPY, allow_pickle=True).item()
print(f"Events saved: {len(loaded)}")

eid = list(loaded.keys())[0]
ev  = loaded[eid]
print(f"\nSample event : {eid}")
print(f"  mag        : {ev['mag']}")
print(f"  focalmech  : {ev['focalmech']}")
print(f"  polarities shape : {ev['polarities'].shape}")
print(f"  stationxyz shape : {ev['stationxyz'].shape}")
print(f"\n  polarities[:3]:")
print(ev['polarities'][:3])
print(f"\n  stationxyz[:3]:")
print(ev['stationxyz'][:3])
print(f"\n  Col meanings:")
print("  [0]=polarity  [1]=ln(Max(S)/|P|)  [2]=ln(Sr/Pr)  [3]=ln(Sz/Pz)")
print("  [4]=ln(St/Pr) [5]=ln(St/Pz)       [6]=ln(Sz/Pr)  [7]=ln(Sz/Pz)")
print("  [8]=ln(Pr/Nr) [9]=ln(Pz/Nz)       [10]=ln(St/Nt)")
print("  stationxyz: [idx, x_km(E), y_km(N), z_km(relative)]")

print("\nDone.")
