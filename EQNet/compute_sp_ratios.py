"""
compute_sp_ratios.py
─────────────────────
Computes S/P amplitude ratios and SNR.

P and S arrival times come from PhaseNet picks (picks_phasenet_plus.csv).
TauPy IASP91 is used as fallback where PhaseNet found no S pick.

Processing chain per waveform:
  1. Detrend (demean + linear)
  2. Taper (5%, cosine)
  3. Remove instrument response (output=VEL, water_level=60)
  4. Bandpass filter (0.5–4 Hz, 4 corners, zerophase=True)
  5. Measure amplitudes:
       Noise  : t_P - 5.0s  to  t_P - 2.0s   on HHZ  (RMS)
       P      : t_P - 0.5s  to  t_P + 2.0s   on HHZ  (peak)
       S      : t_S - 0.2s  to  t_S + 3.0s   on max(HH1, HH2) (peak)
  6. ln(S/P) and ln(SNR)

Inputs
------
  geometry_polarity_final.csv  : from build_features.py
  picks_phasenet_plus.csv      : PhaseNet picks (P and S)
  waveforms/                   : event subfolders with per-station mseed
  XQ_inventory.xml             : for instrument response removal

Output
------
  sp_ratios.csv

Usage
-----
  python compute_sp_ratios.py
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
from glob import glob
from collections import defaultdict

from obspy import read, read_inventory, UTCDateTime
from obspy.taup import TauPyModel
from obspy.geodetics import kilometers2degrees

warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
FEATURES_CSV    = "geometry_polarity_final.csv"
PHASENET_CSV    = "picks_phasenet_plus.csv"
WAVEFORMS_DIR   = "waveforms"
INVENTORY_PATH  = "XQ_inventory.xml"
OUTPUT_PATH     = "sp_ratios.csv"

VELOCITY_MODEL  = "iasp91"

# Frequency band
FREQ_MIN, FREQ_MAX = 0.5, 4.0

# Windows relative to phase arrival (seconds)
NOISE_START, NOISE_END   = -5.0, -2.0
P_START,     P_END       = -0.5, +2.0
S_START,     S_END       = -0.2, +3.0

# Channels
Z_CHANNELS = ["HHZ", "BHZ", "EHZ"]
H_CHANNELS = ["HH1", "HH2", "BH1", "BH2", "EH1", "EH2"]

EPSILON = 1e-9
# ──────────────────────────────────────────────


def build_phasenet_lookup(phasenet_csv):
    """
    Build lookup: (foldername, station) -> (best_p_time, best_s_time)

    Dedup strategy:
      P: prefer HHZ channel, then highest score
      S: prefer HH1/HH2 channel, then highest score
    Physics check: S must come after P.
    """
    pk = pd.read_csv(phasenet_csv)
    pk['station']  = pk['station_id'].str.split('.').str[1]
    pk['channel']  = pk['file_name'].str.extract(r'\.\.([\w]+)\.mseed')
    pk['phase_time'] = pd.to_datetime(pk['phase_time'])

    # Channel rank for dedup
    p_rank = {'HHZ': 0, 'BHZ': 1, 'EHZ': 2,
              'HH1': 3, 'HH2': 3, 'BH1': 3, 'BH2': 3}
    s_rank = {'HH1': 0, 'HH2': 0, 'BH1': 0, 'BH2': 0,
              'HHZ': 1, 'BHZ': 2}

    pk_p = pk[pk['phase_type'] == 'P'].copy()
    pk_s = pk[pk['phase_type'] == 'S'].copy()

    pk_p['ch_rank'] = pk_p['channel'].map(p_rank).fillna(9).astype(int)
    pk_s['ch_rank'] = pk_s['channel'].map(s_rank).fillna(9).astype(int)

    # Sort: channel rank first, then score descending
    pk_p = pk_p.sort_values(['foldername', 'station', 'ch_rank', 'phase_score'],
                             ascending=[True, True, True, False])
    pk_s = pk_s.sort_values(['foldername', 'station', 'ch_rank', 'phase_score'],
                             ascending=[True, True, True, False])

    best_p = pk_p.drop_duplicates(subset=['foldername', 'station'])
    best_s = pk_s.drop_duplicates(subset=['foldername', 'station'])

    # Build lookup dict
    p_lookup = {(r['foldername'], r['station']): r['phase_time']
                for _, r in best_p.iterrows()}
    s_lookup = {(r['foldername'], r['station']): r['phase_time']
                for _, r in best_s.iterrows()}

    # Physics check: drop S picks that arrive before P
    bad = 0
    for key in list(s_lookup.keys()):
        if key in p_lookup:
            p_t = pd.Timestamp(p_lookup[key])
            s_t = pd.Timestamp(s_lookup[key])
            if s_t <= p_t:
                del s_lookup[key]
                bad += 1

    print(f"  PhaseNet P picks: {len(p_lookup)}")
    print(f"  PhaseNet S picks: {len(s_lookup)}  (dropped {bad} S<=P)")

    return p_lookup, s_lookup


def load_channel_traces(folder_path, sta_code):
    """Load all channel traces for one station. Returns dict: channel->trace"""
    ch_traces = {}
    for fpath in glob(os.path.join(folder_path, f"XQ.{sta_code}..*.mseed")):
        fname = os.path.basename(fpath)
        m = re.match(r'XQ\.[^.]+\.\.([\w]+)\.mseed', fname)
        if m:
            try:
                st = read(fpath)
                ch_traces[m.group(1)] = st[0]
            except Exception:
                pass
    return ch_traces


def preprocess(trace, inventory):
    """Detrend → taper → remove response → bandpass. Returns trace or None."""
    try:
        tr = trace.copy()
        tr.detrend('demean')
        tr.detrend('linear')
        tr.taper(max_percentage=0.05, type='cosine')
        tr.remove_response(inventory=inventory, output='VEL', water_level=60)
        tr.filter('bandpass', freqmin=FREQ_MIN, freqmax=FREQ_MAX,
                  corners=4, zerophase=True)
        return tr
    except Exception:
        return None


def window_amp(trace, t0_utc, win_start, win_end, mode='peak'):
    """Extract amplitude from time window. Returns None if outside trace."""
    try:
        tr = trace.copy().trim(t0_utc + win_start, t0_utc + win_end)
        if len(tr.data) == 0:
            return None
        if mode == 'peak':
            return float(np.max(np.abs(tr.data)))
        else:  # rms
            return float(np.sqrt(np.mean(tr.data ** 2)))
    except Exception:
        return None


def get_taup_s(ev_depth_km, dist_km, taup_model):
    """Theoretical S travel time via TauPy. Returns seconds or None."""
    try:
        arrivals = taup_model.get_travel_times(
            source_depth_in_km=ev_depth_km,
            distance_in_degree=kilometers2degrees(dist_km),
            phase_list=['S', 'Sn', 'Sg', 's']
        )
        return arrivals[0].time if arrivals else None
    except Exception:
        return None


def process_pair(row, folder_path, inventory, taup_model,
                 p_lookup, s_lookup):
    """Compute S/P and SNR for one event-station pair."""

    sta    = row['station']
    folder = row['event_folder']
    key    = (folder, sta)

    result = {
        'event_folder': folder,
        'station':      sta,
        'P_amp':        None,
        'S_amp':        None,
        'noise_rms':    None,
        'ln_SP':        None,
        'ln_SNR':       None,
        's_source':     None,
        'flag':         None,
    }

    # ── P arrival time ──
    # Use PhaseNet P if available, else use pick_time from features CSV
    if key in p_lookup:
        p_utc = UTCDateTime(str(p_lookup[key]))
    else:
        p_utc = UTCDateTime(str(row['pick_time']))

    # ── Load and preprocess vertical channel ──
    ch_traces = load_channel_traces(folder_path, sta)
    if not ch_traces:
        result['flag'] = 'no_waveform_files'
        return result

    z_trace = None
    for ch in Z_CHANNELS:
        if ch in ch_traces:
            z_trace = preprocess(ch_traces[ch], inventory)
            if z_trace is not None:
                break

    if z_trace is None:
        result['flag'] = 'response_removal_failed'
        return result

    # ── Noise window ──
    noise_rms = window_amp(z_trace, p_utc, NOISE_START, NOISE_END, mode='rms')
    if noise_rms is None:
        result['flag'] = 'noise_window_outside_trace'
        return result

    # ── P amplitude window ──
    P_amp = window_amp(z_trace, p_utc, P_START, P_END, mode='peak')
    if P_amp is None:
        result['flag'] = 'p_window_outside_trace'
        return result

    result['noise_rms'] = round(noise_rms, 12)
    result['P_amp']     = round(P_amp, 12)

    # SNR always computable once we have P and noise
    snr = P_amp / (noise_rms + EPSILON)
    result['ln_SNR'] = round(float(np.log(snr + EPSILON)), 6)

    # ── S arrival time ──
    s_utc   = None
    s_source = None

    if key in s_lookup:
        s_utc    = UTCDateTime(str(s_lookup[key]))
        s_source = 'phasenet'
    else:
        # Fallback: TauPy theoretical S
        tstr = folder.split('_')[0]
        try:
            origin_utc = UTCDateTime(
                int(tstr[0:4]), int(tstr[4:6]), int(tstr[6:8]),
                int(tstr[9:11]), int(tstr[11:13]), int(tstr[13:15])
            )
            s_travel = get_taup_s(
                float(row['event_depth_km']),
                float(row['dist_km']),
                taup_model
            )
            if s_travel is not None:
                s_utc    = origin_utc + s_travel
                s_source = 'taup'
        except Exception:
            pass

    if s_utc is None:
        result['flag']     = 'no_s_arrival'
        result['s_source'] = 'none'
        return result

    result['s_source'] = s_source

    # ── S amplitude window on horizontals ──
    s_amps = []
    for ch in H_CHANNELS:
        if ch in ch_traces:
            h_tr = preprocess(ch_traces[ch], inventory)
            if h_tr is not None:
                amp = window_amp(h_tr, s_utc, S_START, S_END, mode='peak')
                if amp is not None:
                    s_amps.append(amp)

    if not s_amps:
        result['flag'] = 'no_horizontal_channel'
        return result

    S_amp = max(s_amps)
    result['S_amp'] = round(S_amp, 12)

    sp_ratio = S_amp / (P_amp + EPSILON)
    result['ln_SP'] = round(float(np.log(sp_ratio + EPSILON)), 6)
    result['flag']  = 'ok'

    return result


def main():
    print("\n── Loading data ──")
    features  = pd.read_csv(FEATURES_CSV)
    inventory = read_inventory(INVENTORY_PATH)
    print(f"  Feature rows: {len(features)}")

    print("\n── Building PhaseNet pick lookup ──")
    p_lookup, s_lookup = build_phasenet_lookup(PHASENET_CSV)

    print("\n── Loading TauPy IASP91 (S fallback) ──")
    taup_model = TauPyModel(model=VELOCITY_MODEL)

    print("\n── Processing event-station pairs ──")
    results = []
    folders = sorted(features['event_folder'].unique())
    total   = len(folders)

    for i, folder in enumerate(folders, 1):
        folder_path = os.path.join(WAVEFORMS_DIR, folder)
        if not os.path.isdir(folder_path):
            print(f"  [{i}/{total}] {folder} — folder not found, skip")
            continue

        ev_rows = features[features['event_folder'] == folder]
        ok = fail = 0

        for _, row in ev_rows.iterrows():
            res = process_pair(row, folder_path, inventory,
                               taup_model, p_lookup, s_lookup)
            results.append(res)
            if res['flag'] == 'ok':
                ok += 1
            else:
                fail += 1

        print(f"  [{i}/{total}] {folder}  ok={ok}  fail={fail}")

    # ── Assemble and save ──
    df = pd.DataFrame(results)

    print(f"\n── Summary ──")
    print(f"  Total rows: {len(df)}")
    print(f"\n  Flag counts:")
    print(df['flag'].value_counts().to_string())
    print(f"\n  S source counts:")
    print(df['s_source'].value_counts().to_string())
    print(f"\n  ln_SP stats:")
    print(df['ln_SP'].dropna().describe().to_string())
    print(f"\n  ln_SNR stats:")
    print(df['ln_SNR'].dropna().describe().to_string())

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}  shape={df.shape}\n")


if __name__ == "__main__":
    main()
