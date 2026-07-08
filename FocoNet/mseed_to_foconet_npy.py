import os
import glob
import numpy as np
import pandas as pd
from obspy import read, read_inventory, UTCDateTime
from obspy.geodetics import gps2dist_azimuth, kilometer2degrees
from obspy.taup import TauPyModel
import math

def load_catalog(csv_path):
    return pd.read_csv(csv_path)

def get_event_info(df, time_str):
    # Match by partial string since format might vary slightly
    row = df[df['time'].str.startswith(time_str[:16])]
    if len(row) == 0:
        raise ValueError(f"Event with time {time_str} not found in catalog")
    row = row.iloc[0]
    return {
        'lat': float(row['latitude']),
        'lon': float(row['longitude']),
        'depth_km': float(row['depth_km']) if pd.notna(row['depth_km']) else 10.0,
        'mag': float(row['magnitude']),
        'time': UTCDateTime(row['time'])
    }

def compute_station_position(ev_lat, ev_lon, ev_depth, sta_lat, sta_lon):
    dist_m, az, baz = gps2dist_azimuth(ev_lat, ev_lon, sta_lat, sta_lon)
    dist_km = dist_m / 1000.0
    
    az_rad = math.radians(az)
    # Easting (X) and Northing (Y)
    X = dist_km * math.sin(az_rad)
    Y = dist_km * math.cos(az_rad)
    
    return X, Y, ev_depth, dist_km, az, baz

def get_theoretical_arrivals(dist_deg, depth_km, model_name="iasp91"):
    model = TauPyModel(model=model_name)
    arrivals = model.get_travel_times(source_depth_in_km=depth_km,
                                      distance_in_degree=dist_deg,
                                      phase_list=["p", "P", "s", "S"])
    
    p_arr, s_arr = None, None
    for arr in arrivals:
        if p_arr is None and arr.name in ['p', 'P']:
            p_arr = arr.time
        if s_arr is None and arr.name in ['s', 'S']:
            s_arr = arr.time
    return p_arr, s_arr

def extract_station_features(st, p_time, s_time, baz):
    # Map channels to Z, N, E if they are 1, 2
    for tr in st:
        if tr.stats.channel.endswith('1'):
            tr.stats.channel = tr.stats.channel[:-1] + 'N'
        elif tr.stats.channel.endswith('2'):
            tr.stats.channel = tr.stats.channel[:-1] + 'E'
            
    # Try to rotate NE -> RT
    try:
        st.rotate('NE->RT', back_azimuth=baz)
    except Exception as e:
        print(f"Rotation failed: {e}")
        return None

    # Component references
    try:
        tr_z = st.select(component="Z")[0]
        tr_r = st.select(component="R")[0]
        tr_t = st.select(component="T")[0]
    except Exception as e:
        print(f"Missing components: {e}")
        return None

    sr = tr_z.stats.sampling_rate

    def get_max_amp(tr, start, end):
        try:
            slice_tr = tr.slice(start, end)
            if len(slice_tr.data) == 0:
                return 1e-9 # avoid log(0)
            return np.max(np.abs(slice_tr.data)) + 1e-9
        except:
            return 1e-9

    # Windows
    # Noise: -3.0 to -0.5 before P
    noise_start = p_time - 3.0
    noise_end = p_time - 0.5
    
    # P window: -0.5 to +1.0 around P
    p_win_start = p_time - 0.5
    p_win_end = p_time + 1.0
    
    # S window: -0.5 to +1.5 around S
    s_win_start = s_time - 0.5
    s_win_end = s_time + 1.5

    # Amplitudes
    P_z = get_max_amp(tr_z, p_win_start, p_win_end)
    P_r = get_max_amp(tr_r, p_win_start, p_win_end)
    P_t = get_max_amp(tr_t, p_win_start, p_win_end)
    
    S_z = get_max_amp(tr_z, s_win_start, s_win_end)
    S_r = get_max_amp(tr_r, s_win_start, s_win_end)
    S_t = get_max_amp(tr_t, s_win_start, s_win_end)
    
    N_z = get_max_amp(tr_z, noise_start, noise_end)
    N_r = get_max_amp(tr_r, noise_start, noise_end)
    N_t = get_max_amp(tr_t, noise_start, noise_end)

    # First motion polarity (approximate based on mean in first 0.1s after P)
    p_signal = tr_z.slice(p_time, p_time + 0.1).data
    noise_mean = np.mean(tr_z.slice(noise_start, noise_end).data) if len(tr_z.slice(noise_start, noise_end).data) > 0 else 0
    if len(p_signal) > 0:
        polarity = 1.0 if np.mean(p_signal) > noise_mean else -1.0
    else:
        polarity = 1.0
        
    abs_P_max = max(P_z, P_r, P_t)
    abs_S_max = max(S_z, S_r, S_t)

    # Features (11 columns)
    # 0: polarity
    # 1: max{S}/|P| (log)
    # 2: Sr/Pr (log)
    # 3: Sr/Pz (log)
    # 4: Sz/Pr (log)
    # 5: Sz/Pz (log)
    # 6: St/Pr (log)
    # 7: St/Pz (log)
    # 8: Pr/Nr (log)
    # 9: Pz/Nz (log)
    # 10: St/Nt (log)
    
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
    
    return feats

def process_event(event_id_str, time_str, waveforms_dir, catalog_path, inventory_path, output_path):
    print(f"Processing event {event_id_str}...")
    
    # 1. Load Metadata
    catalog = load_catalog(catalog_path)
    ev_info = get_event_info(catalog, time_str)
    inv = read_inventory(inventory_path)
    
    ev_time = ev_info['time']
    
    # 2. Find MSEED files for this event
    ev_dir = os.path.join(waveforms_dir, event_id_str)
    mseed_files = glob.glob(os.path.join(ev_dir, "*.mseed"))
    if not mseed_files:
        print(f"No waveforms found in {ev_dir}")
        return
        
    polarities = []
    stationxyz = []
    
    # Station index counter
    sta_idx = 1
    
    for mf in mseed_files:
        try:
            st = read(mf)
        except Exception as e:
            print(f"Could not read {mf}: {e}")
            continue
            
        # Group by station
        stations = list(set([tr.stats.station for tr in st]))
        
        for sta_code in stations:
            st_sta = st.select(station=sta_code).copy()
            if len(st_sta) < 3:
                continue # need 3 components
                
            # Get station coordinates from inventory
            try:
                coords = inv.get_coordinates(st_sta[0].id, datetime=ev_time)
            except Exception as e:
                print(f"Could not get coordinates for {sta_code}: {e}")
                continue
                
            sta_lat = coords['latitude']
            sta_lon = coords['longitude']
            
            # Geometry
            X, Y, ev_depth, dist_km, az, baz = compute_station_position(
                ev_info['lat'], ev_info['lon'], ev_info['depth_km'], sta_lat, sta_lon)
                
            dist_deg = kilometer2degrees(dist_km)
            
            # Travel times
            p_tt, s_tt = get_theoretical_arrivals(dist_deg, ev_depth)
            if p_tt is None or s_tt is None:
                continue
                
            p_time_abs = ev_time + p_tt
            s_time_abs = ev_time + s_tt
            
            # Features
            feats = extract_station_features(st_sta, p_time_abs, s_time_abs, baz)
            if feats is None:
                continue
                
            # Add to lists
            polarities.append(feats)
            
            # stationxyz requires string format <U32
            # cols: ID, X, Y, Z
            stationxyz.append([str(sta_idx), str(X), str(Y), str(ev_depth)])
            sta_idx += 1
            
    if len(polarities) == 0:
        print("No valid stations processed.")
        return
        
    polarities = np.array(polarities, dtype=np.float64)
    stationxyz = np.array(stationxyz, dtype='<U32')
    
    out_dict = {
        event_id_str: {
            'polarities': polarities,
            'stationxyz': stationxyz,
            'focalmech': np.array([0.0, 0.0, 0.0], dtype=np.float64),
            'mag': ev_info['mag']
        }
    }
    
    np.save(output_path, out_dict)
    print(f"Saved {output_path} with {len(polarities)} stations.")

if __name__ == "__main__":
    event_id = "20150721T180052_M3.6"
    time_str = "2015-07-21T18:00:52"
    
    base_dir = "/home/priyansh/Desktop/foco/FocoNet"
    waveforms_dir = os.path.join(base_dir, "waveforms")
    catalog_path = os.path.join(base_dir, "catalog_ISC_summary.csv")
    inventory_path = os.path.join(base_dir, "inventory", "XQ_inventory.xml")
    
    output_path = os.path.join(base_dir, "FocoNet_Full", f"{event_id}_token.npy")
    
    process_event(event_id, time_str, waveforms_dir, catalog_path, inventory_path, output_path)
