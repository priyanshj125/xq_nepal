# --- Cell 2 ---
import zipfile

with zipfile.ZipFile('waveforms.zip', 'r') as zip_ref:
    zip_ref.extractall('.')

with zipfile.ZipFile('inventory.zip', 'r') as zip_ref:
    zip_ref.extractall('.')

print('Unzipped waveforms.zip and inventory.zip')

# --- Cell 3 ---
pip install obspy

# --- Cell 4 ---
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch
import warnings
warnings.filterwarnings('ignore')

from obspy import read, read_inventory, read_events, UTCDateTime
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
from obspy.taup import TauPyModel

# ── Paths — adjust if your folder is named differently ──
BASE_DIR  = '.'                          # folder where you run this notebook
WAVE_DIR  = os.path.join(BASE_DIR, 'waveforms')
INV_PATH  = os.path.join(BASE_DIR, 'inventory', 'XQ_inventory.xml')
CAT_PATH  = os.path.join(BASE_DIR, 'catalog_ISC_summary.csv')

print('ObsPy imported successfully')
print(f'Waveform directory : {WAVE_DIR}')
print(f'Inventory file     : {INV_PATH}')
print(f'Catalog CSV        : {CAT_PATH}')

# --- Cell 6 ---
# ── Load catalog ──
df = pd.read_csv(CAT_PATH)
df['time'] = pd.to_datetime(df['time'])
df['year'] = df['time'].dt.year
df['month'] = df['time'].dt.to_period('M')

# Keep only events that have waveforms
downloaded = set(os.listdir(WAVE_DIR))
def has_waveform(row):
    t = pd.Timestamp(row['time'])
    label = t.strftime('%Y%m%dT%H%M%S')
    return any(d.startswith(label) for d in downloaded)

df['has_waveform'] = df.apply(has_waveform, axis=1)
df_wave = df[df['has_waveform']].copy().reset_index(drop=True)

print(f'Total catalog events        : {len(df)}')
print(f'Events with waveforms       : {len(df_wave)}')
print(f'Magnitude range             : {df_wave.magnitude.min():.1f} – {df_wave.magnitude.max():.1f}')
print(f'Depth range                 : {df_wave.depth_km.min():.1f} – {df_wave.depth_km.max():.1f} km')
df_wave.head()

# --- Cell 7 ---
# ── Load station inventory ──
inv = read_inventory(INV_PATH)

stations = []
for net in inv:
    for sta in net:
        stations.append({
            'code'      : sta.code,
            'latitude'  : sta.latitude,
            'longitude' : sta.longitude,
            'elevation' : sta.elevation,
            'start'     : str(sta.start_date),
            'end'       : str(sta.end_date)
        })
df_sta = pd.DataFrame(stations)
print(f'Total stations: {len(df_sta)}')
df_sta

# --- Cell 9 ---
fig = plt.figure(figsize=(16, 9))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
fig.suptitle('XQ Dataset — Catalog Analytics', fontsize=14,
             fontweight='bold', y=1.01)

BG  = '#f8f9fa'
for ax in [fig.add_subplot(gs[r,c]) for r in range(2) for c in range(3)]:
    ax.set_facecolor(BG)

ax00 = fig.add_subplot(gs[0,0]); ax00.set_facecolor(BG)
ax01 = fig.add_subplot(gs[0,1]); ax01.set_facecolor(BG)
ax02 = fig.add_subplot(gs[0,2]); ax02.set_facecolor(BG)
ax10 = fig.add_subplot(gs[1,0]); ax10.set_facecolor(BG)
ax11 = fig.add_subplot(gs[1,1]); ax11.set_facecolor(BG)
ax12 = fig.add_subplot(gs[1,2]); ax12.set_facecolor(BG)

# 3.1 Magnitude histogram
ax00.hist(df_wave['magnitude'], bins=22, color='#3b82f6',
          edgecolor='white', linewidth=0.5, rwidth=0.85)
ax00.axvline(df_wave['magnitude'].mean(), color='#ef4444', linewidth=1.5,
             linestyle='--', label=f'μ = {df_wave["magnitude"].mean():.2f}')
ax00.set_xlabel('Magnitude'); ax00.set_ylabel('Count')
ax00.set_title('Magnitude Distribution')
ax00.legend()

# 3.2 Depth histogram
ax01.hist(df_wave['depth_km'], bins=22, color='#f97316',
          edgecolor='white', linewidth=0.5, rwidth=0.85)
ax01.axvline(df_wave['depth_km'].median(), color='#7c3aed', linewidth=1.5,
             linestyle='--', label=f'median = {df_wave["depth_km"].median():.0f} km')
ax01.set_xlabel('Depth (km)'); ax01.set_ylabel('Count')
ax01.set_title('Depth Distribution')
ax01.legend()

# 3.3 Events per month
monthly = df_wave.groupby('month').size()
bars = ax02.bar(range(len(monthly)), monthly.values,
                color='#10b981', edgecolor='white', linewidth=0.5, width=0.7)
ax02.set_xticks(range(len(monthly)))
ax02.set_xticklabels([str(m) for m in monthly.index], rotation=45, ha='right', fontsize=7.5)
ax02.set_ylabel('Count'); ax02.set_title('Events per Month')
# annotate peak
peak_idx = monthly.values.argmax()
ax02.text(peak_idx, monthly.values[peak_idx] + 0.3,
          str(monthly.values[peak_idx]), ha='center', fontsize=8, color='#065f46')

# 3.4 Magnitude vs Depth — colour-coded by magnitude
sc = ax10.scatter(df_wave['magnitude'], df_wave['depth_km'],
                  c=df_wave['magnitude'], cmap='plasma',
                  s=35, alpha=0.75, edgecolors='white', linewidths=0.3)
ax10.invert_yaxis()
ax10.set_xlabel('Magnitude'); ax10.set_ylabel('Depth (km)')
ax10.set_title('Magnitude vs Depth')
plt.colorbar(sc, ax=ax10, label='Magnitude', shrink=0.8)

# 3.5 Cumulative event count
df_sorted = df_wave.sort_values('time').reset_index(drop=True)
# shade pre-/post-mainshock
ms_time = df_sorted.loc[df_sorted['magnitude'].idxmax(), 'time']
ax11.fill_betweenx([0, len(df_sorted)],
                   df_sorted['time'].min(), ms_time,
                   color='#bfdbfe', alpha=0.4, label='Pre-mainshock')
ax11.fill_betweenx([0, len(df_sorted)],
                   ms_time, df_sorted['time'].max(),
                   color='#fecaca', alpha=0.4, label='Post-mainshock')
ax11.plot(df_sorted['time'], range(1, len(df_sorted)+1),
          color='#1e40af', linewidth=1.8)
ax11.axvline(ms_time, color='#dc2626', linewidth=1.2, linestyle='--', label='Mainshock')
ax11.set_xlabel('Date'); ax11.set_ylabel('Cumulative Events')
ax11.set_title('Cumulative Event Count')
ax11.tick_params(axis='x', rotation=25, labelsize=8)
ax11.legend(fontsize=8)

# 3.6 Magnitude vs Time — coloured by depth
depth_norm = Normalize(vmin=df_sorted['depth_km'].min(),
                        vmax=df_sorted['depth_km'].max())
sc2 = ax12.scatter(df_sorted['time'], df_sorted['magnitude'],
                   c=df_sorted['depth_km'], cmap='viridis',
                   s=18, alpha=0.8, norm=depth_norm)
ax12.axvline(ms_time, color='#dc2626', linewidth=1.2, linestyle='--', label='Mainshock')
ax12.set_xlabel('Date'); ax12.set_ylabel('Magnitude')
ax12.set_title('Magnitude vs Time  (colour = depth)')
ax12.tick_params(axis='x', rotation=25, labelsize=8)
ax12.legend(fontsize=8)
plt.colorbar(sc2, ax=ax12, label='Depth (km)', shrink=0.8)

plt.savefig('catalog_analytics.png')
plt.show()


# --- Cell 11 ---
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle('XQ Dataset — Catalog Analytics', fontsize=13, fontweight='bold')

# 3.1 Magnitude histogram
axes[0,0].hist(df_wave['magnitude'], bins=20, color='steelblue', edgecolor='black', linewidth=0.5)
axes[0,0].set_xlabel('Magnitude')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title('Magnitude Distribution')
axes[0,0].axvline(df_wave['magnitude'].mean(), color='red', linestyle='--', label=f'Mean={df_wave["magnitude"].mean():.1f}')
axes[0,0].legend(fontsize=8)

# 3.2 Depth histogram
axes[0,1].hist(df_wave['depth_km'], bins=20, color='tomato', edgecolor='black', linewidth=0.5)
axes[0,1].set_xlabel('Depth (km)')
axes[0,1].set_ylabel('Count')
axes[0,1].set_title('Depth Distribution')

# 3.3 Events per month
monthly = df_wave.groupby('month').size()
axes[0,2].bar(range(len(monthly)), monthly.values, color='seagreen', edgecolor='black', linewidth=0.5)
axes[0,2].set_xticks(range(len(monthly)))
axes[0,2].set_xticklabels([str(m) for m in monthly.index], rotation=45, fontsize=7)
axes[0,2].set_ylabel('Count')
axes[0,2].set_title('Events per Month')

# 3.4 Magnitude vs Depth scatter
axes[1,0].scatter(df_wave['magnitude'], df_wave['depth_km'],
                  alpha=0.6, edgecolors='gray', linewidths=0.3, color='purple', s=30)
axes[1,0].set_xlabel('Magnitude')
axes[1,0].set_ylabel('Depth (km)')
axes[1,0].set_title('Magnitude vs Depth')
axes[1,0].invert_yaxis()
axes[1,0].grid(True, alpha=0.3)

# 3.5 Cumulative event count
df_sorted = df_wave.sort_values('time').reset_index(drop=True)
axes[1,1].plot(df_sorted['time'], range(1, len(df_sorted)+1), color='black', linewidth=1.5)
axes[1,1].set_xlabel('Date')
axes[1,1].set_ylabel('Cumulative Events')
axes[1,1].set_title('Cumulative Event Count')
axes[1,1].tick_params(axis='x', rotation=30)
axes[1,1].grid(True, alpha=0.3)

# 3.6 Magnitude vs Time
axes[1,2].scatter(df_sorted['time'], df_sorted['magnitude'],
                  c=df_sorted['depth_km'], cmap='viridis',
                  s=20, alpha=0.7, edgecolors='none')
axes[1,2].set_xlabel('Date')
axes[1,2].set_ylabel('Magnitude')
axes[1,2].set_title('Magnitude vs Time (color = depth)')
axes[1,2].tick_params(axis='x', rotation=30)
axes[1,2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('catalog_analytics_alt.png', dpi=150)
plt.show()

# --- Cell 13 ---
# Gutenberg-Richter: log10(N) = a - b*M
mag_bins = np.arange(df_wave['magnitude'].min(), df_wave['magnitude'].max() + 0.1, 0.1)
N = np.array([np.sum(df_wave['magnitude'] >= m) for m in mag_bins])
N_log = np.log10(N + 1e-10)

# Fit b-value (linear regression on linear part)
mask = (mag_bins >= 4.0) & (N > 0)
coeffs = np.polyfit(mag_bins[mask], N_log[mask], 1)
b_value = -coeffs[0]
a_value = coeffs[1]

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(mag_bins, N_log, color='black', s=20, zorder=3, label='Observed')
fit_line = a_value + coeffs[0] * mag_bins
ax.plot(mag_bins, fit_line, 'r--', linewidth=1.5, label=f'G-R fit: b = {b_value:.2f}')
ax.set_xlabel('Magnitude')
ax.set_ylabel('log$_{10}$(N ≥ M)')
ax.set_title('Gutenberg-Richter Relation — XQ Dataset')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('gutenberg_richter.png', dpi=150)
plt.show()
print(f'b-value : {b_value:.3f}  (typical crustal seismicity: 0.8–1.2)')
print(f'a-value : {a_value:.3f}')

# --- Cell 15 ---
def compute_azimuthal_gap(ev_lat, ev_lon, inv):
    azimuths = []
    for net in inv:
        for sta in net:
            _, az, _ = gps2dist_azimuth(ev_lat, ev_lon, sta.latitude, sta.longitude)
            azimuths.append(az % 360)
    if len(azimuths) < 2:
        return 360.0
    azimuths = sorted(azimuths)
    gaps = [azimuths[i+1] - azimuths[i] for i in range(len(azimuths)-1)]
    gaps.append(360 - azimuths[-1] + azimuths[0])
    return max(gaps)

print('Computing azimuthal gaps ...')
df_wave['az_gap'] = df_wave.apply(
    lambda row: compute_azimuthal_gap(row['latitude'], row['longitude'], inv), axis=1
)

# Count stations per event from waveform files
def count_stations(row):
    t = pd.Timestamp(row['time'])
    label = t.strftime('%Y%m%dT%H%M%S')
    for d in os.listdir(WAVE_DIR):
        if d.startswith(label):
            files = os.listdir(os.path.join(WAVE_DIR, d))
            stas = set(f.split('.')[1] for f in files if f.endswith('.mseed') and f.count('.')==4)
            return len(stas)
    return 0

df_wave['n_stations'] = df_wave.apply(count_stations, axis=1)

# Quality flag
def quality(row):
    if row['az_gap'] < 90 and row['n_stations'] >= 10:  return 'Excellent'
    elif row['az_gap'] < 180 and row['n_stations'] >= 6: return 'Good'
    elif row['az_gap'] < 270:                            return 'Poor'
    else:                                                return 'Unusable'

df_wave['quality'] = df_wave.apply(quality, axis=1)

print(df_wave[['time','magnitude','az_gap','n_stations','quality']].to_string())

# --- Cell 16 ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Station Coverage per Event', fontsize=12, fontweight='bold')

# Azimuthal gap histogram
colors = {'Excellent':'#2ecc71','Good':'#3498db','Poor':'#e67e22','Unusable':'#e74c3c'}
for q, grp in df_wave.groupby('quality'):
    axes[0].hist(grp['az_gap'], bins=15, alpha=0.7, label=q, color=colors.get(q,'gray'))
axes[0].axvline(180, color='red', linestyle='--', linewidth=1, label='180° threshold')
axes[0].set_xlabel('Azimuthal Gap (°)')
axes[0].set_ylabel('Count')
axes[0].set_title('Azimuthal Gap Distribution')
axes[0].legend(fontsize=8)

# Station count histogram
axes[1].hist(df_wave['n_stations'], bins=15, color='steelblue', edgecolor='black', linewidth=0.5)
axes[1].axvline(6, color='red', linestyle='--', label='Min 6 stations')
axes[1].set_xlabel('Number of Stations')
axes[1].set_ylabel('Count')
axes[1].set_title('Stations per Event')
axes[1].legend(fontsize=8)

# Quality pie chart
q_counts = df_wave['quality'].value_counts()
axes[2].pie(q_counts.values, labels=q_counts.index,
            colors=[colors.get(q,'gray') for q in q_counts.index],
            autopct='%1.0f%%', startangle=90)
axes[2].set_title('Event Quality for FM Work')

plt.tight_layout()
plt.savefig('azimuthal_gap_analysis.png', dpi=150)
plt.show()

good_events = df_wave[df_wave['quality'].isin(['Excellent','Good'])]
print(f'\nEvents usable for focal mechanism: {len(good_events)} / {len(df_wave)}')

# --- Cell 18 ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Earthquake Cross-Sections', fontsize=12, fontweight='bold')

norm = Normalize(vmin=df_wave['magnitude'].min(), vmax=df_wave['magnitude'].max())
cmap = cm.YlOrRd

# Longitude vs Depth
sc1 = axes[0].scatter(df_wave['longitude'], df_wave['depth_km'],
                       c=df_wave['magnitude'], cmap=cmap, norm=norm,
                       s=df_wave['magnitude']**2 * 3, alpha=0.7, edgecolors='gray', linewidths=0.3)
axes[0].invert_yaxis()
axes[0].set_xlabel('Longitude (°E)')
axes[0].set_ylabel('Depth (km)')
axes[0].set_title('E–W Cross-Section (Longitude vs Depth)')
axes[0].grid(True, alpha=0.3)
plt.colorbar(sc1, ax=axes[0], label='Magnitude')

# Latitude vs Depth
sc2 = axes[1].scatter(df_wave['latitude'], df_wave['depth_km'],
                       c=df_wave['magnitude'], cmap=cmap, norm=norm,
                       s=df_wave['magnitude']**2 * 3, alpha=0.7, edgecolors='gray', linewidths=0.3)
axes[1].invert_yaxis()
axes[1].set_xlabel('Latitude (°N)')
axes[1].set_ylabel('Depth (km)')
axes[1].set_title('N–S Cross-Section (Latitude vs Depth)')
axes[1].grid(True, alpha=0.3)
plt.colorbar(sc2, ax=axes[1], label='Magnitude')

plt.tight_layout()
plt.savefig('cross_sections.png', dpi=150)
plt.show()

# --- Cell 20 ---
# Plot 3-component waveform for the largest event
largest = df_wave.loc[df_wave['magnitude'].idxmax()]
t_label = pd.Timestamp(largest['time']).strftime('%Y%m%dT%H%M%S')

# Find its directory
evt_dir = None
for d in os.listdir(WAVE_DIR):
    if d.startswith(t_label):
        evt_dir = os.path.join(WAVE_DIR, d)
        break

if evt_dir:
    # Pick one station — first alphabetically
    mseed_files = sorted([f for f in os.listdir(evt_dir) if f.endswith('.mseed') and f.count('.')==4])
    stations_in_event = sorted(set(f.split('.')[1] for f in mseed_files))
    pick_sta = stations_in_event[0]
    print(f'Event  : {t_label}  M{largest["magnitude"]:.1f}')
    print(f'Station: {pick_sta}')

    fig, axes = plt.subplots(3, 1, figsize=(13, 7), sharex=True)
    fig.suptitle(f'3-Component Waveform — {t_label} M{largest["magnitude"]:.1f} | Station {pick_sta}',
                 fontsize=11, fontweight='bold')

    channels = ['HHZ', 'HH1', 'HH2']
    colors_ch = ['steelblue', 'seagreen', 'tomato']

    for ax, ch, col in zip(axes, channels, colors_ch):
        fname = f'XQ.{pick_sta}..{ch}.mseed'
        fpath = os.path.join(evt_dir, fname)
        if os.path.exists(fpath):
            st = read(fpath)
            tr = st[0]
            times = tr.times(reftime=UTCDateTime(largest['time']))
            ax.plot(times, tr.data, color=col, linewidth=0.6)
            ax.set_ylabel(ch, fontsize=9)
            ax.axvline(0, color='red', linestyle='--', linewidth=0.8, label='OT')
            ax.grid(True, alpha=0.2)
        else:
            ax.text(0.5, 0.5, f'{ch} not found', transform=ax.transAxes, ha='center')

    axes[-1].set_xlabel('Time relative to Origin Time (s)')
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('waveform_example.png', dpi=150)
    plt.show()
else:
    print('Event directory not found')

# --- Cell 22 ---
# Epicentral distance from each event to each station
dist_records = []
for _, ev in df_wave.iterrows():
    for _, sta in df_sta.iterrows():
        dist_m, _, _ = gps2dist_azimuth(ev['latitude'], ev['longitude'],
                                         sta['latitude'], sta['longitude'])
        dist_records.append({'event_mag': ev['magnitude'], 'dist_km': dist_m/1000})

df_dist = pd.DataFrame(dist_records)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Epicentral Distance Analysis', fontsize=12, fontweight='bold')

axes[0].hist(df_dist['dist_km'], bins=40, color='steelblue', edgecolor='black', linewidth=0.3)
axes[0].set_xlabel('Epicentral Distance (km)')
axes[0].set_ylabel('Count')
axes[0].set_title('Distribution of Event–Station Distances')
axes[0].grid(True, alpha=0.3)

axes[1].scatter(df_dist['dist_km'], df_dist['event_mag'],
                alpha=0.3, s=5, color='black')
axes[1].set_xlabel('Epicentral Distance (km)')
axes[1].set_ylabel('Magnitude')
axes[1].set_title('Magnitude vs Distance')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('epicentral_distances.png', dpi=150)
plt.show()
print(f'Min distance : {df_dist["dist_km"].min():.1f} km')
print(f'Max distance : {df_dist["dist_km"].max():.1f} km')
print(f'Mean distance: {df_dist["dist_km"].mean():.1f} km')

# --- Cell 24 ---
# Estimate SNR: signal window (0–60s after OT) vs noise window (−30s to 0s)
def estimate_snr(evt_dir, station, channel='HHZ', ot_ref=None):
    fname = f'XQ.{station}..{channel}.mseed'
    fpath = os.path.join(evt_dir, fname)
    if not os.path.exists(fpath):
        return None
    try:
        st = read(fpath)
        tr = st[0]
        times = tr.times(reftime=UTCDateTime(ot_ref))
        data  = tr.data.astype(float)
        noise  = data[(times >= -30) & (times < 0)]
        signal = data[(times >= 0)  & (times < 60)]
        if len(noise) < 10 or len(signal) < 10:
            return None
        snr = np.sqrt(np.mean(signal**2)) / (np.sqrt(np.mean(noise**2)) + 1e-10)
        return snr
    except:
        return None

snr_records = []
for _, ev in df_wave.iterrows():
    t_label = pd.Timestamp(ev['time']).strftime('%Y%m%dT%H%M%S')
    evt_dir = None
    for d in os.listdir(WAVE_DIR):
        if d.startswith(t_label):
            evt_dir = os.path.join(WAVE_DIR, d)
            break
    if not evt_dir:
        continue
    for sta in df_sta['code']:
        snr = estimate_snr(evt_dir, sta, ot_ref=ev['time'])
        if snr:
            snr_records.append({'magnitude': ev['magnitude'], 'station': sta, 'snr': snr, 'snr_db': 20*np.log10(snr+1e-10)})

df_snr = pd.DataFrame(snr_records)
if not df_snr.empty:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Signal-to-Noise Ratio Analysis', fontsize=12, fontweight='bold')

    axes[0].hist(df_snr['snr_db'], bins=30, color='darkgreen', edgecolor='black', linewidth=0.3)
    axes[0].axvline(10, color='red', linestyle='--', label='SNR = 10 dB threshold')
    axes[0].set_xlabel('SNR (dB)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('SNR Distribution (HHZ)')
    axes[0].legend(fontsize=8)

    axes[1].scatter(df_snr['magnitude'], df_snr['snr_db'], alpha=0.4, s=15, color='black')
    axes[1].axhline(10, color='red', linestyle='--', label='10 dB threshold')
    axes[1].set_xlabel('Magnitude')
    axes[1].set_ylabel('SNR (dB)')
    axes[1].set_title('SNR vs Magnitude')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('snr_analysis.png', dpi=150)
    plt.show()
    print(f'Mean SNR : {df_snr["snr_db"].mean():.1f} dB')
    print(f'% above 10 dB : {100*(df_snr["snr_db"]>10).mean():.1f}%')

# --- Cell 26 ---
summary = df_wave[['time','latitude','longitude','depth_km','magnitude','az_gap','n_stations','quality']].copy()
summary = summary.sort_values('magnitude', ascending=False).reset_index(drop=True)

print('='*90)
print('EVENTS USABLE FOR FOCAL MECHANISM (Good or Excellent quality)')
print('='*90)
good = summary[summary['quality'].isin(['Excellent','Good'])]
print(good.to_string(index=False))
print(f'\nTotal usable events: {len(good)} / {len(summary)}')

# Save to CSV
good.to_csv('events_for_FM.csv', index=False)
print('Saved → events_for_FM.csv')

# --- Cell 28 ---
# ── CLEAN COMPLETE MAP CODE ──────────────────────────────────────────────
# Drop this cell in place of your existing Section 2 cell

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as mpe
import matplotlib.ticker as mticker
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import matplotlib.font_manager as fm

# ── Font (Linux-safe) ─────────────────────────────────────────────────────
_preferred = ['Nimbus Sans', 'Liberation Sans', 'DejaVu Sans', 'Arial']
_available  = {f.name for f in fm.fontManager.ttflist}
_font       = next((f for f in _preferred if f in _available), 'DejaVu Sans')

plt.rcParams.update({
    'font.family'         : 'sans-serif',
    'font.sans-serif'     : [_font, 'DejaVu Sans'],
    'mathtext.fontset'    : 'dejavusans',
    'font.size'           : 10,
    'axes.labelsize'      : 10,
    'axes.titlesize'      : 11,
    'axes.titleweight'    : 'bold',
    'xtick.labelsize'     : 9,
    'ytick.labelsize'     : 9,
    'xtick.direction'     : 'in',
    'ytick.direction'     : 'in',
    'xtick.top'           : True,
    'ytick.right'         : True,
    'xtick.minor.visible' : True,
    'ytick.minor.visible' : True,
    'figure.dpi'          : 150,
    'savefig.dpi'         : 300,
    'savefig.bbox'        : 'tight',
    'savefig.pad_inches'  : 0.08,
})

# ── Region extent ─────────────────────────────────────────────────────────
lon_c = df_wave['longitude'].mean()
lat_c = df_wave['latitude'].mean()
ext   = [lon_c-3.8, lon_c+3.8, lat_c-2.6, lat_c+2.6]
proj  = ccrs.PlateCarree()

# ── Figure ────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(13, 9))
ax  = fig.add_axes([0.06, 0.06, 0.78, 0.88], projection=proj)
ax.set_extent(ext, crs=proj)

# ── Base layers ───────────────────────────────────────────────────────────
ax.add_feature(cfeature.NaturalEarthFeature(
    'physical', 'land', '10m', facecolor='#EDE8DF', edgecolor='none', zorder=0))
ax.add_feature(cfeature.NaturalEarthFeature(
    'physical', 'ocean', '10m', facecolor='#C9DDE8', edgecolor='none', zorder=0))
ax.add_feature(cfeature.NaturalEarthFeature(
    'physical', 'lakes', '10m',
    facecolor='#C9DDE8', edgecolor='#8EB4C4', linewidth=0.3, zorder=1))
ax.add_feature(cfeature.NaturalEarthFeature(
    'physical', 'rivers_lake_centerlines', '10m',
    facecolor='none', edgecolor='#8EB4C4', linewidth=0.4, zorder=1))
ax.add_feature(cfeature.NaturalEarthFeature(
    'cultural', 'admin_0_countries', '10m',
    facecolor='none', edgecolor='#666', linewidth=0.7, zorder=2))
ax.add_feature(cfeature.NaturalEarthFeature(
    'cultural', 'admin_1_states_provinces_lines', '10m',
    facecolor='none', edgecolor='#bbb', linewidth=0.3,
    linestyle='--', zorder=2))

# ── Fault traces ──────────────────────────────────────────────────────────
mft_lon = np.array([80.0, 81.5, 83.0, 84.5, 85.8, 87.0, 88.0])
mft_lat = np.array([28.2, 27.9, 27.7, 27.5, 27.4, 27.2, 26.8])
ax.plot(mft_lon, mft_lat, color='#990000', linewidth=1.4, linestyle='-',
        transform=proj, zorder=5, label='MFT')
ax.plot(mft_lon, mft_lat + 0.6, color='#cc4400', linewidth=0.9,
        linestyle='--', transform=proj, zorder=5, label='MCT')

# ── Epicentres — FIXED small sizes ────────────────────────────────────────
norm_d = Normalize(vmin=0, vmax=40)
sizes  = 3 ** (df_wave['magnitude'] - 2.5)   # M4≈6, M5≈18, M6≈52, M7≈155

sc = ax.scatter(
    df_wave['longitude'], df_wave['latitude'],
    c=df_wave['depth_km'].clip(0, 40), cmap='RdYlBu_r', norm=norm_d,
    s=sizes, alpha=0.85,
    edgecolors='#333', linewidths=0.3,
    transform=proj, zorder=6)

# ── Mainshock ─────────────────────────────────────────────────────────────
ms = df_wave.loc[df_wave['magnitude'].idxmax()]
ax.scatter(ms['longitude'], ms['latitude'],
           marker='*', s=320, color='#FF2200', edgecolors='#800',
           linewidths=0.6, transform=proj, zorder=8,
           label=f'Gorkha Mw {ms["magnitude"]:.1f}')
ax.text(ms['longitude']+0.12, ms['latitude']+0.15,
        f'Mw {ms["magnitude"]:.1f}\n25 Apr 2015',
        fontsize=7, color='#880000', fontweight='bold',
        transform=proj, zorder=9,
        path_effects=[mpe.withStroke(linewidth=2.2, foreground='white')])

# ── Stations ──────────────────────────────────────────────────────────────
ax.scatter(df_sta['longitude'], df_sta['latitude'],
           marker='^', s=45, color='#0D3B66', edgecolors='white',
           linewidths=0.6, transform=proj, zorder=9, label='XQ stations')
for _, r in df_sta.iterrows():
    ax.text(r['longitude']+0.07, r['latitude']+0.06, r['code'],
            fontsize=5.5, color='#0D3B66', fontweight='bold',
            transform=proj, zorder=10,
            path_effects=[mpe.withStroke(linewidth=1.8, foreground='white')])

# ── Cities ────────────────────────────────────────────────────────────────
for name, (lo, la) in {'Kathmandu':(85.316,27.717),
                        'Pokhara'  :(83.994,28.209),
                        'Gorkha'   :(84.630,28.000)}.items():
    ax.scatter(lo, la, marker='s', s=18, color='#222',
               zorder=11, transform=proj)
    ax.text(lo+0.08, la-0.13, name, fontsize=7, color='#111',
            transform=proj, zorder=12,
            path_effects=[mpe.withStroke(linewidth=2, foreground='white')])

# ── Gridlines ─────────────────────────────────────────────────────────────
gl = ax.gridlines(crs=proj, draw_labels=True,
                  linewidth=0.35, color='gray', alpha=0.4, linestyle='--')
gl.top_labels   = False
gl.right_labels = False
gl.xformatter   = LongitudeFormatter()
gl.yformatter   = LatitudeFormatter()
gl.xlabel_style = {'size': 9}
gl.ylabel_style = {'size': 9}
gl.xlocator     = mticker.MultipleLocator(1.0)
gl.ylocator     = mticker.MultipleLocator(1.0)

# ── Depth colourbar ───────────────────────────────────────────────────────
cax1 = fig.add_axes([0.857, 0.42, 0.012, 0.38])
cb   = fig.colorbar(sc, cax=cax1)
cb.set_label('Depth (km)', fontsize=9, labelpad=4)
cb.ax.tick_params(labelsize=8, direction='in', length=3)
cb.ax.invert_yaxis()

# ── Magnitude scale legend ────────────────────────────────────────────────
leg_ax = fig.add_axes([0.852, 0.09, 0.12, 0.28])
leg_ax.axis('off')
leg_ax.set_xlim(0, 1); leg_ax.set_ylim(0, 1)
for i, mag in enumerate([4, 5, 6, 7]):
    s = 3 ** (mag - 2.5)        # same formula as scatter
    leg_ax.scatter(0.25, 0.82 - i*0.22, s=s*2.5,
                   color='#aaa', edgecolors='#333', linewidths=0.4)
    leg_ax.text(0.50, 0.82 - i*0.22, f'M {mag}',
                va='center', fontsize=8.5, color='#222')
leg_ax.set_title('Magnitude', fontsize=8.5, pad=4, loc='left', color='#222')

# ── Regional inset (upper-left) ───────────────────────────────────────────
ax_in = fig.add_axes([0.065, 0.70, 0.13, 0.15], projection=proj)
ax_in.set_extent([65, 100, 18, 40], crs=proj)
ax_in.add_feature(cfeature.LAND,      facecolor='#EDE8DF', zorder=0)
ax_in.add_feature(cfeature.OCEAN,     facecolor='#C9DDE8', zorder=0)
ax_in.add_feature(cfeature.COASTLINE, linewidth=0.35, edgecolor='#666')
ax_in.add_feature(cfeature.BORDERS,   linewidth=0.25, edgecolor='#999')
ax_in.add_patch(Rectangle(
    (ext[0], ext[2]), ext[1]-ext[0], ext[3]-ext[2],
    linewidth=1.0, edgecolor='red', facecolor='red', alpha=0.2,
    transform=proj, zorder=5))
ax_in.set_xticks([]); ax_in.set_yticks([])
ax_in.spines['geo'].set_edgecolor('#555')
ax_in.spines['geo'].set_linewidth(0.6)
ax_in.set_title('Regional context', fontsize=6.5, pad=2, color='#333')

# ── Main legend (faults + stations + mainshock) ───────────────────────────
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, labels, loc='lower left', fontsize=8,
          framealpha=0.93, edgecolor='#ccc',
          handlelength=1.6, borderpad=0.8, labelspacing=0.5)

# ── Scale bar ─────────────────────────────────────────────────────────────
lon0 = ext[0] + 0.3
lat0 = ext[2] + 0.28
ax.plot([lon0, lon0+1.0], [lat0, lat0], 'k-', linewidth=2.2,
        transform=proj, zorder=12)
ax.plot([lon0, lon0], [lat0-0.04, lat0+0.04], 'k-', linewidth=1.5,
        transform=proj, zorder=12)
ax.plot([lon0+1.0, lon0+1.0], [lat0-0.04, lat0+0.04], 'k-', linewidth=1.5,
        transform=proj, zorder=12)
ax.text(lon0+0.5, lat0+0.09, '~111 km', ha='center', fontsize=7.5,
        transform=proj, zorder=12,
        path_effects=[mpe.withStroke(linewidth=2, foreground='white')])

# ── Title ─────────────────────────────────────────────────────────────────
ax.set_title(
    'XQ Namaste Seismic Network — Epicentre Distribution and Station Coverage\n'
    'Nepal Earthquake Sequence 2015–2016  ·  colour encodes hypocentre depth',
    fontsize=10, pad=8)

plt.savefig('map_stations_epicenters.png')
plt.show()

# --- Cell 29 ---


