import json

with open('XQ_Namaste_Analysis (2).ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Cell 4: Add pygmt import, remove cartopy
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code' and 'import matplotlib.pyplot as plt' in ''.join(cell['source']):
        source = ''.join(cell['source'])
        if 'import pygmt' not in source:
            source = source.replace('import matplotlib.pyplot as plt', 'import matplotlib.pyplot as plt\nimport pygmt')
        cell['source'] = [line + '\n' for line in source.split('\n')]
        
    # Find cell 9 (analytics)
    if cell['cell_type'] == 'code' and 'fig = plt.figure(figsize=(16, 9))' in ''.join(cell['source']) and 'gs  = gridspec.GridSpec(2, 3' in ''.join(cell['source']):
        # Replace the 2x3 grid with separate plots
        new_source = """# 3.1 Magnitude histogram
plt.figure(figsize=(6, 4))
plt.hist(df_wave['magnitude'], bins=22, color='#3b82f6', edgecolor='white', linewidth=0.5, rwidth=0.85)
plt.axvline(df_wave['magnitude'].mean(), color='#ef4444', linewidth=1.5, linestyle='--', label=f'μ = {df_wave["magnitude"].mean():.2f}')
plt.xlabel('Magnitude'); plt.ylabel('Count'); plt.title('Magnitude Distribution')
plt.legend(); plt.show()

# 3.2 Depth histogram
plt.figure(figsize=(6, 4))
plt.hist(df_wave['depth_km'], bins=22, color='#f97316', edgecolor='white', linewidth=0.5, rwidth=0.85)
plt.axvline(df_wave['depth_km'].median(), color='#7c3aed', linewidth=1.5, linestyle='--', label=f'median = {df_wave["depth_km"].median():.0f} km')
plt.xlabel('Depth (km)'); plt.ylabel('Count'); plt.title('Depth Distribution')
plt.legend(); plt.show()

# 3.3 Events per month
monthly = df_wave.groupby('month').size()
plt.figure(figsize=(6, 4))
bars = plt.bar(range(len(monthly)), monthly.values, color='#10b981', edgecolor='white', linewidth=0.5, width=0.7)
plt.xticks(range(len(monthly)), [str(m) for m in monthly.index], rotation=45, ha='right', fontsize=7.5)
plt.ylabel('Count'); plt.title('Events per Month')
peak_idx = monthly.values.argmax()
plt.text(peak_idx, monthly.values[peak_idx] + 0.3, str(monthly.values[peak_idx]), ha='center', fontsize=8, color='#065f46')
plt.show()

# 3.4 Magnitude vs Depth
plt.figure(figsize=(6, 4))
sc = plt.scatter(df_wave['magnitude'], df_wave['depth_km'], c=df_wave['magnitude'], cmap='plasma', s=35, alpha=0.75, edgecolors='white', linewidths=0.3)
plt.gca().invert_yaxis()
plt.xlabel('Magnitude'); plt.ylabel('Depth (km)'); plt.title('Magnitude vs Depth')
plt.colorbar(sc, label='Magnitude')
plt.show()

# 3.5 Cumulative event count
df_sorted = df_wave.sort_values('time').reset_index(drop=True)
ms_time = df_sorted.loc[df_sorted['magnitude'].idxmax(), 'time']
plt.figure(figsize=(6, 4))
plt.fill_betweenx([0, len(df_sorted)], df_sorted['time'].min(), ms_time, color='#bfdbfe', alpha=0.4, label='Pre-mainshock')
plt.fill_betweenx([0, len(df_sorted)], ms_time, df_sorted['time'].max(), color='#fecaca', alpha=0.4, label='Post-mainshock')
plt.plot(df_sorted['time'], range(1, len(df_sorted)+1), color='#1e40af', linewidth=1.8)
plt.axvline(ms_time, color='#dc2626', linewidth=1.2, linestyle='--', label='Mainshock')
plt.xlabel('Date'); plt.ylabel('Cumulative Events'); plt.title('Cumulative Event Count')
plt.xticks(rotation=25)
plt.legend()
plt.show()

# 3.6 Magnitude vs Time
from matplotlib.colors import Normalize
depth_norm = Normalize(vmin=df_sorted['depth_km'].min(), vmax=df_sorted['depth_km'].max())
plt.figure(figsize=(6, 4))
sc2 = plt.scatter(df_sorted['time'], df_sorted['magnitude'], c=df_sorted['depth_km'], cmap='viridis', s=18, alpha=0.8, norm=depth_norm)
plt.axvline(ms_time, color='#dc2626', linewidth=1.2, linestyle='--', label='Mainshock')
plt.xlabel('Date'); plt.ylabel('Magnitude'); plt.title('Magnitude vs Time (colour = depth)')
plt.xticks(rotation=25)
plt.legend()
plt.colorbar(sc2, label='Depth (km)')
plt.show()
"""
        cell['source'] = [line + '\n' for line in new_source.split('\n')]
        cell['outputs'] = []

    # Find cell 11 (analytics alternative)
    if cell['cell_type'] == 'code' and "fig, axes = plt.subplots(2, 3, figsize=(15, 8))" in ''.join(cell['source']):
        new_source = """# Alternative plots separated
# 3.1 Magnitude histogram
plt.figure(figsize=(6, 4))
plt.hist(df_wave['magnitude'], bins=20, color='steelblue', edgecolor='black', linewidth=0.5)
plt.xlabel('Magnitude'); plt.ylabel('Count'); plt.title('Magnitude Distribution')
plt.axvline(df_wave['magnitude'].mean(), color='red', linestyle='--', label=f'Mean={df_wave["magnitude"].mean():.1f}')
plt.legend(fontsize=8)
plt.show()

# 3.2 Depth histogram
plt.figure(figsize=(6, 4))
plt.hist(df_wave['depth_km'], bins=20, color='tomato', edgecolor='black', linewidth=0.5)
plt.xlabel('Depth (km)'); plt.ylabel('Count'); plt.title('Depth Distribution')
plt.show()

# 3.3 Events per month
monthly = df_wave.groupby('month').size()
plt.figure(figsize=(6, 4))
plt.bar(range(len(monthly)), monthly.values, color='seagreen', edgecolor='black', linewidth=0.5)
plt.xticks(range(len(monthly)), [str(m) for m in monthly.index], rotation=45, fontsize=7)
plt.ylabel('Count'); plt.title('Events per Month')
plt.show()

# 3.4 Magnitude vs Depth scatter
plt.figure(figsize=(6, 4))
plt.scatter(df_wave['magnitude'], df_wave['depth_km'], alpha=0.6, edgecolors='gray', linewidths=0.3, color='purple', s=30)
plt.xlabel('Magnitude'); plt.ylabel('Depth (km)'); plt.title('Magnitude vs Depth')
plt.gca().invert_yaxis(); plt.grid(True, alpha=0.3)
plt.show()

# 3.5 Cumulative event count
df_sorted = df_wave.sort_values('time').reset_index(drop=True)
plt.figure(figsize=(6, 4))
plt.plot(df_sorted['time'], range(1, len(df_sorted)+1), color='black', linewidth=1.5)
plt.xlabel('Date'); plt.ylabel('Cumulative Events'); plt.title('Cumulative Event Count')
plt.xticks(rotation=30); plt.grid(True, alpha=0.3)
plt.show()

# 3.6 Magnitude vs Time
plt.figure(figsize=(6, 4))
plt.scatter(df_sorted['time'], df_sorted['magnitude'], c=df_sorted['depth_km'], cmap='viridis', s=20, alpha=0.7, edgecolors='none')
plt.xlabel('Date'); plt.ylabel('Magnitude'); plt.title('Magnitude vs Time (color = depth)')
plt.xticks(rotation=30); plt.grid(True, alpha=0.3)
plt.show()
"""
        cell['source'] = [line + '\n' for line in new_source.split('\n')]
        cell['outputs'] = []

    # Find cell 16 (azimuthal gap)
    if cell['cell_type'] == 'code' and "fig, axes = plt.subplots(1, 3, figsize=(15, 5))" in ''.join(cell['source']):
        new_source = """# Azimuthal gap histogram
plt.figure(figsize=(6, 4))
colors = {'Excellent':'#2ecc71','Good':'#3498db','Poor':'#e67e22','Unusable':'#e74c3c'}
for q, grp in df_wave.groupby('quality'):
    plt.hist(grp['az_gap'], bins=15, alpha=0.7, label=q, color=colors.get(q,'gray'))
plt.axvline(180, color='red', linestyle='--', linewidth=1, label='180° threshold')
plt.xlabel('Azimuthal Gap (°)')
plt.ylabel('Count')
plt.title('Azimuthal Gap Distribution')
plt.legend(fontsize=8)
plt.show()

# Station count histogram
plt.figure(figsize=(6, 4))
plt.hist(df_wave['n_stations'], bins=15, color='steelblue', edgecolor='black', linewidth=0.5)
plt.axvline(6, color='red', linestyle='--', label='Min 6 stations')
plt.xlabel('Number of Stations')
plt.ylabel('Count')
plt.title('Stations per Event')
plt.legend(fontsize=8)
plt.show()

# Quality pie chart
plt.figure(figsize=(6, 4))
q_counts = df_wave['quality'].value_counts()
plt.pie(q_counts.values, labels=q_counts.index,
        colors=[colors.get(q,'gray') for q in q_counts.index],
        autopct='%1.0f%%', startangle=90)
plt.title('Event Quality for FM Work')
plt.show()

good_events = df_wave[df_wave['quality'].isin(['Excellent','Good'])]
print(f'\\nEvents usable for focal mechanism: {len(good_events)} / {len(df_wave)}')
"""
        cell['source'] = [line + '\n' for line in new_source.split('\n')]
        cell['outputs'] = []

    # Find cell 18 (cross sections)
    if cell['cell_type'] == 'code' and "fig, axes = plt.subplots(1, 2, figsize=(13, 5))" in ''.join(cell['source']):
        new_source = """import matplotlib.cm as cm
from matplotlib.colors import Normalize

norm = Normalize(vmin=df_wave['magnitude'].min(), vmax=df_wave['magnitude'].max())
cmap = cm.YlOrRd

# Longitude vs Depth
plt.figure(figsize=(6, 4))
sc1 = plt.scatter(df_wave['longitude'], df_wave['depth_km'],
                       c=df_wave['magnitude'], cmap=cmap, norm=norm,
                       s=df_wave['magnitude']**2 * 3, alpha=0.7, edgecolors='gray', linewidths=0.3)
plt.gca().invert_yaxis()
plt.xlabel('Longitude (°E)')
plt.ylabel('Depth (km)')
plt.title('E–W Cross-Section (Longitude vs Depth)')
plt.grid(True, alpha=0.3)
plt.colorbar(sc1, label='Magnitude')
plt.show()

# Latitude vs Depth
plt.figure(figsize=(6, 4))
sc2 = plt.scatter(df_wave['latitude'], df_wave['depth_km'],
                       c=df_wave['magnitude'], cmap=cmap, norm=norm,
                       s=df_wave['magnitude']**2 * 3, alpha=0.7, edgecolors='gray', linewidths=0.3)
plt.gca().invert_yaxis()
plt.xlabel('Latitude (°N)')
plt.ylabel('Depth (km)')
plt.title('N–S Cross-Section (Latitude vs Depth)')
plt.grid(True, alpha=0.3)
plt.colorbar(sc2, label='Magnitude')
plt.show()
"""
        cell['source'] = [line + '\n' for line in new_source.split('\n')]
        cell['outputs'] = []

    # Find cell 22 (epicentral distance)
    if cell['cell_type'] == 'code' and "df_dist = pd.DataFrame(dist_records)" in ''.join(cell['source']):
        new_source = ''.join(cell['source'])
        new_source = new_source.replace("fig, axes = plt.subplots(1, 2, figsize=(12, 5))\nfig.suptitle('Epicentral Distance Analysis', fontsize=12, fontweight='bold')\n\naxes[0]", "plt.figure(figsize=(6, 4))\nplt")
        new_source = new_source.replace("axes[0].", "plt.")
        new_source = new_source.replace("axes[1].", "plt.")
        new_source = new_source.replace("plt.grid(True, alpha=0.3)\n\nplt.scatter", "plt.grid(True, alpha=0.3)\nplt.show()\n\nplt.figure(figsize=(6, 4))\nplt.scatter")
        new_source = new_source.replace("plt.tight_layout()\nplt.savefig('epicentral_distances.png', dpi=150)\nplt.show()", "plt.show()")
        cell['source'] = [line + '\n' for line in new_source.split('\n')]
        cell['outputs'] = []

    # Find cell 24 (SNR)
    if cell['cell_type'] == 'code' and "df_snr = pd.DataFrame(snr_records)" in ''.join(cell['source']):
        new_source = ''.join(cell['source'])
        new_source = new_source.replace("fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n    fig.suptitle('Signal-to-Noise Ratio Analysis', fontsize=12, fontweight='bold')\n\n    axes[0]", "plt.figure(figsize=(6, 4))\n    plt")
        new_source = new_source.replace("axes[0].", "plt.")
        new_source = new_source.replace("axes[1].", "plt.")
        new_source = new_source.replace("plt.legend(fontsize=8)\n\n    plt.scatter", "plt.legend(fontsize=8)\n    plt.show()\n\n    plt.figure(figsize=(6, 4))\n    plt.scatter")
        new_source = new_source.replace("plt.tight_layout()\n    plt.savefig('snr_analysis.png', dpi=150)\n    plt.show()", "plt.show()")
        cell['source'] = [line + '\n' for line in new_source.split('\n')]
        cell['outputs'] = []

    # Find cell 28 (Cartopy map)
    if cell['cell_type'] == 'code' and "import cartopy.crs as ccrs" in ''.join(cell['source']):
        new_source = """# ── CLEAN COMPLETE MAP CODE ──────────────────────────────────────────────
import pygmt
import pandas as pd
import numpy as np

# Region extent
lon_c = df_wave['longitude'].mean()
lat_c = df_wave['latitude'].mean()
region = [lon_c-3.8, lon_c+3.8, lat_c-2.6, lat_c+2.6]

# Create Figure
fig = pygmt.Figure()

# Plot base map with coastlines, borders, rivers, lakes
fig.coast(
    region=region,
    projection="M15c",  # Mercator projection
    land="#EDE8DF",
    water="#C9DDE8",
    shorelines="1/0.5p,gray",
    borders="1/0.5p,gray",
    rivers="a/0.4p,#8EB4C4",
    frame=["a1f0.5", "WSne+tXQ Namaste Seismic Network"]
)

# Fault traces
mft_lon = [80.0, 81.5, 83.0, 84.5, 85.8, 87.0, 88.0]
mft_lat = [28.2, 27.9, 27.7, 27.5, 27.4, 27.2, 26.8]
mct_lat = [lat + 0.6 for lat in mft_lat]

fig.plot(x=mft_lon, y=mft_lat, pen="1.4p,#990000", label="MFT")
fig.plot(x=mft_lon, y=mct_lat, pen="0.9p,#cc4400,-", label="MCT")

# Epicentres (color by depth, size by magnitude)
# Map magnitudes to sizes (in cm)
sizes = 0.05 * (3 ** (df_wave['magnitude'] - 2.5)) 

# Create colormap for depth
pygmt.makecpt(cmap="RdYlBu", reverse=True, series=[0, 40, 5], background=True)

fig.plot(
    x=df_wave['longitude'],
    y=df_wave['latitude'],
    size=sizes,
    color=df_wave['depth_km'],
    cmap=True,
    style="c",
    pen="0.3p,#333333"
)

# Plot mainshock
ms = df_wave.loc[df_wave['magnitude'].idxmax()]
fig.plot(
    x=[ms['longitude']],
    y=[ms['latitude']],
    style="a1.0c",  # star
    color="#FF2200",
    pen="0.6p,#880000",
    label=f"Gorkha Mw {ms['magnitude']:.1f}"
)

# Text for mainshock
fig.text(
    x=[ms['longitude'] + 0.12],
    y=[ms['latitude'] + 0.15],
    text=[f"Mw {ms['magnitude']:.1f}\\n25 Apr 2015"],
    font="7p,Helvetica-Bold,#880000",
    justify="LB",
    fill="white@20"
)

# Stations
fig.plot(
    x=df_sta['longitude'],
    y=df_sta['latitude'],
    style="t0.4c",  # triangle
    color="#0D3B66",
    pen="0.6p,white",
    label="XQ stations"
)

# Station labels
fig.text(
    x=df_sta['longitude'] + 0.07,
    y=df_sta['latitude'] + 0.06,
    text=df_sta['code'].tolist(),
    font="5.5p,Helvetica-Bold,#0D3B66",
    justify="LB",
    fill="white@20"
)

# Cities
cities = {
    'Kathmandu': (85.316, 27.717),
    'Pokhara': (83.994, 28.209),
    'Gorkha': (84.630, 28.000)
}
for name, (lo, la) in cities.items():
    fig.plot(x=[lo], y=[la], style="s0.2c", color="#222222")
    fig.text(x=[lo+0.08], y=[la-0.13], text=[name], font="7p,Helvetica,#111111", justify="LT", fill="white@20")

# Colorbar for depth
fig.colorbar(frame=["x+lDepth (km)"], position="JMR+w6c/0.3c+o1c/0c")

# Legend
fig.legend(position="JBL+jBL+o0.2c/0.2c", box="+gwhite+p1p")

# Scale bar
fig.basemap(map_scale="jBR+c27+w100k+f+l")

# Display the map
fig.show()
"""
        cell['source'] = [line + '\n' for line in new_source.split('\n')]
        cell['outputs'] = []

with open('XQ_Namaste_Analysis_Updated.ipynb', 'w', encoding='utf-8') as out:
    json.dump(nb, out, indent=1)

print("Updated notebook created.")
