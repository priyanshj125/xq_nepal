import pygmt
import pandas as pd
import numpy as np

# Mock data
df_wave = pd.DataFrame({
    'longitude': [85.3, 86.0],
    'latitude': [27.7, 28.0],
    'depth_km': [15, 20],
    'magnitude': [5.0, 6.0]
})
df_sta = pd.DataFrame({
    'code': ['STA1', 'STA2'],
    'longitude': [85.0, 86.2],
    'latitude': [27.5, 28.2]
})

fig = pygmt.Figure()
fig.coast(region=[81.5, 89.1, 25.1, 30.3], projection="M15c", land="lightgray", water="lightblue", borders="1/0.5p,black", shorelines="1/0.5p,black")
fig.plot(x=df_wave['longitude'], y=df_wave['latitude'], style="c0.2c", color=df_wave['depth_km'], cmap="jet", pen="black")
fig.plot(x=df_sta['longitude'], y=df_sta['latitude'], style="t0.3c", color="blue", pen="black")
fig.savefig("test_map.png")
print("PyGMT map saved")
