"""
this code is used to download XQ Namaste Network (2015–2017)
data from IRIS and USGS.

what we want to download:
  1. Station inventory for network XQ
  2. Earthquake catalog (USGS/IRIS) for the Nepal/Himalaya region mostly go with usgs becouse of the availability of the data.
  3. 3-component waveforms for each event from XQ stations

Run on your local machine:
    pip install obspy
    python download_namaste.py

Outputs of code should look like this if everything is working fine:
    ./inventory/       — StationXML files
    ./catalog/         — QuakeML catalog files (by year)
    ./waveforms/       — MiniSEED files per event
    ./catalog_summary.csv — CSV of all downloaded events
"""

import os
import time
import logging
import pandas as pd
from obspy import UTCDateTime, read_events, Catalog
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException, FDSNException
 
# ── CORRECTED PARAMETERS ──────────────────────────────────────────────────────
NETWORK       = "XQ"
START         = UTCDateTime("2015-06-15")   # 
MIN_MAG       = 2.5
LAT_MIN, LAT_MAX = 26.5, 28.8
LON_MIN, LON_MAX = 84.0, 87.0
WAVEFORM_PRE  = 30.0
WAVEFORM_POST = 120.0
CHANNEL       = "HH*"
SLEEP_SEC     = 0.5
 
BASE_DIR  = "."
CAT_DIR   = os.path.join(BASE_DIR, "catalog")
WAVE_DIR  = os.path.join(BASE_DIR, "waveforms")
INV_DIR   = os.path.join(BASE_DIR, "inventory")
for d in [CAT_DIR, WAVE_DIR, INV_DIR]:
    os.makedirs(d, exist_ok=True)
 
# ── LOGGING ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler("redownload.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)
 
# ── CLIENTS ───────────────────────────────────────────────────────────────────
client     = Client("IRIS")   # waveforms
cat_client = Client("ISC")    # catalog — ISC has local M2.5+ aftershocks
log.info("Clients ready: IRIS (waveforms) + ISC (catalog)")
 
# ══════════════════════════════════════════════════════════════════════════════
# STEP A — Inventory (skip if already downloaded)
# ══════════════════════════════════════════════════════════════════════════════
inv_path = os.path.join(INV_DIR, f"{NETWORK}_inventory.xml")
if os.path.exists(inv_path):
    log.info(f"Inventory already exists at {inv_path} — skipping.")
else:
    log.info("Downloading station inventory ...")
    inv = client.get_stations(
        network=NETWORK, starttime=START, endtime=END,
        channel=CHANNEL, level="response"
    )
    inv.write(inv_path, format="STATIONXML")
    log.info(f"Saved inventory → {inv_path}")
 
# ══════════════════════════════════════════════════════════════════════════════
# STEP B — ISC Catalog
# ══════════════════════════════════════════════════════════════════════════════
log.info("=" * 60)
log.info("Downloading ISC catalog ...")
log.info(f"  Window  : {START} → {END}")
log.info(f"  Box     : lat [{LAT_MIN}, {LAT_MAX}]  lon [{LON_MIN}, {LON_MAX}]")
log.info(f"  Min mag : {MIN_MAG}")
 
try:
    cat = cat_client.get_events(
        starttime=START, endtime=END,
        minlatitude=LAT_MIN, maxlatitude=LAT_MAX,
        minlongitude=LON_MIN, maxlongitude=LON_MAX,
        minmagnitude=MIN_MAG,
        orderby="time"
    )
    log.info(f"  ISC returned {len(cat)} events")
 
    cat_path = os.path.join(CAT_DIR, "catalog_XQ_ISC_2015_2016.xml")
    cat.write(cat_path, format="QUAKEML")
    log.info(f"  Saved → {cat_path}")
 
    rows = []
    for ev in cat:
        o   = ev.preferred_origin() or ev.origins[0]
        mag = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
        rows.append({
            "event_id"  : str(ev.resource_id),
            "time"      : str(o.time),
            "latitude"  : o.latitude,
            "longitude" : o.longitude,
            "depth_km"  : round(o.depth / 1000.0, 2) if o.depth else None,
            "magnitude" : mag.mag if mag else None,
            "mag_type"  : mag.magnitude_type if mag else None,
        })
    df = pd.DataFrame(rows)
    df.to_csv("catalog_ISC_summary.csv", index=False)
 
    log.info(f"\n  Catalog statistics:")
    log.info(f"    Total events   : {len(df)}")
    log.info(f"    Mag range      : {df.magnitude.min():.1f} – {df.magnitude.max():.1f}")
    log.info(f"    Depth range    : {df.depth_km.min():.1f} – {df.depth_km.max():.1f} km")
 
except Exception as e:
    log.error(f"  ISC catalog failed: {e}")
    log.error("  Falling back to USGS catalog ...")
    cat_client2 = Client("USGS")
    cat = cat_client2.get_events(
        starttime=START, endtime=END,
        minlatitude=LAT_MIN, maxlatitude=LAT_MAX,
        minlongitude=LON_MIN, maxlongitude=LON_MAX,
        minmagnitude=2.5, orderby="time"
    )
    log.info(f"  USGS fallback returned {len(cat)} events")
 
# ══════════════════════════════════════════════════════════════════════════════
# STEP C — Waveforms
# ══════════════════════════════════════════════════════════════════════════════
log.info("=" * 60)
log.info(f"Downloading waveforms for {len(cat)} events ...")
 
success = 0
fail    = 0
skip    = 0
 
for i, ev in enumerate(cat):
    o      = ev.preferred_origin() or ev.origins[0]
    mag    = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
    ot     = o.time
    mag_s  = f"M{mag.mag:.1f}" if mag else "Munk"
    label  = f"{ot.strftime('%Y%m%dT%H%M%S')}_{mag_s}"
    outdir = os.path.join(WAVE_DIR, label)
 
    # Skip if already downloaded
    if os.path.exists(outdir):
        existing = [f for f in os.listdir(outdir) if f.endswith(".mseed")]
        if existing:
            log.info(f"  [{i+1:04d}/{len(cat)}] {label} — already exists, skipping")
            skip += 1
            continue
 
    os.makedirs(outdir, exist_ok=True)
    log.info(f"  [{i+1:04d}/{len(cat)}] {label}  lat={o.latitude:.2f}  lon={o.longitude:.2f}")
 
    try:
        st = client.get_waveforms(
            network=NETWORK, station="*", location="*",
            channel=CHANNEL,
            starttime=ot - WAVEFORM_PRE,
            endtime=ot + WAVEFORM_POST
        )
 
        if len(st) == 0:
            log.warning(f"    Empty stream returned")
            fail += 1
            continue
 
        # Save merged file
        merged_path = os.path.join(outdir, f"{label}.mseed")
        st.write(merged_path, format="MSEED")
 
        # Save individual channel files
        for tr in st:
            tr_path = os.path.join(outdir,
                f"{tr.stats.network}.{tr.stats.station}."
                f"{tr.stats.location}.{tr.stats.channel}.mseed")
            tr.write(tr_path, format="MSEED")
 
        n_sta = len(set(tr.stats.station for tr in st))
        log.info(f"    {len(st)} traces | {n_sta} stations")
        success += 1
 
    except FDSNNoDataException:
        log.warning(f"    No data available")
        fail += 1
    except FDSNException as e:
        log.warning(f"    FDSN error: {str(e)[:80]}")
        fail += 1
    except Exception as e:
        log.error(f"    Unexpected error: {str(e)[:80]}")
        fail += 1
 
    time.sleep(SLEEP_SEC)
 
# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
log.info("=" * 60)
log.info("DOWNLOAD COMPLETE")
log.info(f"  Catalog events     : {len(cat)}")
log.info(f"  Waveforms success  : {success}")
log.info(f"  Waveforms skipped  : {skip} (already existed)")
log.info(f"  No data            : {fail}")
log.info(f"  Success rate       : {100*success/(success+fail+0.001):.1f}%")
 
