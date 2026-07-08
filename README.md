<div align="center">

# 🌏 XQ Nepal Seismic Pipeline

**Automated earthquake characterization for the Namaste Nepal (XQ) broadband network**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ObsPy](https://img.shields.io/badge/ObsPy-seismology-4B8BBE)](https://docs.obspy.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*Phase picking · Polarity detection · Focal mechanism determination*

</div>

---

## What is this?

This repository is the full analysis pipeline I built for processing seismic waveforms from the **XQ (Namaste Nepal)** network — a broadband network deployed across Nepal and the Himalayan region. The pipeline goes from raw MiniSEED files all the way to focal mechanism solutions (strike, dip, rake) for each detected earthquake.

It stitches together two state-of-the-art deep learning models:

- **[EQNet / PhaseNet+](https://github.com/AI4EPS/EQNet)** — a transformer-UNet hybrid that picks P and S arrivals, estimates first-motion polarities, and identifies event origin times directly from 3-component waveforms.
- **[FocoNet](https://github.com/xiaosongsong/FocoNet)** — a transformer-based model that takes station polarities and S/P amplitude ratios and predicts focal mechanisms without needing a velocity model inversion.

The glue between them — converting MiniSEED → TauPy travel times → FocoNet embedding tensors — is custom-built in this repo.

```
Raw MiniSEED waveforms
        │
        ▼
┌───────────────────┐
│  EQNet PhaseNet+  │   →  picks (P/S times, polarity, amplitude)
└───────────────────┘       events (origin time estimates)
        │
        ▼
┌──────────────────────────────────┐
│  batch_create_foconet_embeddings │   →  per-event .npy feature tensors
│  (MiniSEED + ISC catalog + TauPy)│      (polarities, S/P ratios, SNRs)
└──────────────────────────────────┘
        │
        ▼
┌───────────────────┐
│      FocoNet      │   →  strike / dip / rake for each event
└───────────────────┘
```

---

## Repository Layout

```
fetch/
│
├── EQNet/                          # Phase picking
│   ├── predict.py                  # Main inference script
│   ├── train.py                    # Training (with SkyPilot cloud config)
│   ├── eqnet/                      # Library: data loaders, model, utils
│   ├── model_phasenet_plus/        # Downloaded pre-trained weights (auto)
│   ├── picks_phasenet_plus.csv     # ← final merged P/S picks
│   ├── events_phasenet_plus.csv    # ← final merged event detections
│   ├── waveforms.csv               # File manifest used for inference
│   └── requirements.txt
│
├── FocoNet/
│   ├── batch_create_foconet_embeddings.py   # ← key script: MiniSEED → NPY
│   ├── catalog_ISC_summary.csv              # ISC catalog (time, lat, lon, depth, mag)
│   ├── inventory/XQ_inventory.xml           # Station response / coordinates
│   ├── foconet_embeddings/                  # Output tensors
│   │   └── Nepal_dataset.npy               # ← combined input for FocoNet
│   └── FocoNet_Full/
│       ├── config.py                        # Paths + hyperparameters
│       ├── main.py                          # Train or evaluate
│       ├── model.py                         # Transformer architecture
│       ├── predict.py                       # Batch prediction
│       ├── check_result.ipynb              # Visualise beach balls
│       └── model/FocoNet_Full.pth          # Pre-trained checkpoint
│
└── nepal_seismic_data/             # Raw data, station info, plots
```

---

## Getting Started

### Requirements

#### System requirements

| Requirement | Minimum | Recommended |
|---|---|---|
| Python | 3.10 | 3.11 or 3.12 |
| RAM | 8 GB | 16 GB+ |
| GPU | — | NVIDIA GPU with CUDA 11.8+ |
| Disk space | 5 GB | 20 GB+ (for waveform data) |
| OS | Linux / macOS | Linux (Ubuntu 22.04+) |

> **Note:** EQNet inference works on CPU but is significantly slower. FocoNet is light enough to run comfortably on CPU.

---

#### EQNet — Python packages

These are installed from `EQNet/requirements.txt`:

| Package | Version | Purpose |
|---|---|---|
| `torch` | ≥ 2.0 | Deep learning framework |
| `torchvision` | ≥ 0.15 | Model utilities |
| `numpy` | ≥ 1.24 | Array operations |
| `scipy` | ≥ 1.10 | Signal processing |
| `h5py` | ≥ 3.8 | HDF5 dataset loading |
| `matplotlib` | ≥ 3.7 | Waveform figure plotting |
| `pandas` | ≥ 2.0 | CSV I/O for picks and events |
| `tqdm` | ≥ 4.65 | Progress bars during inference |
| `fsspec` | ≥ 2023.1 | Remote/cloud file access |
| `obspy` | ≥ 1.4 | MiniSEED I/O, instrument response |

---

#### FocoNet — Python packages

| Package | Version | Purpose |
|---|---|---|
| `numpy` | **== 1.26** ⚠️ | Array operations (must be < 2.0) |
| `torch` | ≥ 2.0 | Transformer model inference |
| `scikit-learn` | ≥ 1.3 | Metrics and data utilities |
| `pyrocko` | latest | Seismological utilities |
| `obspy` | ≥ 1.4 | MiniSEED I/O, StationXML, TauPy |
| `pygmt` *(optional)* | ≥ 0.10 | Beach ball plots in notebooks |

> ⚠️ **numpy must be < 2.0** for FocoNet. Using `numpy==1.26` is the safest choice.

---

### Environment setup

The two models have different dependency trees, so I keep them in separate conda environments to avoid conflicts.

**EQNet environment:**

```bash
conda create -n eqnet python=3.10 -y
conda activate eqnet

# PyTorch — adjust cu121 to match your CUDA driver version
# Check yours with: nvidia-smi
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# All other dependencies from requirements.txt
pip install -r EQNet/requirements.txt

# Install the eqnet package itself so local imports resolve
pip install -e EQNet/
```

**FocoNet environment:**

```bash
conda create -n foconet python=3.12 -y
conda activate foconet

# numpy MUST be pinned to < 2.0
pip install numpy==1.26
pip install torch scikit-learn pyrocko obspy

# Optional — install PyGMT for beach ball visualization
conda install -c conda-forge pygmt
```

**Quick check — verify both environments are working:**

```bash
# EQNet
conda activate eqnet
python -c "import torch, obspy, eqnet; print('EQNet OK — CUDA:', torch.cuda.is_available())"

# FocoNet
conda activate foconet
python -c "import numpy, torch, obspy; print('FocoNet OK — numpy:', numpy.__version__)"
```

---

## Running the Pipeline

### Step 1 — Phase picking with PhaseNet+

```bash
conda activate eqnet
cd EQNet

python predict.py \
    --model        phasenet_plus \
    --data_path    /path/to/waveforms/ \
    --data_list    data_list.txt \
    --format       mseed \
    --result_path  results/ \
    --response_xml XQ_inventory.xml \
    --min_prob     0.3 \
    --sampling_rate 100 \
    --add_polarity \
    --add_event \
    --device cuda
```

The model weights are downloaded automatically on first run from the EQNet GitHub releases.

**Commonly tuned options:**

| Flag | What it does | Default |
|---|---|---|
| `--min_prob` | Pick confidence threshold (lower = more picks, more noise) | `0.3` |
| `--sampling_rate` | Expected sample rate of your data in Hz | `100.0` |
| `--highpass_filter` | Apply highpass before inference (0 = off) | `0.0` |
| `--response_xml` | StationXML for instrument response removal | `None` |
| `--add_polarity` | Enable first-motion polarity output | flag |
| `--add_event` | Enable event-level detection (origin time) | flag |
| `--plot_figure` | Save waveform + prediction figures | flag |
| `--subdir_level` | Folder depth of your data layout | `0` |

**Outputs written to `results/`:**

```
results/
├── picks_phasenet_plus/       # one CSV per waveform file
├── events_phasenet_plus/      # one CSV per waveform file
├── picks_phasenet_plus.csv    # everything merged
└── events_phasenet_plus.csv   # everything merged
```

The merged picks CSV includes: `station_id`, `phase_time`, `phase_score`, `phase_type` (P or S), `phase_polarity`, and `phase_amplitude`.

---

### Step 2 — Build FocoNet input tensors

This is the custom conversion step. For each event folder in `FocoNet/waveforms/`, the script:

1. Parses the folder name (`20150721T180052_M3.6`) to find the matching event in the ISC catalog.
2. Computes theoretical P and S travel times with **TauPy (IASP91)**.
3. Removes the instrument response, applies a 1–20 Hz bandpass filter, and rotates to ZRT.
4. Extracts an **11-feature vector** per station:
   - First-motion polarity (Z-component)
   - log(max S / max P) — six component-pair combinations
   - log SNR at P and S windows
5. Skips stations with < 0.01° or > 10° epicentral distance.
6. Skips events with fewer than 3 valid stations.

```bash
conda activate foconet
cd FocoNet

python batch_create_foconet_embeddings.py
```

The script runs in **parallel** across all CPU cores, which makes a big difference when you have hundreds of events.

**Output structure:**

```
FocoNet/foconet_embeddings/
├── 20150721T180052_M3.6_token.npy   # individual event
├── 20150802T123000_M2.8_token.npy
├── ...
└── Nepal_dataset.npy                # all events combined → feed this to FocoNet
```

Each event dictionary looks like:

```python
{
  'polarities': np.ndarray,   # (N_stations, 11)  — the model input
  'stationxyz': np.ndarray,   # (N_stations, 4)   — X, Y, depth, index
  'focalmech':  np.array([0., 0., 0.]),  # placeholder; filled by FocoNet
  'mag':        float
}
```

---

### Step 3 — Focal mechanism prediction

Edit `FocoNet/FocoNet_Full/config.py` to point at your data:

```python
DEV_DIR  = '../foconet_embeddings/'
DEV_DATA = DEV_DIR + 'Nepal_dataset.npy'
```

Then run:

```bash
conda activate foconet
cd FocoNet/FocoNet_Full

python main.py --mode='Eval'
```

Results are written to:

```
dev_outputs.npy     # shape (N_events, 9)  —  Px Py Pz  Tx Ty Tz  Bx By Bz
dev_referece.npy    # reference labels (zeros when running on new data)
```

Open `check_result.ipynb` to convert the P/T/B axes to strike / dip / rake and plot beach balls using PyGMT.

---

## Data Notes

### Waveform naming convention

Event folders must follow this pattern so the catalog lookup works:

```
YYYYMMDDTHHMMSS_M<magnitude>
e.g.  20150721T180052_M3.6
```

Files inside each folder should be named:

```
XQ.<STATION>..<CHANNEL>.mseed
e.g.  XQ.DNGD..HHZ.mseed
      XQ.DNGD..HH1.mseed
      XQ.DNGD..HH2.mseed
```

### ISC catalog columns

The catalog CSV needs at minimum these columns:

| Column | Format |
|---|---|
| `time` | ISO 8601 UTC — `2015-07-21T18:00:52` |
| `latitude` | decimal degrees |
| `longitude` | decimal degrees |
| `depth_km` | kilometres (NaN → defaults to 10 km) |
| `magnitude` | Richter / moment magnitude |

---

## Troubleshooting

**EQNet downloads weights on first run but fails on restricted networks**
→ Manually download from the [EQNet GitHub releases](https://github.com/AI4EPS/models/releases) and pass the path with `--resume`.

**FocoNet skips too many events**
→ Lower `MIN_STATIONS = 3` in `batch_create_foconet_embeddings.py`, or check that your inventory XML covers all stations in the data.

**Response removal fails for some stations**
→ The script silently skips stations that fail response removal. Make sure `XQ_inventory.xml` contains response information (not just coordinates).

**Very slow embedding generation**
→ The script uses `ProcessPoolExecutor` with all available CPUs. On machines with few cores, consider reducing `max_workers`.

---

## Citation

If this pipeline is useful for your research, please cite the two underlying models:

**PhaseNet+ / EQNet**
> Zhu, W., McBrearty, I. W., Mousavi, S. M., Ellsworth, W. L., & Beroza, G. C. (2022). Earthquake phase association using a Bayesian Gaussian mixture model. *Journal of Geophysical Research: Solid Earth*, 127, e2021JB023249. https://doi.org/10.1029/2021JB023249

**FocoNet**
> Song, X., Meier, M.-A., Ellsworth, W. L., & Beroza, G. C. (2026). FocoNet: Transformer-based focal-mechanism determination. *Journal of Geophysical Research: Machine Learning and Computation*, 3, e2025JH000879. https://doi.org/10.1029/2025JH000879

---

## Acknowledgements

Thanks to the teams behind [EQNet](https://github.com/AI4EPS/EQNet) and [FocoNet](https://github.com/xiaosongsong/FocoNet) for open-sourcing their models. The ISC catalog and XQ network operators made the data possible.

---

<div align="center">
<sub>Built with ☕ and seismic love · XQ Namaste Nepal Network</sub>
</div>
