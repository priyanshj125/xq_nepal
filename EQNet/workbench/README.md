# Workbench

`workbench` is a small single-place folder for running the main parts of this repo.

## What it runs

- `build-input` -> `build_foconet_input.py`
- `sp-ratios` -> `compute_sp_ratios.py`
- `build-npy` -> `build_foconet_npy_v2.py`
- `predict` -> `predict.py`
- `train` -> `train.py`
- `api` -> `app.py`
- `full-build` -> input CSV + S/P ratios + dataset build

## Usage

Run commands from the repo root:

```bash
python workbench/run.py build-input
python workbench/run.py sp-ratios
python workbench/run.py build-npy
python workbench/run.py full-build
```

Pass extra arguments to training or prediction after `--`:

```bash
python workbench/run.py predict -- --model phasenet_plus --data_path waveforms --result_path results
python workbench/run.py train -- --model phasenet_das --data-path . --output-dir output
```

Run the API:

```bash
python workbench/run.py api
```

## Notes

- The runner stays small and reuses the existing repo scripts.
- It runs each script from the repo root, so current file paths keep working.
- `full-build` is for the data preparation flow only.
