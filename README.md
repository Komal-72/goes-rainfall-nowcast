# GOES Rainfall Nowcast

This repository trains and runs a short-range rainfall nowcasting model from GOES ABI imagery.

It intentionally stops at rainfall inference. Disease risk, standing-water persistence, hydrology, exposure, and epidemiology live downstream in `D:\Project\vector-disease-risk`, where `07_disease_risk.py` can consume the rainfall prediction files written by `06_inference.py`.

## Pipeline

1. `01_download_goes.py` downloads GOES ABI L1b bands and NOAA RRQPEF rainfall labels.
2. `02_preprocess.py` converts radiances to brightness temperatures and writes processed `.npz` frames.
3. `03_dataset.py` builds temporal training samples from consecutive frames.
4. `04_model.py` defines the rainfall nowcasting model.
5. `05_train.py` trains the model to predict RRQPEF rainfall rate.
6. `06_inference.py` writes `outputs/rainfall_pred_*.npz` rainfall forecasts.

## Current Inference Contract

Inputs:

- 18 GOES frames at 10-minute cadence, ending at `t_input_end`
- channels: `BT08`, `BT13`, and `BT15 - BT13`

Output:

- `rainfall_mmhr`: predicted rainfall rate in mm/hr
- `t_input_end`: timestamp of the newest observed GOES frame
- `t_forecast`: forecast target timestamp
- `forecast_lead_min`: lead time, currently 60 minutes

With the default settings in `config.py`, the model predicts `t_input_end + 60 minutes`. It is a nowcasting model, not a hydrology or disease-risk model.

## What This Repo Does Not Estimate

The output is rainfall rate, not standing water. This repo does not use DEM, HAND, soil moisture, land cover, impervious surface, NDWI, NDVI, land surface temperature, drainage data, or population exposure. Those layers belong in a downstream disease-risk or hydrology repository.
