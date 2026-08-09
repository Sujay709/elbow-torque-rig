# elbow-torque-rig

Estimating elbow valgus torque in baseball pitchers using dual IMUs and inverse dynamics.

**Status: ON HOLD. Pipeline being built on fabricated data, hardware not yet built.**

## What this is

Two IMUs mounted on the upper arm and forearm capture orientation during a pitch. An inverse dynamics model converts that into an elbow valgus torque estimate per pitch. Eventually a classifier flags high-risk mechanics.

Currently building and validating the pipeline on synthetic data before the physical rig exists.


## Repo structure

```
firmware/       ESP32 IMU capture and BLE streaming
data/           fabricated, raw, and processed datasets
pipeline/       inverse dynamics and feature extraction
model/          classifier
notebooks/      EDA and prototyping
docs/           BOM, wiring, physics derivations
```