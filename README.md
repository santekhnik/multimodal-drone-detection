# multimodal-drone-detection

Recordings, per-sample predictions, model weights and analysis code for the paper
"A Multimodal Edge-Based Drone Detection System with Fuzzy Logic Fusion and Telemetry Monitoring".

The system is a proof-of-concept prototype characterised indoors with one drone at 1–5 m. It is not a protective system.

## Contents

| Path | Content |
|---|---|
| `captures/` | synchronised test set: one image and one 2 s audio clip per cycle, by distance zone |
| `training_datasets/visual/` | training images and labels of the visual detector |
| `benchmark/` | on-device log (Raspberry Pi 5) |
| `device_test_video/` | videos of the device |
| `models_weights/` | acoustic CNN, its isotonic calibrator, YOLOv11-nano (NCNN; 640 px is the version evaluated) |
| `multimodal_test.ipynb` | original evaluation notebook |
| `code/` | fusion controller and analysis scripts |
| `results/` | per-sample predictions and the output of the scripts |

`results/predictions_raw.csv` has one row per test pair (1583): `score_video` (maximum YOLO confidence, 0 if no box),
`p_raw_audio` and `score_audio` (acoustic score before and after calibration), `y_crisp` (controller output with the state reset), `y_true`.

## Reproducing the results

```
pip install -r requirements.txt
python code/09_static_and_continuous.py --predictions results/predictions_raw.csv --out results
python code/11_grouped_baselines.py
python code/14_external_dataset.py --out results
python code/12_transfer_onset.py . results
python code/13_transfer_video.py . results
```

| Script | Paper |
|---|---|
| `09_static_and_continuous.py` | Table 7, untuned rows of Table 8, Tables 10 and 11, Figs 11 and 12 |
| `11_grouped_baselines.py` | tuned rows of Table 8, Table 12, per-zone recall (Table 5), calibration (Section 6.9) |
| `12_transfer_onset.py`, `13_transfer_video.py` | Section 6.9, Table 13, acoustic onset delay |
| `14_external_dataset.py` | external test (Section 6.9); add `--data <path>/Data` to re-run the detectors on the dataset of Svanström et al., doi:10.1016/j.dib.2021.107521 |
| `03_leakage_check.py` | duplicates between training and test material |

Scripts 09, 11 and 14 work from the stored scores. Scripts 12 and 13 need `captures/` and `training_datasets/`.

## Notes

- The test pairs are consecutive cycles of 17 recordings, so neighbouring pairs are not independent. Confidence intervals use a moving-block bootstrap, and tuned baselines are evaluated without the tested session.
- For 155 pairs the controller output equals the threshold 0.5 up to floating-point rounding. The output saved in the notebook (364 true and 59 false positives) therefore differs slightly from the stored predictions used in the paper (362 and 60).
- The image and audio files contain no onset of the drone sound; the onset delay is an offline estimate from spliced clips.

- `benchmark/*_60min.csv` contains about 10 min of distinct measurements repeated to fill 60 min and must not be read as a 60 min run. The paper uses only the distinct cycle latencies (`benchmark/distinct_cycle_latency.csv`, sorted by value) and does not use the temperature column.
