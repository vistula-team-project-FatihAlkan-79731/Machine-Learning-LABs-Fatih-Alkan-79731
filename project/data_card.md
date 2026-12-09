# Data Card – GTSRB (German Traffic Sign Recognition Benchmark)

## Overview

| | |
|---|---|
| Name | German Traffic Sign Recognition Benchmark (GTSRB) |
| Task | Single-image classification of a cropped traffic sign into one of 43 classes |
| Original source | Institut für Neuroinformatik, Ruhr-Universität Bochum: https://benchmark.ini.rub.de/ (IJCNN 2011 competition) |
| Copy used here | public GitHub mirror of the official images in the `Train/ Test/ Train.csv Test.csv` layout: https://github.com/parhamzm/German-Traffic-Signs-Dataset-GTSRB (cloned by `src/ingest.py`). The same images are also available in PyTorch as `torchvision.datasets.GTSRB`; torchvision's training split contains 26,640 of the 39,209 official training images. |
| Citation | Stallkamp, J., Schlipsing, M., Salmen, J., Igel, C. (2012). Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition. *Neural Networks* 32, 323–332. |
| Licence / use | free for research and teaching; cite the paper above |
| Fingerprint | SHA-256 over all 51,839 file hashes: `results/ingest_log.json` |

## Size and structure

- **Images.** 39,209 training + 12,630 test RGB images (`results/validation_report.md`).
- **Classes.** 43 classes: speed limits (0–8), prohibitions (9–10, 15–17), danger warnings (11, 18–31), mandatory directions (33–40) and others (12–14, 32, 41–42). Names are in `signnames.csv`.
- **Image size.** 25 × 25 to 266 × 232 px, each with a bounding box (ROI) of the sign, about 10 % margin around it.
- **Tracks.** Training images come in **1,307 tracks** of 30 consecutive frames of *one physical sign*, recorded while the car approached it. Frames of a track are nearly identical (`<class>_<track>_<frame>.png`). One track (class 33, track 19) has 29 frames.
- **Class imbalance.** Training classes range from 210 to 2,250 images (10.7×); speed limits 30 and 50 km/h are the most frequent, while class 0 (20 km/h), 19 and 37 are among the rarest (`results/class_distribution.csv`).
- **Test labels.** Available in `Test.csv` (released after the competition).

## Splits and preprocessing (`src/preprocess.py`)

- **Validation = 10 % of the tracks of every class** (seed 42), so frames of one physical sign never appear in both training and validation. A random image split would put near-copies of the same sign on both sides and overestimate accuracy.
  - Train: 34,799 images / 1,160 tracks.
  - Validation: 4,410 images / 147 tracks.
  - Test: the official 12,630 images.
- **Image pipeline:**
  1. crop to the annotated ROI;
  2. convert to RGB;
  3. resize to 32 × 32 (bilinear);
  4. store as uint8;
  5. normalise per RGB channel with the **training-split** mean (0.356, 0.317, 0.334) and std (0.271, 0.255, 0.264).
- **Hashes** of all arrays are in `results/preprocess_log.json`.

## Known quality issues (found by `src/validate.py`)

| Issue | Size | Handling |
|---|---|---|
| Test images byte-identical to a training image | 8 of 12,630 | reported; accuracy is also given without them in `metrics.json` |
| Images larger than the 250 px stated for the benchmark | 4 | kept (resized anyway) |
| Incomplete track | 1 track with 29 frames | kept |
| Class imbalance 10.7× | – | macro-F1 and worst-class recall are project metrics |

## Intended use and limitations

Teaching and benchmarking of compact traffic-sign classifiers for on-device inference (course project).
- **Not certified for safety.** It is not for safety-relevant use in vehicles.
- **Narrow coverage.** All signs are German, photographed in daylight-to-dusk conditions on German roads in 2010–2011; other countries' sign designs and night, snow or heavy-rain conditions are under-represented.
- **No detection.** The images are already cropped around the sign, so the project measures classification only; detection is out of scope.
