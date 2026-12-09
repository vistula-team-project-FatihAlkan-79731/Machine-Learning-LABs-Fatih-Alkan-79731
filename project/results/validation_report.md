| Check | Status | Violations | Detail |
|---|---|---|---|
| count: train images | PASS | 0 | 39,209 (expected 39,209) |
| count: test images | PASS | 0 | 12,630 (expected 12,630) |
| schema: no missing values | PASS | 0 | all annotation fields filled |
| label range 0-42 (train) | PASS | 0 | 43 classes present; missing [] |
| label range 0-42 (test) | PASS | 0 | 43 classes present; missing [] |
| label = folder name (train) | PASS | 0 | CSV label vs Train/<class>/ folder |
| files exist and open | PASS | 0 | PIL header read of every image |
| image mode RGB | PASS | 0 | converted to RGB in preprocessing if not |
| image size = annotation | PASS | 0 | width/height in CSV vs file |
| size range 15-250 px | WARN | 4 | observed 25-266 px |
| ROI inside the image | PASS | 0 | 0 <= x1 < x2 < width, same for y |
| tracks have 30 frames | WARN | 1 | 1,307 tracks; incomplete: [(33, 19, 29)] |
| exact duplicates within train | PASS | 0 | identical file bytes |
| test images identical to a train image | FAIL | 8 | train/test leakage |
| class balance (train max/min) | WARN | 0 | 2250 / 210 = 10.7x; handled by macro-F1 and worst-class recall |
