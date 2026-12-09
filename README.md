# Abnormal Hen Behaviour Detection with YOLO and Isolation Forest

A smart-farming prototype that watches hens through a camera, tracks every bird, and flags unusual movement in real time.
It was built as an international **Project-Based Learning (PBL)** project by students of **Ritsumeikan University (Japan)**,
**Telkom University Surabaya** and **Universitas Dinamika** (October 2025 – January 2026).
A further development of the project by Sisilia Nona Tamara won **3rd place at CEIC 2026**
(Computer Engineering Innovation Challenge, Telkom University Surabaya).

## Poster

![Project poster](poster.jpg)

## Data

- 3 MP4 videos from a real chicken coop, 45 minutes in total, recorded in 3 time/lighting conditions
- Every 5th frame extracted; about 300 labelled images per condition (about 900 in total)
- Label: bounding boxes for "laying hen"
- Split: 70 / 20 / 10 (train / validation / test)
- Detector: YOLOv11-s with pre-trained weights, evaluated with precision, recall, mAP@0.5 and mAP@0.5:0.95

The videos and labelled images are not included in this repository.

## How it works

1. **Detection:** a custom-trained YOLO model (YOLOv11) detects hens in each frame.
2. **Tracking:** ByteTrack gives every hen an ID that stays the same across frames.
3. **Movement features:** for each tracked hen the program measures its speed (pixels per second) and keeps the last 50 values.
   From them it computes four features: mean, standard deviation, maximum and 90th percentile of the speed.
4. **Learning "normal":** during the first 300 frames the program collects these features as examples of normal behaviour,
   then trains an **Isolation Forest** (200 trees, contamination 0.01).
5. **Anomaly detection:** after that, a hen whose movement pattern does not fit the normal pattern is drawn with a
   **red box** and the label **ANOMALY**, and the time is printed in the console.
6. **Visual aids:** a heatmap shows where the hens spend most time, and blue arrows show the direction of movement.

## Files

| File | Content |
|---|---|
| `main.py` | full system: YOLO + ByteTrack tracking, Isolation Forest anomaly detection, heatmap and motion arrows |
| `inti.py` | simple version: runs the YOLO detector on a video file and shows the boxes |
| `best.pt` | trained detector weights |
| `requirements.txt` | Python packages |

## Requirements

- Python 3.9 or newer
- A webcam or a video file
- Packages: `pip install -r requirements.txt`

## Usage

```bash
# Full system with the default camera (index 0)
python main.py

# Full system with another camera or a video file
python main.py 1
python main.py path/to/video.mp4

# Simple detection on a video file (default: ayam.mp4 and best.pt)
python inti.py path/to/video.mp4 best.pt
```

Keyboard controls in `main.py`:

| Key | Action |
|---|---|
| `q` | quit |
| `h` | show or hide the heatmap |
| `c` | clear the heatmap |
| `s` | save the current frame to `outputs/` |

Settings such as the confidence threshold, the calibration length and the heatmap strength are in the `CONFIG`
dictionary at the top of `main.py`.

## Notes and limitations

- The first 300 frames are used to learn normal behaviour, so the camera should see the hens behaving normally at the start.
- Speed is measured in pixels, so results depend on the camera position and distance.
- Re-identification after a hen disappears, overlapping hens and false positives are still open problems.
  Future work includes better tracking, a larger dataset and a custom-trained LSTM-Autoencoder.

## Authors

- **Maksym Sydorov** — Ritsumeikan University, Japan
- **Askar Urisbayev** — Ritsumeikan University, Japan
- **Sisilia Nona Tamara** — Telkom University Surabaya
- **Zenkey Soma Mahendra** — Telkom University Surabaya
- **Nur Salim Hidayatullah** — Telkom University Surabaya
- **David Julius Sanjaya** — Universitas Dinamika
- **Enrico Richie** — Universitas Dinamika

Supervised by Dr. Mohammad Yanuar Hariyawan, S.T., M.T. (Telkom University) and
Prof. Victor V. Kryssanov, Ph.D. (Ritsumeikan University).
