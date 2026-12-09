# Abnormal Hen Behaviour Detection with YOLO and Isolation Forest

A smart-farming prototype that watches hens through a camera, tracks every bird, and flags unusual movement in real time.
It was built during a **Project-Based Learning (PBL) internship** run by **Telkom University** in collaboration with
**Ritsumeikan University, Japan** (October 2025 – January 2026), and was later awarded **3rd place at CEIC 2026**
(Computer Engineering Innovation Challenge, Telkom University Surabaya).

![Example output](output-1.png)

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
| `model/best.pt` | trained detector weights |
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

# Simple detection on a video file (default: ayam.mp4 and model/best.pt)
python inti.py path/to/video.mp4 model/best.pt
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
- The recordings used for training and testing are not included in this repository.

## Authors

- **Sisilia Nona Tamara** — Telkom University Surabaya
- **Askar Urisbayev** — Ritsumeikan University, Japan
- **Maksym Sydorov** — Ritsumeikan University, Japan

Supervised by Dr. Mohammad Yanuar Hariyawan, S.T., M.T. (Telkom University) and
Prof. Victor V. Kryssanov, Ph.D. (Ritsumeikan University).
