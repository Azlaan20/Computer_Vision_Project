# Real-Time Pose Estimation and Gesture Recognition

[![CI](https://github.com/Azlaan20/Computer_Vision_Project/actions/workflows/python-app.yml/badge.svg)](https://github.com/Azlaan20/Computer_Vision_Project/actions/workflows/python-app.yml)

Webcam-based human pose tracking for human–computer interaction, built for the Computer Vision course at NUST College of E&ME (2025, with Adnan Sami).
The pipeline combines **MediaPipe** 2D keypoints, **MiDaS** monocular depth to lift the joints into 3D, a **rule-based gesture engine**
and a **SIFT** baseline for comparing classical features with a learned model.

<p align="center">
  <img src="pose_all_limbs.jpg" width="45%" alt="All 33 keypoints tracked with the depth map shown next to the video">
  <img src="pose_gesture_detected.jpg" width="45%" alt="Gesture detected and labelled in the live view">
</p>

## What it does

- Tracks 33 body landmarks per frame and draws the skeleton live.
- Samples the MiDaS depth map at each joint (bicubic interpolation) to get a z-value per keypoint.
- Recognises *hands up*, *T-pose*, *hands on hips* and *pointing left/right* from joint geometry.
- Overlays SIFT keypoints and live statistics (FPS, joint count, SIFT count) for the classical-vs-learned comparison.
- Brightness and contrast sliders, plus simulated occlusion and low light, to test robustness. Snapshots are saved automatically at the extremes.

## Results

Measured on a laptop with an Intel i5 CPU and a 640×480 webcam:

| | MediaPipe (learned) | SIFT (classical) |
|---|---|---|
| Keypoints | 33 body joints | ~100–150 generic features |
| Speed | ~15–22 FPS on CPU, ~28–35 FPS with GPU (full pipeline) | fast, low complexity |
| Body-joint accuracy | high, temporally smooth | not joint-specific, no temporal model |
| Occlusion | moderate | low |

Tracking held up at minimum and maximum brightness and contrast:

<p align="center">
  <img src="pose_brightness_min.jpg" width="23%" alt="Minimum brightness">
  <img src="pose_brightness_max.jpg" width="23%" alt="Maximum brightness">
  <img src="pose_contrast_min.jpg" width="23%" alt="Minimum contrast">
  <img src="pose_contrast_max.jpg" width="23%" alt="Maximum contrast">
</p>

The full analysis is in [`Project_Report.pdf`](Project_Report.pdf).

## Run it

```bash
git clone https://github.com/Azlaan20/Computer_Vision_Project.git
cd Computer_Vision_Project
pip install -r requirements.txt

python Task_1.py   # fast mode: 2D pose only
python Task_2.py   # full pipeline: depth, 3D joints, gestures, SIFT overlay, sliders
```

A webcam is required; press `q` to quit. MiDaS weights are downloaded through `torch.hub` on the first run.
`clean_midas_cache.py` deletes those cached weights again.

## Files

```
Task_1.py               MediaPipe 2D pose, minimal latency
Task_2.py               full pipeline with MiDaS depth, gestures, SIFT and UI
clean_midas_cache.py    removes cached MiDaS weights from the torch.hub folder
models/                 OpenPose prototxt used for an early comparison
Project_Report.pdf      report with method and results
Project Statement.pdf   assignment brief
```
