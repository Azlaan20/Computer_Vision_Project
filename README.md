# Real-Time Pose Estimation and Gesture Recognition

NUST College of E&ME computer vision coursework (2025), Azlaan Ranjha and Adnan Sami. The [report](Project_Report.pdf), [assignment](Project%20Statement.pdf) and original screenshots document the classroom system. The current validation edition keeps the webcam demonstrations and separates computation from display.

![Original pose and relative depth display](pose_all_limbs.jpg)

## Reproduce the CPU benchmark

Use a fresh Python 3.11 virtual environment from this directory. Install the system OpenGL runtime (Ubuntu packages libegl1 libgles2 libgl1) on minimal Linux machines.

```sh
python -m pip install -U pip setuptools
python -m pip install -r requirements.txt pytest ruff==0.17.8 pip-audit
python -m pip check
pip-audit
ruff check
ruff format --check
python fetch_models.py
python -m pytest -q
python benchmark.py --fixture --input results/smoke.avi --device cpu --output results/cpu.json
```

Only setup requires network access. To repeat, omit --fixture and choose a new output file. Substitute a local video with valid FPS for the AVI to test a recording. CI retains JSON for 14 days. For CUDA depth inference use a separate environment with the matching onnxruntime-gpu wheel instead of onnxruntime and compatible NVIDIA drivers, then select --device cuda. Pose remains on CPU. GPU performance is unverified.

[Local CPU baseline](baseline.json) records platform, processor, Python and versions in MediaPipe, ONNX Runtime, OpenCV, NumPy order. The smoke clip cycles the 640×360 left panels of pose_all_limbs.jpg and pose_gesture_detected.jpg three times with normal, dim, bright, reduced contrast and centre masking variants. These are annotated-screen captures with overlays, assembled into MJPEG at 15 FPS. They provide no reference coordinates or gesture labels and no natural motion. Detection counts measure operational coverage only. No PCK, F1 or general accuracy estimate is justified.

The first five frames warm up tracking and kernels. Initialization covers capture and model setup. Inference times both model API calls including internal preprocessing. Pipeline times include decode, preprocessing, inference, resizing, sampling, gesture rules and SIFT, excluding display, file output and playback delays. FPS uses reciprocal mean pipeline time. Missing counts the shortfall against decoder metadata when available. Model errors abort the run. The Windows CPU sample processed 30/30 frames, with visible joints on 10/25 measured frames and 6.89 FPS. Tail percentiles on 25 samples are descriptive only. Historical speed estimates lack a comparable protocol and are retired. For a controlled same-machine run only, --max-p95-ms 300 allows roughly 58% headroom over the recorded 190 ms p95. Shared CI checks completion and detections without a timing gate.

## Interactive modes

Run `python Task_1.py` for pose alone or `python Task_2.py` for depth and SIFT. Press q to exit. In full mode use l for low light and o for occlusion, or adjust the sliders. Automatic snapshots go to ignored snapshots/ to protect the report figures. Use an unmirrored frontal camera. Left and right refer to the subject. Thresholds scale with width and assume a similar subject distance. Partial visibility may suppress gestures.

The original PyTorch Hub path executed downloaded Python. The validation edition uses MediaPipe Tasks video mode and a fixed MiDaS v2.1 small ONNX export. RGB is resized to 256 square and channel-normalized. Bicubic resizing restores the relative inverse depth grid before sampling visible in-bounds joints. Image pixels and relative depth do not specify metric 3D positions. SIFT describes generic texture, independent of anatomical landmark quality.

## Assets and rollback

[MediaPipe Pose Lite](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) and [MiDaS](https://github.com/isl-org/MiDaS/releases/tag/v2_1) come directly from upstream. See pipeline.py for versioned URLs and SHA-256 pins measured from downloads. Checks detect later changes, not independent signatures. MediaPipe code uses Apache 2.0 and MiDaS code MIT. Separate redistribution rights for weights and the legacy OpenPose prototxt have not been independently established. No weights are bundled. The prototxt is unused archival material. Review upstream terms before redistribution. clean_midas_cache.py now removes only the verified project-local depth file from .weights/. It leaves shared caches alone.

To roll back, revert the validation merge with git revert -m 1 and the merge SHA on a branch. Keep old code isolated from the network and preserve the original figures.
