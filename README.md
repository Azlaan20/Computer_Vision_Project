# Hand gestures from a camera image

[![CI](https://github.com/Azlaan20/Computer_Vision_Project/actions/workflows/python-app.yml/badge.svg)](https://github.com/Azlaan20/Computer_Vision_Project/actions/workflows/python-app.yml)

A small vision chain in Python: webcam or video → hand landmarks → gesture with a confidence → temporal step against flicker, plus relative depth and feature matching. It runs on the CPU and also without a camera. The gestures were tested on videos of 16 people and photos of 1,129 people whom the program had never seen.

**[Open the replay in the browser](https://azlaan20.github.io/Computer_Vision_Project/)** (calculated in advance, no camera needed) · [Evaluation](docs/EVALUATION.md) · [Method](docs/METHODOLOGY.md)

<p align="center"><img src="docs/replay.webp" width="760" alt="Hand landmarks of an open hand in a recorded video, and bars comparing truth, single frames and stabilised output"></p>

*Replay of a recorded video: first still "fist", then "open hand", after the temporal step a little later. Video: Porcu et al., CC BY 4.0.*

> **Two parts.** The coursework of 2025 (body pose, relative depth, SIFT) by **Azlaan Ranjha and Adnan Sami** is described in [COURSEWORK_2025.md](docs/COURSEWORK_2025.md). The hand gesture chain in `perception/` and its evaluation were added in December 2026.

## At a glance

| | |
|---|---|
| **Goal** | Recognise hand gestures from a camera image and keep the output steady |
| **My role** | 2025 coursework: with Adnan Sami, I did the design and most of the code. December 2026 extension: solo, with AI-assisted programming tools |
| **Result** | On videos of 16 people the program had never seen, 91 % of single frames and 77 % after the temporal step were right. Very short gestures are mostly lost |
| **What I learned** | MediaPipe, MiDaS and OpenCV, running models with ONNX Runtime, and testing on unseen people |
| **Technology stack** | Python, MediaPipe, OpenCV, ONNX Runtime, GitHub Actions |

## Results

**Videos of 16 people, 80 clips.** [Limits fixed before the test](docs/PROTOCOL_VIDEOS.md), scored once, all seven met.

| Right frames | Version 2.0 | **Version 2.1** | Limit |
|---|---|---|---|
| Single frame, three known gestures | 67 % | **91 %** | 75 % |
| After the temporal step | 48 % | **77 %** | 60 % |
| Other signs taken for a gesture (frames, after the temporal step) | 25 % | **0.9 %** | 15 % |

<p align="center"><img src="docs/videos.png" width="760" alt="Right frames per gesture before and now, for single frames and after the temporal step"></p>

The first version looked good on photos but often failed on videos: its hand tracker kept an old finger position. Now the hand is searched in every frame. **A gesture shown for only a third of a second is still mostly lost** in the temporal step (open hand: 31 %).

**Photos and simulated clips, version 2.0.** Code, settings and ten limits were [fixed before the test](docs/PROTOCOL.md). Every held-out set was scored once.

| Held-out test | First settings | **Final settings** | Limit |
|---|---|---|---|
| Clean photos, macro F1 of five classes | 0.78 | **0.87** (0.86 to 0.89) | 0.80 |
| Dark photos (simulated) | 0.31 | **0.68** | 0.55 |
| Hand partly covered (simulated) | 0.54 | **0.69** | 0.58 |

| Simulated clips with disturbances | Single frame | **Temporal step** |
|---|---|---|
| Right frames | 0.68 | **0.80** |
| Changes of the output per minute | 125 | **18** |
| Median delay | **67 ms** | 167 ms |

| Time per frame on a laptop CPU, 640 × 480 | Median | 95 % below | Images per second |
|---|---|---|---|
| Gestures only | 26 ms | 34 ms | 38 |
| With depth and feature matching | 38 ms | 88 ms (limit 100 ms) | 21 |

Version 2.0 was faster (16 and 30 ms, 75 ms), because it did not search the hand anew in every frame.

These times include reading and drawing the image, but not the camera and the display. This is no real-time guarantee.

<p align="center"><img src="docs/stages.png" width="860" alt="Five hands cut out of photos, above the input, below landmarks and result: one finger, two fingers in darkness, a covered open hand, a refused sign, and three fingers wrongly taken for an open hand"></p>

*Development photos, cut to the hand. HaGRID, CC BY-SA 4.0, landmarks added. The last one is a mistake.*

**One in seven photos of other gestures triggers one of the four gestures.** In the dark, about a third of the hands is not found. All errors: [evaluation](docs/EVALUATION.md#4-errors).

## Try it

Python 3.11 or 3.12:

```
git clone https://github.com/Azlaan20/Computer_Vision_Project
cd Computer_Vision_Project
pip install -r requirements-lock.txt && pip install --no-deps -e .
python -m perception.download                       # two models, 74 MB, checked by SHA-256
python -m perception --camera 0                     # webcam, q ends it
python -m perception --video clip.avi --out run.jsonl --save drawn.mp4
```

On Linux the packages `libegl1 libgles2 libgl1` are needed. The webcam picture stays on your computer.

| Show | Gesture |
|---|---|
| index finger up | one finger |
| index and middle finger | two fingers |
| all fingers straight | open hand |
| all fingers bent, thumb does not matter | fist |

Every threshold can be changed with a JSON file (`--config`), see [`config.py`](perception/config.py).

## Check it

```
pytest -q tests                                     # 52 tests, some need the two models
python evaluation/freeze.py                         # frozen files unchanged, with the package list of the evaluation
python evaluation/build_demo.py --check             # recalculates every decision on the demo page
```

The complete evaluation is described in the protocols for [photos](docs/PROTOCOL.md) and [videos](docs/PROTOCOL_VIDEOS.md).

## Limitations

- Four gestures of one hand, facing the camera. The thumb is ignored. With two hands in the image, the program may take the wrong one.
- The videos come from one room and one camera, 4 s each, one hand. A gesture has to be held for about half a second to be shown reliably.
- Darkness and covering are simulated too.
- The hand model was made by Google and may have been trained on similar pictures. Only the rules after it are new here.
- Relative depth has no unit and is not a distance.
- The computing time leaves out camera and display. It is no real-time claim.

## Documents and rights

[Method](docs/METHODOLOGY.md) · [Protocol](docs/PROTOCOL.md) · [Evaluation](docs/EVALUATION.md) · [Coursework 2025](docs/COURSEWORK_2025.md) · [Security](SECURITY.md)

**No licence has been chosen yet,** because the coursework has two authors. Please ask before reusing the code. Photos: [HaGRID](https://github.com/hukenovs/hagrid) and its [sample by C. Mills](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p), CC BY-SA 4.0. They are not in this repository. The landmarks in `site/data.json` and the list in `evaluation/photos_manifest.json` come from them and are under the same licence. Videos: S. Porcu, A. Floris, L. Atzori, [Dataset for Dynamic Hand Gesture Recognition Systems](https://zenodo.org/records/16040322), doi:10.21227/43mn-bb52, CC BY 4.0, not in this repository.

Developed with AI-assisted programming tools.
