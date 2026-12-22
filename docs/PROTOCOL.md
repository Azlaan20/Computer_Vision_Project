# Evaluation protocol of the hand gestures

Written and committed before the held-out photos were used. `configs/freeze.json` holds the SHA-256 of code, settings and this file (`python evaluation/freeze.py`). The held-out part is scored **once** and kept whatever it is.

## Data

3,000 photos of 11 classes from [HaGRID](https://github.com/hukenovs/hagrid), taken from the [sample of 31,833 photos](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) with 384 pixels on the shorter side, CC BY-SA 4.0. Drawn at random with a fixed seed. Names, classes and SHA-256: `evaluation/photos_manifest.json`. The photos are not in this repository.

**Split by person.** A hash of the anonymous person number decides: 34 % development, 66 % held out. No person is in both.

| HaGRID class | Counts as |
|---|---|
| one | one finger |
| peace | two fingers |
| palm, stop | open hand |
| fist | fist |
| ok, rock, three, call | other: the program should name no gesture |
| like, four | reported, not scored. The program does not use the thumb, so they are a fist and an open hand by design |

"Other" also means every output without a gesture. A hand that is not found is therefore an error for the four gestures.

## Cases

| Case | |
|---|---|
| clean | the photo as it is |
| dark | a quarter of the brightness, noise of 8 grey values (simulated) |
| covered | a grey bar over the lower 40 % of the annotated hand (simulated) |

**Temporal step.** Photos say nothing about time, and labelled *videos* with a clear licence could not be downloaded: IPN Hand is behind a download limit of its host. So 60 clips are made from the held-out photos: no gesture, gesture A, gesture B, no gesture, 5 s at 30 fps. **The movement is simulated.** The case "disturbed" adds six short bursts of darkness, blur or a covered image. The first 10 frames of every part are the reaction time and are not scored as errors.

## Criteria

Set from the development part, with room for new people.

| | Criterion | Limit | Development |
|---|---|---|---|
| G1 | clean: macro F1 over five classes | ≥ 0.80 | 0.853 |
| G2 | clean: precision of one finger and of two fingers | ≥ 0.90 each | 0.946, 0.956 |
| G3 | clean: recall of each of the four gestures | ≥ 0.70 | 0.77, 0.83, 0.90, 0.86 |
| G4 | dark: macro F1 | ≥ 0.55 | 0.635 |
| G5 | covered: macro F1 | ≥ 0.58 | 0.663 |
| G6 | disturbed clips: share of right frames, stabilised minus single frame | ≥ 0.05 | 0.098 |
| G7 | changes of the shown gesture per minute, stabilised over single frame, both kinds of clips | ≤ 1/3 | 0.18, 0.16 |
| G8 | calm clips: additional median delay | ≤ 200 ms | 100 ms |
| G9 | calm and disturbed: gestures missed more often than without the temporal step | ≤ 6 of 120 each | 3, 3 |
| G10 | complete chain on the test laptop, 640 × 480, CPU: 95th percentile per frame | ≤ 100 ms | measured alone, see results |

**Also reported:** the first version of the settings (`configs/first.json`), which ignored small hands and did not brighten dark images. It reached a macro F1 of 0.736 clean, 0.273 dark and 0.513 covered on the development part.

**Expected weaknesses, from development data**

- "Three", "ok" and "call" are sometimes taken for an open hand or a fist.
- The temporal step does not make calm clips more accurate (0.855 with and without). It only removes flicker there.
- In the dark, a third of the hands is not found.
- About 9 % of the photos show a second hand, and the program takes that one.
- **G10 is not a real-time claim.** Camera and display delays are not included.

## Commands

```bash
python evaluation/photos.py --data DIR --split heldout --out evaluation/results/photos_heldout.json
python evaluation/photos.py --data DIR --split heldout --config configs/first.json --out evaluation/results/photos_heldout_first.json
python evaluation/sequences.py --data DIR --split heldout --out evaluation/results/sequences_heldout.json
python evaluation/timing.py --data DIR --out evaluation/results/timing.json
python evaluation/evaluate.py
```
