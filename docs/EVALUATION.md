# Evaluation of the hand gestures

Definitions and limits: [PROTOCOL.md](PROTOCOL.md), committed before the held-out part was used. Each held-out run was made once. Raw numbers: `evaluation/results/`.

**All 10 limits were met.** That does not make the program good everywhere: one in seven other gestures is taken for one of the four, the temporal step brings no clear gain in calm clips, and movement was only simulated.

| Limits | | Held out | Met |
|---|---|---|---|
| G1 to G3 | clean photos | macro F1 0.874 | yes |
| G4 | dark photos | 0.677 | yes |
| G5 | covered hands | 0.687 | yes |
| G6 to G9 | temporal step | section 2 | yes |
| G10 | 95th percentile of the time per frame | 75 ms, limit 100 ms | yes |

## 1. Photos of people not seen before

1,859 photos of 1,129 people. The 95 % intervals draw whole people again.

| Macro F1 | First settings | **Final settings** | 95 % interval | Limit |
|---|---|---|---|---|
| clean | 0.779 | **0.874** | 0.857 to 0.889 | 0.80 |
| dark (a quarter of the brightness, simulated) | 0.307 | **0.677** | 0.651 to 0.702 | 0.55 |
| covered (lower 40 % of the hand, simulated) | 0.537 | **0.687** | 0.665 to 0.708 | 0.58 |

The gain comes from two changes: the hand is also searched in enlarged parts of the image, and dark images are brightened.

| Clean photos | Precision | Recall | F1 | Photos |
|---|---|---|---|---|
| one finger | 0.91 | 0.81 | 0.86 | 264 |
| two fingers | 0.95 | 0.86 | 0.91 | 270 |
| open hand | 0.84 | 0.94 | 0.89 | 532 |
| fist | 0.90 | 0.84 | 0.87 | 276 |
| other: no gesture should be named | 0.84 | 0.86 | 0.85 | 517 |

**Confusion matrix, clean** (row: truth, column: output)

| | one finger | two fingers | open hand | fist | none |
|---|---|---|---|---|---|
| one finger | **213** | 6 | 13 | 10 | 22 |
| two fingers | 4 | **233** | 15 | 2 | 16 |
| open hand | 3 | 1 | **502** | 5 | 21 |
| fist | 6 | 0 | 13 | **231** | 26 |
| other | 7 | 4 | 54 | 9 | **443** |

## 2. Simulated clips

60 clips of 5 s from the held-out photos. **The movement is simulated.** "Disturbed" adds short bursts of darkness, blur or a covered image.

| | Calm: single frame | Calm: stabilised | Disturbed: single frame | Disturbed: stabilised |
|---|---|---|---|---|
| Right frames | 0.836 | 0.845 | 0.681 | **0.799** |
| 95 % interval | 0.77 to 0.90 | 0.78 to 0.90 | 0.62 to 0.74 | 0.73 to 0.86 |
| Changes of the output per minute | 59 | **6.5** | 125 | **18** |
| Frames with a wrong gesture | 0.156 | 0.165 | 0.108 | 0.114 |
| Gestures missed, of 120 | 12 | 16 | 14 | 15 |
| Median delay | 33 ms | 167 ms | 67 ms | 167 ms |

The temporal step removes most of the flicker and bridges short disturbances. The price is a longer delay, a few more missed gestures and slightly more frames with a wrong gesture. When the image is calm it does not make the result clearly better. If the rules misread a hand, the step repeats the mistake steadily.

## 3. Speed and memory

900 frames of a clip, 640 × 480, measured alone on the test laptop (AMD Ryzen, 12 logical processors, no graphics card). Times in ms, `evaluation/results/timing.json`.

| | Gestures only: median | 95th | 99th | longest | Complete: median | 95th | 99th | longest |
|---|---|---|---|---|---|---|---|---|
| Hand landmarks | 12.6 | 15.5 | | | 12.6 | 16.9 | | |
| Gesture rules and temporal step | 0.2 | 0.3 | | | 0.2 | 0.3 | | |
| Depth (not on every frame) | - | - | | | 0.0 | 44.0 | | |
| Feature matching | - | - | | | 6.7 | 9.0 | | |
| Reading and drawing the image (sum of both percentiles) | 2.9 | 4.4 | | | 8.2 | 11.6 | | |
| **Everything** | **15.9** | **20.0** | **29.6** | **40.1** | **29.7** | **74.6** | **81.0** | **95.5** |

- The complete chain handles 27 images per second. 29 % of its frames take longer than the 33 ms between two images of a 30 Hz camera, because the depth model runs in some of them.
- The process uses up to 452 MB of memory.
- An earlier run, with another calculation on the same computer, gave 86 ms for the 95th percentile. The limit was met in both.
- Camera and display delays are not included, and an ordinary operating system guarantees nothing. This is **no real-time claim**.

## 4. Errors

- **A gesture is named where none is meant:** 74 of 517 photos of other gestures, 54 of them as an open hand. "Ok" and "three" (18 each) and "call" (14) have several straight fingers.
- **The hand is not found** in 4 % of the clean photos, in 31 % of the dark ones and in 15 % of the covered ones. In the dark this is the main error.
- **The other hand:** in 7 % of the clean photos the hand that was found is not the annotated one.
- **Covered hands:** "call" is taken for a fist in 49 of 133 photos.
- **Without the thumb by design,** not scored: "like" is mostly read as a fist (50 of 65), "four" as an open hand (60 of 67).

## 5. What this shows and what it does not

| Statement | Support |
|---|---|
| The rules work on new people in single photos | 1,129 held-out people |
| The temporal step removes flicker | clips with **simulated** movement |
| It works in a live video with natural movement | **not measured**. A webcam mode exists, but there is no labelled video |
| It works in real darkness and behind real objects | **not shown**, both are simulated |
| Four gestures are enough to control something safely | **not shown**. One in seven photos of other gestures triggers one |

The landmark model was trained by Google on data that are not public. It may have seen similar pictures. The comparison between first and final settings is not affected, because both use it.
