# Evaluation of the hand gestures

Definitions and limits: [PROTOCOL.md](PROTOCOL.md), committed before the held-out part was used. Each held-out run was made once. Raw numbers: `evaluation/results/`.

<!-- summary -->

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

<!-- speed -->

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
