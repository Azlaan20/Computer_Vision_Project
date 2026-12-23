# Protocol for recorded videos

Written and committed before any held-out clip was opened. The [first protocol](PROTOCOL.md) used photos and *simulated* movement. This one uses videos of real people. Its results stay beside the first ones.

## What the development clips showed

Three people, 15 clips. Two faults that photos cannot show:

1. **The hand tracker keeps an old finger position.** It follows the hand from frame to frame. After a fist, a clear two-finger sign was read as a fist for the whole clip. A fresh search in every frame reads it right.
2. **An enlarged section of the image can cut off a finger.** When the hand appears in such a section, the program stayed there.

And one that was known: an "OK" sign is taken for an open hand.

## Changes

| | Before (`configs/version_2.json`) | Now (`configs/default.json`) |
|---|---|---|
| Hand search | follows the hand | new in every frame, the whole image again every 5 frames |
| "Open hand" | four straight fingers | and the tip of the thumb does not touch the index finger: distance ≥ 0.25 palm lengths, set on 1,009 development photos |
| Votes of the temporal step | 300 ms | 200 ms |

## Data

*Dataset for Dynamic Hand Gesture Recognition Systems*, S. Porcu, A. Floris, L. Atzori, University of Cagliari, 2025, [doi:10.21227/43mn-bb52](https://zenodo.org/records/16040322), CC BY 4.0. Clips of 4 s at 30 fps, one gesture per clip, start and end labelled by the authors. The first clip of each person is used.

| | People | Clips |
|---|---|---|
| Development | users 1 to 3 | 15 |
| **Held out** | **users 6 to 21** | **80** |

| Class | Gesture | The program must show |
|---|---|---|
| 11 | hand opens | open hand |
| 13 | one finger | one finger |
| 14 | two fingers | two fingers |
| 15 | another sign | none of the four |
| 25 | another sign | none of the four |

*Seen of the held-out clips:* file names, sizes and the table with start and end.

## Scoring

Only the labelled part counts, without its first 5 frames, because the hand is still moving into the gesture. Every clip has the same weight. The intervals draw whole people again. "None" and "unknown" count as no gesture. `evaluation/videos.py` holds the exact rules.

A clip of class 11 is short: the open hand is visible for about half a second. The delay of the temporal step therefore costs a large part of it.

## Criteria, new settings

| | Criterion | Limit | Development, 3 people |
|---|---|---|---|
| V1 | three known gestures, single frame: share of right frames | ≥ 0.75 | 0.91 |
| V2 | the same after the temporal step | ≥ 0.60 | 0.76 |
| V3 | known gestures that are never shown, after the temporal step | ≤ 5 of 48 clips | 0 of 9 |
| V4 | other signs: share of frames with a false gesture, after the temporal step | ≤ 0.15 | 0.00 |
| V5 | changes of the shown gesture per minute, after the temporal step | ≤ 30 | 9 |
| V6 | median delay after the labelled start, after the temporal step | ≤ 400 ms | 300 ms |
| V7 | V1 and V2 are not worse than with the settings before | yes | 0.68, 0.46 before |

**Expected weakness:** three people are few. Hands in front of the body, held sideways or moving fast will do worse.

**Not shown by this test:** other cameras, distances and rooms, two hands, and the left hand as a separate case. All clips come from one room.

The held-out clips are scored **once** with each of the two settings.

```bash
python evaluation/videos.py --data DIR --split heldout --out evaluation/results/videos_heldout.json
python evaluation/videos.py --data DIR --split heldout --config configs/version_2.json --out evaluation/results/videos_heldout_before.json
python evaluation/evaluate_videos.py
```
