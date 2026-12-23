# Evaluation of the hand gestures

**Section 0 is about version 2.1 on recorded videos. Sections 1 to 5 describe version 2.0 on photos and simulated clips, unchanged.**

**Package versions:** all scores here were measured with OpenCV 4.11.0.86. The packages of those runs are kept in `evaluation/requirements-evaluated.txt`. The program now installs OpenCV 4.14.0.94, because the FFmpeg in the older one has a security flaw when it opens a crafted video (CVE-2026-8461). Both versions were compared with program version 2.1 on the development data: the result was the same for each of 1,009 photos, clean, dark and covered, and the scores of 60 simulated clips, calm and disturbed, were the same. The held-out data, the recorded videos and the computing time were not measured again.

## 0. Recorded videos of 16 people

[Protocol](PROTOCOL_VIDEOS.md), frozen before a held-out clip was opened (`configs/freeze_videos.json`), each setting scored once. **All 7 limits met.**

| | Held out, 16 people, 80 clips | Version 2.0 settings | **Version 2.1** | Limit |
|---|---|---|---|---|
| V1 | known gestures, right frames, single frame | 0.67 (0.52 to 0.81) | **0.91** (0.88 to 0.94) | 0.75 |
| V2 | the same after the temporal step | 0.48 (0.35 to 0.61) | **0.77** (0.74 to 0.80) | 0.60 |
| V3 | gestures never shown, of 48 | 9 | **2** | 5 |
| V4 | other signs: frames with a false gesture | 0.25 | **0.009** | 0.15 |
| V5 | changes per minute | 17 | **9** | 30 |
| V6 | median delay | 167 ms | **100 ms** | 400 ms |
| V7 | not worse than before in V1 and V2 | | **yes** | |

| Right frames | One finger | Two fingers | Open hand | Other sign A | Other sign B |
|---|---|---|---|---|---|
| Version 2.0, single frame | 0.62 | 0.62 | 0.77 | 0.90 | 0.60 |
| **Version 2.1, single frame** | **1.00** | **0.99** | 0.74 | **1.00** | **0.99** |
| Version 2.0, temporal step | 0.61 | 0.63 | 0.21 | 0.93 | 0.57 |
| **Version 2.1, temporal step** | **1.00** | **1.00** | 0.31 | **0.99** | **0.99** |

- **The photos had hidden a real fault.** On photos version 2.0 reached 0.87. On videos it was wrong in half of the shown frames, because the hand tracker kept an old finger position.
- **The open hand is the weak spot.** These clips show a fist that opens. The open hand is scored for only about ten frames, a third of a second. The temporal step still shows the fist in most of them, and in 2 of 16 clips it never shows the open hand. In single frames there is no gain either (0.77 before, 0.74 now).
- **What helps here costs something elsewhere:** the shorter memory of 200 ms reacts faster, but bridges shorter disturbances. Section 6 repeats the old tests.
- The clips come from one room and one camera, with the hand clearly visible. That is easier than daily life.

![Right frames per gesture before and now](videos.png)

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

**Version 2.1**, the present one, measured on 23 December 2026 with little other work on the laptop: `evaluation/results/timing_2_1.json`. 900 frames, times in ms.

| | Median | 95th | 99th | longest | Images per second |
|---|---|---|---|---|---|
| Gestures only | 25.6 | 33.6 | 45.0 | 51.3 | 38 |
| Complete chain | 37.9 | **88.0** (limit 100) | 115.5 | 259.7 | 21 |

Searching the hand anew in every frame costs about 10 ms. **94 % of the frames of the complete chain take longer than the 33 ms** between two images of a 30 Hz camera, so it would skip images there. The numbers below are those of version 2.0, which the first protocol scored.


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
| It works in a video with natural movement | 16 held-out people in one room, section 0. Version 2.0 did not. A live camera with the user was not scored |
| It works in real darkness and behind real objects | **not shown**, both are simulated |
| Four gestures are enough to control something safely | **not shown**. One in seven photos of other gestures triggers one |

The landmark model was trained by Google on data that are not public. It may have seen similar pictures. The comparison between first and final settings is not affected, because both use it.

## 6. The old tests again with version 2.1

These photos and clips were known by then, so this only checks that nothing broke. No limit applies. Files: `photos_heldout_2_1.json`, `sequences_heldout_2_1.json`.

| | Version 2.0 | Version 2.1 |
|---|---|---|
| Photos, macro F1: clean, dark, covered | 0.874, 0.677, 0.687 | 0.877, 0.679, 0.693 |
| "OK" signs taken for an open hand, of 126 | 18 | **8** |
| Simulated clips, right frames after the temporal step: calm, disturbed | **0.845**, 0.799 | 0.817, 0.799 |
| Changes per minute after the temporal step: calm, disturbed | **6.5**, 18.3 | 12.8, 18.5 |
| Median delay after the temporal step | 167 ms | **133 ms** |

**The simulated clips got slightly worse and the real videos much better.** In a simulated clip one photo is moved around, so the hand never changes its shape while it is followed. That is exactly the case in which the old tracker failed. The simulated clips could not show the fault.

## 7. Every feature and where it is checked

| Feature | Where | Check |
|---|---|---|
| Webcam, video file, image folder, run without a camera | `capture.py` | `test_missing_camera_and_missing_file`, `test_camera_skips_lost_frames_and_reports_a_dead_camera`, `test_image_source_needs_images`. **A real webcam was not used in the tests** |
| Offline replay with the same result each time | `chain.py` | `test_offline_replay_is_deterministic_and_closes_everything` |
| Time stamps, missing and disordered frames | `capture.py` | `test_time_stamps_are_checked`, `test_missing_frames_are_counted`, `test_refused_frames_do_not_reach_the_model` |
| Hand landmarks and gesture | `inference.py`, `gestures.py` | videos and photos above |
| Temporal step, short covering | `temporal.py` | section 0 and 2, `test_hidden_hand_is_held_for_a_short_time_only` |
| Low confidence | `gestures.py` | `test_empty_weak_small_and_cut_off_hands_are_not_judged`, `test_unclear_shape_is_unknown` |
| Relative depth | `inference.py` | real model: right size, no invalid number, same result twice, mirrored image gives a mirrored map (correlation above 0.9). **Not compared with measured distances** |
| Features and matching | `features.py` | known shift, rotation up to 180°, scale 0.8 and 1.25: median error below 2 pixels. A part that moves differently is rejected, noise gives almost none. Plain surfaces give nothing to match |
| Settings, fixed models and packages, CPU only | `config.py`, `download.py`, `requirements-lock.txt` | `test_settings_are_checked`, `test_missing_and_changed_models_are_refused` |
| Drawing and log | `overlay.py`, `__main__.py` | `test_depth_is_reused_between_its_frames_and_drawn`, `test_command_line_reports_errors_and_writes_lines` |
