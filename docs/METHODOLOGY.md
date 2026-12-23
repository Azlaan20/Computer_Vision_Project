# Method

```
camera, video or images → time check → scaling → hand landmarks → gesture of this frame → temporal step → display
                                          ├→ relative depth, every 5th frame
                                          └→ feature matching with the previous frame
```

Capture, models, rules and drawing are separate modules. The models sit behind two small interfaces, so the tests can replace them.

## Capture

Webcam, video file and image folder give the same kind of frame: number, time in ms, image. The webcam is read in the same loop as the models. A small buffer is requested, but not every driver obeys, so on a slow computer the picture may lag. A time stamp that does not increase is refused, missing frames are counted, and after a pause of more than 1 s all memory is cleared. Without a camera the program ends with a clear message.

## Hand

[MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), version and SHA-256 fixed, 21 points for one hand. Two additions:

- **Sections.** The palm search works on a small copy of the image and misses small hands. If it finds nothing, the next frame is searched in one of four enlarged, overlapping sections. Every frame still costs one run of the model, but a small hand can appear up to four frames later. For single photos all sections are tried at once.
- **A new search in every frame.** MediaPipe can follow a hand from frame to frame. On videos it then kept the old finger position when the hand changed its shape. The program now searches the hand anew each time, and looks at the whole image again every 5 frames while it works in a section, because a section can cut off a finger. `follow: true` brings the old behaviour back.
- **Dark images.** Below a mean brightness of 70 (of 255) the image is blurred slightly and brightened to 110, at most by a factor of 8.

## Gesture

Plain geometry, no training. The bend of a finger is the angle between its first and its last segment, divided by 180°. It depends neither on position, size and rotation in the image nor on the image size. A smooth step at 0.35 gives "extended" between 0 and 1.

| Gesture | Index | Middle | Ring | Little |
|---|---|---|---|---|
| one finger | straight | bent | bent | bent |
| two fingers | straight | straight | bent | bent |
| open hand | straight | straight | straight | straight |
| fist | bent | bent | bent | bent |

The confidence is the fit of the worst finger, times the hand score of the model. Below 0.5 the result is "unknown". The thumb is not used, because its angle is unreliable from the front: "thumbs up" counts as a fist. One exception: if the tip of the thumb touches the index finger (closer than 0.25 palm lengths), four straight fingers are an "OK" sign and not an open hand.

No usable hand gives "none" and a reason: no hand, low hand score, hand too small, hand cut off.

## Temporal step

Every frame has one vote for 200 ms (300 ms in version 2.0). A gesture is shown with at least 3 votes and a share of 60 %, and ends below 40 %. If the hand disappears, the gesture is held for 250 ms. The price is a delay, which is measured.

## Relative depth

[MiDaS v2.1 small](https://github.com/isl-org/MiDaS) as ONNX, scaled to 0 to 1 in every image. **It has no unit and is not a distance.** Values of two images cannot be compared.

## Feature matching

400 ORB points, brute-force matching with a ratio test of 0.75, then a homography with RANSAC and a tolerance of 3 pixels. The share of agreeing matches is shown. It says how the image as a whole moved and does not take part in the gesture.
