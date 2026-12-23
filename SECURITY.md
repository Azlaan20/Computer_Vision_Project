# Security

Please report a problem through "Report a vulnerability" in the Security tab of this repository, not in a public issue.

- The webcam picture stays on the computer. The program sends nothing and stores a video only with `--save`.
- Models are downloaded from fixed addresses and refused if their SHA-256 differs. No downloaded Python code is executed.
- Packages are pinned with checksums, actions with their commit. CodeQL, dependency updates and secret scanning are active.
- OpenCV 4.14 is used because its FFmpeg contains the fix for CVE-2026-8461. The older version could be attacked with a crafted video file.
- **Known exception:** CVE-2026-137940, a crash in the module ImageMath of Pillow. No fixed release existed on 22 December 2026. Pillow comes with matplotlib, which MediaPipe requires. ImageMath is not used, and images are read with OpenCV.
