# basler-mouse-cam

A small desktop app for Basler USB3 cameras (developed on an acA1920-155um): live view,
snapshots, video recording, and a log of which mouse each file belongs to.

## Run

Needs [uv](https://docs.astral.sh/uv/). It installs Python, `pypylon` (which includes
the Basler drivers, so a separate pylon install isn't needed), NumPy and OpenCV on first run.

```bash
uv run basler_cam_gui.py
```

`viewer.py` is a simpler OpenCV-only live viewer with sliders and no saving.

## Using it

1. Type a **Mouse ID**. Past IDs are remembered in the dropdown. **Notes** is optional and goes into the log.
2. Pick the **Save to** folder. The default is `~/Documents/basler-recordings`.
3. Click **Save snapshot**, or **Start recording**. Fill in **Stop after (s)** to make a recording stop on its own.

If the camera is unplugged, the app keeps retrying and reconnects by itself. A recording
in progress is stopped and saved, and the log notes why it stopped.

### Camera controls

- **Auto exposure / Auto gain**: the camera adjusts itself toward the brightness target.
  Moving the Exposure or Gain slider switches that setting to manual.
- **Max auto exposure**: the longest exposure auto mode may use. It sets the slowest frame
  rate (30 ms → about 33 fps). In dim light, auto mode raises gain once it reaches this limit.
- The display options (contrast stretch, saturated pixels shown in red) only change the screen, never the saved files.

### Register & average

For widefield images of a cranial window: aligns every frame of a video to the others
(shift only, using fine structure such as blood vessels) and averages them, which removes
small brain and camera motion.

- **Choose video(s)…** picks one or more saved videos. They run one after another in the
  background, so you can keep using the camera.
- **Run after each recording** does it automatically whenever a recording stops.
- **Frames** picks which frames go into the average (0-based, both ends included):
  `0-199, 250-` means frames 0–199 and 250 to the end. Leave it blank to use all frames.
- Each result opens in its own window. **Raw (not registered)** shows the plain average for comparison.
  A plot under the image shows how far each frame was shifted, so you can spot when the mouse moved.
  Type a new selection under it and click **Re-average these frames** to leave those stretches out.
- Averages of a subset get the selection in their file names (e.g. `_registered_avg_f0-80+330-404.tif`),
  so they never overwrite the all-frames average.

It takes about 15 s for a 400-frame 1920×1200 video. From the command line, for videos you already have:

```bash
uv run register_average.py path/to/A4434_20261215_113954.mp4 more/videos/*.mp4
uv run register_average.py path/to/video.mp4 --frames "0-80, 330-"
```

## Output

```
<output folder>/
  sessions.csv                          one row per snapshot or video
  <mouse id>/
    <mouse>_<YYYYmmdd_HHMMSS>.png       snapshot, full resolution, lossless
    <mouse>_<YYYYmmdd_HHMMSS>.mp4       video (or .mkv for lossless FFV1)
    <mouse>_<YYYYmmdd_HHMMSS>_frames.csv
    <mouse>_<YYYYmmdd_HHMMSS>_registered_avg.tif   registered average, float32 (if run)
    <mouse>_<YYYYmmdd_HHMMSS>_registered_avg.png   same, contrast stretched for viewing
    <mouse>_<YYYYmmdd_HHMMSS>_shifts.csv           per-frame shift applied (dx, dy in px)
```

- **sessions.csv**: start, end, mouse_id, kind, file, frames, duration_s, mean_fps,
  dropped_frames, exposure_ms, gain_db, notes.
- **_frames.csv**: one row per video frame with the camera's frame counter, the camera's
  hardware timestamp (ns), host time (Unix seconds), exposure and gain. Use it for exact
  frame timing, because the frame rate written in the video file's header is only nominal.
- **Dropped frames** counts gaps in the camera's frame counter plus any frames the writer
  couldn't keep up with.

### Video formats

| Format | Size per 1920×1200 frame | Notes |
|---|---|---|
| MP4 (mp4v) | ~0.6 MB | Lossy; good for viewing and most behavior scoring |
| MKV (FFV1) | ~2 MB | Lossless; use when pixel values matter |

On an Apple-silicon Mac either format writes about 55 fps of noisy full-resolution frames.
Above that the queue absorbs about 10 s of frames, and anything past that is counted as dropped.

Settings, the output folder and recent mouse IDs are saved in `~/.basler_mouse_cam.json`.
