"""Register the frames of a recorded video to each other and average them.

Rigid (shift-only) registration by phase correlation, using high-pass filtered frames so
blood vessels and other fine structure drive the alignment rather than overall brightness.
Two passes: frames are aligned to the plain average first, then to the registered average.
The video is read from disk on each pass, so memory use stays small for long recordings.

Command line:
    uv run register_average.py VIDEO [VIDEO ...] [--frames "0-199, 250-"]

Writes next to each video:
    <stem>_registered_avg.tif    float32, full resolution (the data)
    <stem>_registered_avg.png    8-bit, contrast stretched (for viewing)
    <stem>_shifts.csv            per-frame shift applied, in pixels
When only some frames are used, the names get the selection, e.g. _registered_avg_f0-199.tif.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np

PASSES = 2
EST_SCALE = 0.5       # shifts are estimated on half-resolution frames (faster, same accuracy here)
HIGHPASS_SIGMA = 15   # px at estimation scale; removes slow illumination gradients


def _frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {path}")
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if f.ndim == 3:
                f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            yield f.astype(np.float32)
    finally:
        cap.release()


def frame_count(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(n, 0)


def _features(img, window):
    small = cv2.resize(img, None, fx=EST_SCALE, fy=EST_SCALE, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.0)
    hp = small - cv2.GaussianBlur(small, (0, 0), HIGHPASS_SIGMA)
    return hp * window


def _shift(img, dx, dy):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def parse_frames(spec, n):
    """Turn a selection like "0-199, 250-300, 410, 350-" into sorted frame indices (0-based).

    Blank or "all" means every frame. A range "a-b" includes both ends; "a-" runs to the last frame.
    """
    spec = (spec or "").strip().lower()
    if spec in ("", "all"):
        return np.arange(n)
    keep = set()
    for part in re.split(r"[,\s]+", spec):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d*))?", part)
        if not m:
            raise ValueError(f"Can't read frame selection '{part}'. Use e.g. 0-199, 250-, 410")
        a = int(m.group(1))
        b = a if m.group(2) is None else (n - 1 if m.group(2) == "" else int(m.group(2)))
        if a > b:
            raise ValueError(f"Frame range '{part}' runs backwards")
        keep.update(range(a, min(b, n - 1) + 1))
    idx = np.array(sorted(keep), dtype=int)
    if not len(idx):
        raise ValueError(f"Frame selection '{spec}' has no frames in 0-{n - 1}")
    return idx


def format_frames(idx):
    """Compact text for a set of frame indices, e.g. [0..199, 250..404] -> "0-199,250-404"."""
    idx = sorted(int(i) for i in idx)
    runs, a = [], idx[0]
    for prev, cur in zip(idx, idx[1:] + [None]):
        if cur != prev + 1:
            runs.append(f"{a}" if a == prev else f"{a}-{prev}")
            a = cur
    return ",".join(runs)


def register_average(path, frames=None, progress=None):
    """Register and average the selected frames of a video.

    frames: a selection string for parse_frames (blank/None = all frames) or a list of indices.
    Returns a dict: raw (plain mean of the selected frames), avg (registered mean), frames
    (indices used), shifts ((len(frames), 2) array of dx, dy applied), n_total (frames in the video).
    progress(fraction, text) is called now and then if given.
    """
    path = Path(path)
    n_total = frame_count(path)
    if not n_total:                      # some containers don't report a count: count by reading
        n_total = sum(1 for _ in _frames(path))
    if not n_total:
        raise RuntimeError(f"No frames could be read from {path.name}")
    idx = parse_frames(frames, n_total) if frames is None or isinstance(frames, str) else np.asarray(frames)
    sel = np.zeros(n_total + 1, bool)
    sel[idx[idx < n_total]] = True
    n = int(sel.sum())
    last = int(idx.max())
    total_steps = n * (PASSES + 1)
    step = 0

    def report(text):
        if progress:
            progress(min(step / total_steps, 1.0), text)

    def selected():
        for i, f in enumerate(_frames(path)):
            if i > last:
                break
            if sel[i]:
                yield i, f

    # Pass 0: plain average of the selected frames as the first reference.
    acc, used = None, []
    for i, f in selected():
        acc = f.copy() if acc is None else acc + f
        used.append(i)
        step += 1
        if len(used) % 25 == 0:
            report(f"Averaging raw frames… {len(used)}/{n}")
    if not used:
        raise RuntimeError(f"None of the selected frames could be read from {path.name}")
    n = len(used)
    total_steps = n * (PASSES + 1)
    raw = acc / n

    sh, sw = cv2.resize(raw, None, fx=EST_SCALE, fy=EST_SCALE).shape
    window = cv2.createHanningWindow((sw, sh), cv2.CV_32F)   # tapers edges so they don't dominate

    ref, shifts = raw, np.zeros((n, 2))
    for p in range(PASSES):
        ref_feat = _features(ref, window)
        acc = np.zeros_like(raw)
        for k, (i, f) in enumerate(selected()):
            if k >= n:
                break
            (dx, dy), _resp = cv2.phaseCorrelate(ref_feat, _features(f, window))
            # phaseCorrelate gives how far the frame is displaced from the reference; undo it.
            dx, dy = -dx / EST_SCALE, -dy / EST_SCALE
            shifts[k] = dx, dy
            acc += _shift(f, dx, dy)
            step += 1
            if (k + 1) % 25 == 0:
                report(f"Registering (pass {p + 1}/{PASSES})… {k + 1}/{n}")
        ref = acc / n
    report("Done")
    return {"raw": raw, "avg": ref, "frames": np.array(used), "shifts": shifts, "n_total": n_total}


def stretch8(img, lo_pct=0.5, hi_pct=99.8):
    lo, hi = np.percentile(img, (lo_pct, hi_pct))
    return np.clip((img - lo) * (255.0 / max(hi - lo, 1e-6)), 0, 255).astype(np.uint8)


def output_stem(path, result):
    """<video stem>_registered_avg, plus _f<selection> when only some frames were used."""
    stem = Path(path).with_suffix("")
    tag = "" if len(result["frames"]) == result["n_total"] else "_f" + format_frames(result["frames"]).replace(",", "+")
    return Path(f"{stem}_registered_avg{tag}")


def save_outputs(path, result):
    """Write the TIFF, PNG and shifts CSV next to the video. Returns the paths written.

    Averages of a frame subset get the selection in their names, so they never overwrite
    the all-frames average.
    """
    base = output_stem(path, result)
    tif, png = base.with_name(base.name + ".tif"), base.with_name(base.name + ".png")
    csv_path = base.with_name(base.name.replace("_registered_avg", "_shifts") + ".csv")
    cv2.imwrite(str(tif), result["avg"].astype(np.float32))
    cv2.imwrite(str(png), stretch8(result["avg"]))
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "dx_px", "dy_px"])
        for i, (dx, dy) in zip(result["frames"], result["shifts"]):
            w.writerow([int(i), f"{dx:.2f}", f"{dy:.2f}"])
    return tif, png, csv_path


def shift_summary(result):
    shifts = result["shifts"]
    mag = np.hypot(shifts[:, 0], shifts[:, 1])
    used = len(result["frames"])
    which = f"all {used} frames" if used == result["n_total"] else \
        f"{used} of {result['n_total']} frames ({format_frames(result['frames'])})"
    return (f"{which}; shift max {mag.max():.1f} px, median {np.median(mag):.1f} px "
            f"(x {shifts[:, 0].min():.1f}…{shifts[:, 0].max():.1f}, "
            f"y {shifts[:, 1].min():.1f}…{shifts[:, 1].max():.1f})")


def main(argv):
    ap = argparse.ArgumentParser(description="Register and average the frames of recorded videos.")
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--frames", default="", help='frames to use, 0-based, e.g. "0-199, 250-" (default: all)')
    args = ap.parse_args(argv)
    for p in args.videos:
        print(p, flush=True)
        result = register_average(p, args.frames, lambda frac, text: print(f"  {frac:4.0%} {text}    ",
                                                                           end="\r", flush=True))
        print()
        for out in save_outputs(p, result):
            print("  wrote", out)
        print(" ", shift_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
