"""Register the frames of a recorded video to each other and average them.

Rigid (shift-only) registration by phase correlation, using high-pass filtered frames so
blood vessels and other fine structure drive the alignment rather than overall brightness.
Two passes: frames are aligned to the plain average first, then to the registered average.
The video is read from disk on each pass, so memory use stays small for long recordings.

Command line:
    uv run register_average.py VIDEO [VIDEO ...]

Writes next to each video:
    <stem>_registered_avg.tif    float32, full resolution (the data)
    <stem>_registered_avg.png    8-bit, contrast stretched (for viewing)
    <stem>_shifts.csv            per-frame shift applied, in pixels
"""
import csv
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


def register_average(path, progress=None):
    """Return (raw_mean, registered_mean, shifts) for a video. shifts is an (N, 2) array of (dx, dy).

    progress(fraction, text) is called now and then if given.
    """
    path = Path(path)
    n_est = frame_count(path) or 1
    total_steps = n_est * (PASSES + 1)
    step = 0

    def report(text):
        if progress:
            progress(min(step / total_steps, 1.0), text)

    # Pass 0: plain average as the first reference.
    acc, n = None, 0
    for f in _frames(path):
        acc = f.copy() if acc is None else acc + f
        n += 1
        step += 1
        if n % 25 == 0:
            report(f"Averaging raw frames… {n}")
    if not n:
        raise RuntimeError(f"No frames could be read from {path.name}")
    raw = acc / n
    total_steps = n * (PASSES + 1)

    h, w = raw.shape
    sh, sw = cv2.resize(raw, None, fx=EST_SCALE, fy=EST_SCALE).shape
    window = cv2.createHanningWindow((sw, sh), cv2.CV_32F)   # tapers edges so they don't dominate

    ref, shifts = raw, np.zeros((n, 2))
    for p in range(PASSES):
        ref_feat = _features(ref, window)
        acc = np.zeros_like(raw)
        for i, f in enumerate(_frames(path)):
            if i >= n:
                break
            (dx, dy), _resp = cv2.phaseCorrelate(ref_feat, _features(f, window))
            # phaseCorrelate gives how far the frame is displaced from the reference; undo it.
            dx, dy = -dx / EST_SCALE, -dy / EST_SCALE
            shifts[i] = dx, dy
            acc += _shift(f, dx, dy)
            step += 1
            if (i + 1) % 25 == 0:
                report(f"Registering (pass {p + 1}/{PASSES})… frame {i + 1}/{n}")
        ref = acc / n
    report("Done")
    return raw, ref, shifts


def stretch8(img, lo_pct=0.5, hi_pct=99.8):
    lo, hi = np.percentile(img, (lo_pct, hi_pct))
    return np.clip((img - lo) * (255.0 / max(hi - lo, 1e-6)), 0, 255).astype(np.uint8)


def save_outputs(path, avg, shifts):
    """Write the TIFF, PNG and shifts CSV next to the video. Returns the paths written."""
    path = Path(path)
    stem = path.with_suffix("")
    tif = Path(f"{stem}_registered_avg.tif")
    png = Path(f"{stem}_registered_avg.png")
    csv_path = Path(f"{stem}_shifts.csv")
    cv2.imwrite(str(tif), avg.astype(np.float32))
    cv2.imwrite(str(png), stretch8(avg))
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "dx_px", "dy_px"])
        for i, (dx, dy) in enumerate(shifts):
            w.writerow([i, f"{dx:.2f}", f"{dy:.2f}"])
    return tif, png, csv_path


def shift_summary(shifts):
    mag = np.hypot(shifts[:, 0], shifts[:, 1])
    return (f"{len(shifts)} frames; shift max {mag.max():.1f} px, median {np.median(mag):.1f} px "
            f"(x {shifts[:, 0].min():.1f}…{shifts[:, 0].max():.1f}, "
            f"y {shifts[:, 1].min():.1f}…{shifts[:, 1].max():.1f})")


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    for p in argv:
        print(p, flush=True)
        _raw, avg, shifts = register_average(p, lambda frac, text: print(f"  {frac:4.0%} {text}", end="\r",
                                                                         flush=True))
        print()
        for out in save_outputs(p, avg, shifts):
            print("  wrote", out)
        print(" ", shift_summary(shifts))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
