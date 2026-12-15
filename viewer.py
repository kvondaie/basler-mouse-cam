"""Live viewer for a Basler camera (pypylon + OpenCV), with a slider Controls window.

Sliders (Controls window):
  Auto exposure      0 = manual, 1 = camera adjusts exposure
  Exposure           manual exposure (log scale, 0.02 ms .. 1 s); follows the camera while auto is on
  Max auto exposure  longest exposure auto may use -> sets the slowest frame rate
  Auto gain          0 = manual, 1 = camera adds gain when exposure hits its limit
  Gain x0.1 dB       manual gain; follows the camera while auto gain is on
  Target x0.01       brightness auto aims for (0.19 .. 0.80)
  Stretch            contrast stretch on screen only (does not change the camera)

Keys (image window): h histogram, s save PNG, q / Esc quit
"""
import math
import time
from datetime import datetime

import cv2
import numpy as np
from pypylon import pylon

WIN = "Basler live"
CTRL = "Controls"
MAX_DISPLAY_W = 1280

# Log-scale exposure slider: position 0..LOG_STEPS maps to EXP_MIN_US..EXP_MAX_US.
EXP_MIN_US, EXP_MAX_US, LOG_STEPS = 20.0, 1_000_000.0, 1000
DEFAULT_MAX_AUTO_US = 30_000  # 30 ms -> roughly 30 fps or better


def us_to_pos(us):
    us = min(max(us, EXP_MIN_US), EXP_MAX_US)
    return int(round(LOG_STEPS * math.log(us / EXP_MIN_US) / math.log(EXP_MAX_US / EXP_MIN_US)))


def pos_to_us(pos):
    return EXP_MIN_US * (EXP_MAX_US / EXP_MIN_US) ** (pos / LOG_STEPS)


def clamp(v, node):
    return float(min(max(v, node.Min), node.Max))


def main():
    cam = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
    cam.Open()
    model = cam.GetDeviceInfo().GetModelName()
    print(f"Opened {model}  {cam.Width.Value}x{cam.Height.Value}  {cam.PixelFormat.Value}", flush=True)

    # Don't let the camera throttle the frame rate; exposure sets it.
    cam.AcquisitionFrameRateEnable.Value = False

    cam.AutoExposureTimeUpperLimit.Value = clamp(DEFAULT_MAX_AUTO_US, cam.AutoExposureTimeUpperLimit)
    cam.AutoGainUpperLimit.Value = cam.AutoGainUpperLimit.Max
    cam.AutoTargetBrightness.Value = clamp(0.5, cam.AutoTargetBrightness)
    cam.ExposureAuto.Value = "Continuous"
    cam.GainAuto.Value = "Continuous"

    gain_max10 = int(cam.Gain.Max * 10)
    tb = cam.AutoTargetBrightness

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.namedWindow(CTRL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CTRL, 500, 330)
    noop = lambda _v: None
    cv2.createTrackbar("Auto exposure", CTRL, 1, 1, noop)
    cv2.createTrackbar("Exposure", CTRL, us_to_pos(cam.ExposureTime.Value), LOG_STEPS, noop)
    cv2.createTrackbar("Max auto exposure", CTRL, us_to_pos(DEFAULT_MAX_AUTO_US), LOG_STEPS, noop)
    cv2.createTrackbar("Auto gain", CTRL, 1, 1, noop)
    cv2.createTrackbar("Gain x0.1 dB", CTRL, int(cam.Gain.Value * 10), gain_max10, noop)
    cv2.createTrackbar("Target x0.01", CTRL, int(round(tb.Value * 100)), int(tb.Max * 100), noop)
    cv2.createTrackbar("Stretch", CTRL, 0, 1, noop)
    tb_min100 = int(math.ceil(tb.Min * 100))

    # Last slider positions we applied or set ourselves; a difference means the user moved it.
    last = {name: cv2.getTrackbarPos(name, CTRL) for name in
            ("Auto exposure", "Exposure", "Max auto exposure", "Auto gain", "Gain x0.1 dB", "Target x0.01")}

    def pos(name):
        return cv2.getTrackbarPos(name, CTRL)

    def set_pos(name, value):
        if pos(name) != value:
            cv2.setTrackbarPos(name, CTRL, value)
        last[name] = value

    cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
    show_hist = True
    t_prev, t_log, fps = time.time(), 0.0, 0.0
    frame = None

    try:
        while cam.IsGrabbing():
            # ---- apply slider changes ----
            p = pos("Auto exposure")
            if p != last["Auto exposure"]:
                cam.ExposureAuto.Value = "Continuous" if p else "Off"
                last["Auto exposure"] = p
            p = pos("Exposure")
            if p != last["Exposure"]:
                # Moving the exposure slider means "manual".
                cam.ExposureAuto.Value = "Off"
                set_pos("Auto exposure", 0)
                cam.ExposureTime.Value = clamp(pos_to_us(p), cam.ExposureTime)
                last["Exposure"] = p
            p = pos("Max auto exposure")
            if p != last["Max auto exposure"]:
                cam.AutoExposureTimeUpperLimit.Value = clamp(pos_to_us(p), cam.AutoExposureTimeUpperLimit)
                last["Max auto exposure"] = p
            p = pos("Auto gain")
            if p != last["Auto gain"]:
                cam.GainAuto.Value = "Continuous" if p else "Off"
                last["Auto gain"] = p
            p = pos("Gain x0.1 dB")
            if p != last["Gain x0.1 dB"]:
                cam.GainAuto.Value = "Off"
                set_pos("Auto gain", 0)
                cam.Gain.Value = clamp(p / 10, cam.Gain)
                last["Gain x0.1 dB"] = p
            p = max(pos("Target x0.01"), tb_min100)
            if p != last["Target x0.01"]:
                tb.Value = clamp(p / 100, tb)
                set_pos("Target x0.01", p)

            # ---- grab ----
            res = cam.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
            if not res.GrabSucceeded():
                res.Release()
                continue
            img = res.Array.copy()
            res.Release()
            frame = img

            now = time.time()
            fps = 0.8 * fps + 0.2 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now

            exp_us = cam.ExposureTime.Value
            gain = cam.Gain.Value
            auto_e = cam.ExposureAuto.Value != "Off"
            auto_g = cam.GainAuto.Value != "Off"
            # Keep sliders in step with what auto is doing.
            if auto_e:
                set_pos("Exposure", us_to_pos(exp_us))
            if auto_g:
                set_pos("Gain x0.1 dB", int(round(gain * 10)))

            # ---- display ----
            stretch = pos("Stretch") == 1
            disp = img
            if stretch:
                lo, hi = np.percentile(img, (0.5, 99.5))
                disp = np.clip((img.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
            scale = min(1.0, MAX_DISPLAY_W / disp.shape[1])
            if scale < 1:
                disp = cv2.resize(disp, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            disp = cv2.cvtColor(disp, cv2.COLOR_GRAY2BGR)

            sat = (img >= 255).mean() * 100
            lines = [
                f"{model}  {fps:5.1f} fps",
                f"exp {exp_us/1000:.2f} ms ({'auto' if auto_e else 'manual'}, max "
                f"{cam.AutoExposureTimeUpperLimit.Value/1000:.1f} ms)  gain {gain:.1f} dB "
                f"({'auto' if auto_g else 'manual'})  target {tb.Value:.2f}",
                f"mean {img.mean():.1f}  min {img.min()}  max {img.max()}  sat {sat:.2f}%"
                + ("  [stretch]" if stretch else ""),
            ]
            if now - t_log > 2:
                print(" | ".join(lines), flush=True)
                t_log = now
            for i, t in enumerate(lines):
                y = 24 + 22 * i
                cv2.putText(disp, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(disp, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)

            if show_hist:
                hist = np.log1p(cv2.calcHist([img], [0], None, [256], [0, 256]).ravel())
                hist /= max(hist.max(), 1)
                hw, hh = 256, 100
                x0, y0 = disp.shape[1] - hw - 10, disp.shape[0] - hh - 10
                cv2.rectangle(disp, (x0, y0), (x0 + hw, y0 + hh), (0, 0, 0), -1)
                for x in range(256):
                    cv2.line(disp, (x0 + x, y0 + hh), (x0 + x, y0 + hh - int(hist[x] * hh)), (0, 200, 255), 1)

            cv2.imshow(WIN, disp)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif k == ord("h"):
                show_hist = not show_hist
            elif k == ord("s") and frame is not None:
                fn = f"snapshot_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(fn, frame)
                print("saved", fn, flush=True)
    finally:
        cam.StopGrabbing()
        cam.Close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
