"""Basler mouse camera: live view, snapshots, video recording and a per-mouse session log.

Run:  uv run basler_cam_gui.py      (or: .venv/bin/python basler_cam_gui.py)

Saves into <output folder>/<mouse id>/:
  <mouse>_<YYYYmmdd_HHMMSS>.png            snapshot (full resolution, lossless)
  <mouse>_<YYYYmmdd_HHMMSS>.mp4 / .mkv     video
  <mouse>_<YYYYmmdd_HHMMSS>_frames.csv     one row per video frame: camera timestamp, host time, exposure, gain
and appends one row per snapshot/video to <output folder>/sessions.csv.
"""
import csv
import json
import math
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from pypylon import genicam, pylon

import register_average as ra

APP_NAME = "Basler Mouse Cam"
CONFIG_PATH = Path.home() / ".basler_mouse_cam.json"
DEFAULT_OUT = Path.home() / "Documents" / "basler-recordings"
EXP_MIN_US, EXP_MAX_US = 20.0, 1_000_000.0
FORMATS = {
    "MP4 (compressed, small)": (".mp4", "mp4v"),
    "MKV lossless (FFV1, large)": (".mkv", "FFV1"),
}
SESSION_FIELDS = ["start", "end", "mouse_id", "kind", "file", "frames", "duration_s", "mean_fps",
                  "dropped_frames", "exposure_ms", "gain_db", "notes"]


def us_to_pos(us):
    us = min(max(us, EXP_MIN_US), EXP_MAX_US)
    return math.log(us / EXP_MIN_US) / math.log(EXP_MAX_US / EXP_MIN_US)


def pos_to_us(p):
    return EXP_MIN_US * (EXP_MAX_US / EXP_MIN_US) ** p


def safe_id(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s.strip()).strip("._")


# --------------------------------------------------------------------------- camera thread
class Camera(threading.Thread):
    """Owns the pylon camera. Grabs every frame, reconnects if the camera is unplugged.

    The GUI never touches pylon directly: it sends settings with set() and reads frames
    with latest(). A Recorder attached via `recorder` receives every frame.
    """

    def __init__(self, desired):
        super().__init__(daemon=True)
        self.cmds = queue.Queue()
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.desired = dict(desired)
        self.recorder = None
        self.disconnects = 0          # increments on every lost connection
        self._frame = None
        self._seq = 0
        self.state = {"status": "Starting…", "connected": False}

    # -- API for the GUI
    def set(self, name, value):
        self.desired[name] = value
        self.cmds.put((name, value))

    def latest(self):
        with self.lock:
            return self._frame, self._seq

    def stop(self):
        self.stop_evt.set()

    # -- internals
    def _status(self, text, **kw):
        self.state = {**self.state, "status": text, **kw}

    @staticmethod
    def _apply(cam, name, value):
        try:
            node = getattr(cam, name)
            if isinstance(value, float):
                value = float(min(max(value, node.Min), node.Max))
            node.Value = value
        except genicam.GenericException as e:
            print(f"could not set {name}={value}: {e}", flush=True)

    def _apply_all(self, cam):
        d = self.desired
        for name in ("AutoExposureTimeUpperLimit", "AutoTargetBrightness", "ExposureAuto", "GainAuto"):
            if name in d:
                self._apply(cam, name, d[name])
        if d.get("ExposureAuto") == "Off" and "ExposureTime" in d:
            self._apply(cam, "ExposureTime", d["ExposureTime"])
        if d.get("GainAuto") == "Off" and "Gain" in d:
            self._apply(cam, "Gain", d["Gain"])

    def _read_state(self, cam, fps):
        self.state = {
            **self.state,
            "connected": True,
            "exposure_us": cam.ExposureTime.Value,
            "gain_db": cam.Gain.Value,
            "exposure_auto": cam.ExposureAuto.Value,
            "gain_auto": cam.GainAuto.Value,
            "max_auto_us": cam.AutoExposureTimeUpperLimit.Value,
            "target": cam.AutoTargetBrightness.Value,
            "resulting_fps": cam.ResultingFrameRate.Value,
            "fps": fps,
        }

    def run(self):
        while not self.stop_evt.is_set():
            try:
                device = pylon.TlFactory.GetInstance().CreateFirstDevice()
            except genicam.GenericException:
                self._status("No camera found: plug it in (retrying…)", connected=False)
                time.sleep(1.0)
                continue
            cam = pylon.InstantCamera(device)
            try:
                cam.Open()
                info = cam.GetDeviceInfo()
                try:
                    cam.PixelFormat.Value = "Mono8"
                except genicam.GenericException:
                    pass
                try:
                    cam.AcquisitionFrameRateEnable.Value = False   # exposure sets the frame rate
                except genicam.GenericException:
                    pass
                cam.AutoGainUpperLimit.Value = cam.AutoGainUpperLimit.Max
                cam.MaxNumBuffer.Value = 100
                self._apply_all(cam)
                self._status(f"Connected: {info.GetModelName()} (SN {info.GetSerialNumber()})",
                             model=info.GetModelName(), serial=info.GetSerialNumber(),
                             gain_min=cam.Gain.Min, gain_max=cam.Gain.Max,
                             target_min=cam.AutoTargetBrightness.Min, target_max=cam.AutoTargetBrightness.Max)
                self._read_state(cam, 0.0)
                cam.StartGrabbing(pylon.GrabStrategy_OneByOne)   # keep every frame for recording
                fps, t_prev, t_state = 0.0, time.time(), 0.0
                while not self.stop_evt.is_set():
                    while not self.cmds.empty():
                        self._apply(cam, *self.cmds.get_nowait())
                    res = cam.RetrieveResult(2000, pylon.TimeoutHandling_Return)
                    if res is None or not res.IsValid():
                        if cam.IsCameraDeviceRemoved():
                            raise RuntimeError("camera removed")
                        continue
                    try:
                        if not res.GrabSucceeded():
                            continue
                        img = res.Array.copy()
                        meta = (res.BlockID, res.TimeStamp, time.time(),
                                self.state.get("exposure_us"), self.state.get("gain_db"))
                    finally:
                        res.Release()
                    now = meta[2]
                    fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
                    t_prev = now
                    with self.lock:
                        self._frame = (img, meta)
                        self._seq += 1
                    rec = self.recorder
                    if rec is not None:
                        rec.add(img, meta)
                    if now - t_state > 0.2:           # reading nodes costs USB round trips
                        self._read_state(cam, fps)
                        t_state = now
            except (genicam.GenericException, RuntimeError) as e:
                self.disconnects += 1
                self._status("Camera disconnected: reconnecting…", connected=False)
                print("camera error:", e, flush=True)
            finally:
                try:
                    if cam.IsGrabbing():
                        cam.StopGrabbing()
                    cam.Close()
                    cam.DetachDevice()
                except Exception:
                    pass
            time.sleep(1.0)


# --------------------------------------------------------------------------- video writer
class Recorder:
    """Writes frames to a video file plus a per-frame CSV, on its own thread."""

    def __init__(self, video_path, fourcc, fps, size):
        self.video_path = Path(video_path)
        self.frames_path = self.video_path.with_name(self.video_path.stem + "_frames.csv")
        w, h = size
        self.writer = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h), False)
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open a {fourcc} video writer for {self.video_path.name}")
        self.size = (h, w)
        self.q = queue.Queue(maxsize=300)    # ~700 MB of 1920x1200 frames at most
        self.frames = 0
        self.dropped_camera = 0              # gaps in the camera's frame counter
        self.dropped_queue = 0               # writer could not keep up
        self.skipped_size = 0
        self.t_first = self.t_last = None
        self._prev_block = None
        self._csv_file = open(self.frames_path, "w", newline="")
        self._csv = csv.writer(self._csv_file)
        self._csv.writerow(["frame", "camera_block_id", "camera_timestamp_ns", "host_time_unix",
                            "exposure_us", "gain_db"])
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def add(self, img, meta):            # called from the camera thread
        block = meta[0]
        if self._prev_block is not None and block > self._prev_block + 1:
            self.dropped_camera += block - self._prev_block - 1
        self._prev_block = block
        try:
            self.q.put_nowait((img, meta))
        except queue.Full:
            self.dropped_queue += 1

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            img, (block, cam_ts, host_t, exp_us, gain) = item
            if img.shape != self.size:
                self.skipped_size += 1
                continue
            self.writer.write(img)
            self._csv.writerow([self.frames, block, cam_ts, f"{host_t:.6f}",
                                "" if exp_us is None else f"{exp_us:.1f}",
                                "" if gain is None else f"{gain:.2f}"])
            self.frames += 1
            self.t_first = self.t_first or host_t
            self.t_last = host_t

    def stop(self):
        self.q.put(None)
        self.thread.join()
        self.writer.release()
        self._csv_file.close()
        dur = (self.t_last - self.t_first) if self.frames > 1 else 0.0
        return {"frames": self.frames, "duration_s": dur,
                "mean_fps": (self.frames - 1) / dur if dur > 0 else 0.0,
                "dropped": self.dropped_camera + self.dropped_queue + self.skipped_size}


# --------------------------------------------------------------------------- GUI
class App:
    def __init__(self, root):
        self.root = root
        self.cfg = self._load_cfg()
        self.out_dir = Path(self.cfg.get("out_dir", str(DEFAULT_OUT)))
        self.cam = Camera(self.cfg.get("camera", {
            "ExposureAuto": "Continuous", "GainAuto": "Continuous",
            "AutoExposureTimeUpperLimit": 30_000.0, "AutoTargetBrightness": 0.5}))
        self.recorder = None
        self.rec_info = None
        self.last_video = None
        self.analysis = None        # {"thread", "path", "progress", "result" / "error"} while one runs
        self.analysis_queue = []    # videos waiting to be registered
        self.last_seq = -1
        self.photo = None
        self._syncing = False
        self._gain_range_set = False

        root.title(APP_NAME)
        root.geometry("1400x860")
        root.minsize(1000, 640)
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.cam.start()
        self.root.after(30, self.tick)
        self.root.after(200, self.sync_controls)

    # ---------- config
    def _load_cfg(self):
        try:
            return json.loads(CONFIG_PATH.read_text())
        except Exception:
            return {}

    def _save_cfg(self):
        self.cfg["out_dir"] = str(self.out_dir)
        self.cfg["camera"] = self.cam.desired
        self.cfg["format"] = self.fmt_var.get()
        if hasattr(self, "avg_after_var"):
            self.cfg["avg_after_recording"] = self.avg_after_var.get()
        try:
            CONFIG_PATH.write_text(json.dumps(self.cfg, indent=2))
        except Exception as e:
            print("could not save settings:", e, flush=True)

    # ---------- layout
    def _build(self):
        root = self.root
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        self.video = tk.Label(root, bg="black", fg="white", text="Waiting for camera…")
        self.video.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)

        side = ttk.Frame(root, padding=(4, 8, 8, 8))
        side.grid(row=0, column=1, sticky="ns")

        # Session
        s = ttk.LabelFrame(side, text="Session", padding=8)
        s.pack(fill="x", pady=(0, 8))
        ttk.Label(s, text="Mouse ID").grid(row=0, column=0, sticky="w")
        self.mouse_var = tk.StringVar(value=self.cfg.get("last_mouse", ""))
        self.mouse_box = ttk.Combobox(s, textvariable=self.mouse_var, width=22,
                                      values=self.cfg.get("mouse_ids", []))
        self.mouse_box.grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Label(s, text="Notes").grid(row=1, column=0, sticky="w")
        self.notes_var = tk.StringVar()
        ttk.Entry(s, textvariable=self.notes_var, width=24).grid(row=1, column=1, sticky="ew", pady=2)
        ttk.Label(s, text="Save to").grid(row=2, column=0, sticky="w")
        self.out_label = ttk.Label(s, text=self._short(self.out_dir), width=24, foreground="#555")
        self.out_label.grid(row=2, column=1, sticky="w")
        ttk.Button(s, text="Choose folder…", command=self.choose_folder).grid(row=3, column=1, sticky="w")
        s.columnconfigure(1, weight=1)

        # Capture
        c = ttk.LabelFrame(side, text="Capture", padding=8)
        c.pack(fill="x", pady=(0, 8))
        ttk.Button(c, text="📷  Save snapshot", command=self.snapshot).grid(row=0, column=0, columnspan=2,
                                                                          sticky="ew", pady=2)
        ttk.Label(c, text="Video format").grid(row=1, column=0, sticky="w")
        self.fmt_var = tk.StringVar(value=self.cfg.get("format", next(iter(FORMATS))))
        ttk.Combobox(c, textvariable=self.fmt_var, values=list(FORMATS), state="readonly",
                     width=24).grid(row=1, column=1, sticky="ew", pady=2)
        ttk.Label(c, text="Stop after (s)").grid(row=2, column=0, sticky="w")
        self.dur_var = tk.StringVar()
        ttk.Entry(c, textvariable=self.dur_var, width=8).grid(row=2, column=1, sticky="w", pady=2)
        self.rec_btn = tk.Button(c, text="●  Start recording", command=self.toggle_record,
                                 fg="#b00000", font=("TkDefaultFont", 13, "bold"), pady=6)
        self.rec_btn.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 2))
        self.rec_label = ttk.Label(c, text="Not recording")
        self.rec_label.grid(row=4, column=0, columnspan=2, sticky="w")
        c.columnconfigure(1, weight=1)

        # Camera
        k = ttk.LabelFrame(side, text="Camera", padding=8)
        k.pack(fill="x", pady=(0, 8))
        d = self.cam.desired
        self.auto_exp_var = tk.BooleanVar(value=d.get("ExposureAuto", "Continuous") != "Off")
        ttk.Checkbutton(k, text="Auto exposure", variable=self.auto_exp_var,
                        command=self.on_auto_exp).grid(row=0, column=0, columnspan=2, sticky="w")
        self.exp_scale, self.exp_val = self._slider(k, 1, "Exposure", 0, 1, self.on_exposure)
        self.max_scale, self.max_val = self._slider(k, 3, "Max auto exposure (sets min fps)", 0, 1,
                                                    self.on_max_exposure)
        self.auto_gain_var = tk.BooleanVar(value=d.get("GainAuto", "Continuous") != "Off")
        ttk.Checkbutton(k, text="Auto gain", variable=self.auto_gain_var,
                        command=self.on_auto_gain).grid(row=5, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.gain_scale, self.gain_val = self._slider(k, 6, "Gain", 0, 36, self.on_gain)
        self.tgt_scale, self.tgt_val = self._slider(k, 8, "Auto brightness target", 0.19, 0.8, self.on_target)
        self._syncing = True
        self.max_scale.set(us_to_pos(d.get("AutoExposureTimeUpperLimit", 30_000.0)))
        self.tgt_scale.set(d.get("AutoTargetBrightness", 0.5))
        self._syncing = False
        self.max_val.config(text=f"{d.get('AutoExposureTimeUpperLimit', 30_000.0) / 1000:.1f} ms")
        self.tgt_val.config(text=f"{d.get('AutoTargetBrightness', 0.5):.2f}")

        # Display
        v = ttk.LabelFrame(side, text="Display (does not change saved images)", padding=8)
        v.pack(fill="x", pady=(0, 8))
        self.stretch_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(v, text="Contrast stretch", variable=self.stretch_var).pack(anchor="w")
        self.sat_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(v, text="Show saturated pixels in red", variable=self.sat_var).pack(anchor="w")

        # Analysis
        a = ttk.LabelFrame(side, text="Register & average", padding=8)
        a.pack(fill="x", pady=(0, 8))
        fr = ttk.Frame(a)
        fr.pack(fill="x", pady=(0, 2))
        ttk.Label(fr, text="Frames").pack(side="left")
        self.frames_var = tk.StringVar()
        ttk.Entry(fr, textvariable=self.frames_var, width=18).pack(side="left", padx=(6, 0), fill="x", expand=True)
        ttk.Label(a, text="blank = all;  e.g. 0-199, 250-   (0-based)", foreground="#777").pack(anchor="w")
        ttk.Button(a, text="Choose video(s)…", command=self.choose_analysis).pack(fill="x", pady=2)
        self.avg_after_var = tk.BooleanVar(value=self.cfg.get("avg_after_recording", False))
        ttk.Checkbutton(a, text="Run after each recording", variable=self.avg_after_var,
                        command=self._save_cfg).pack(anchor="w")
        self.ana_label = ttk.Label(a, text="Aligns frames, then averages them.", foreground="#555",
                                   wraplength=270)
        self.ana_label.pack(anchor="w", pady=(4, 0))
        self.ana_bar = ttk.Progressbar(a, maximum=1.0, length=260)

        # Log
        g = ttk.LabelFrame(side, text="Saved this session", padding=8)
        g.pack(fill="both", expand=True)
        self.log = tk.Listbox(g, height=6, width=34)
        self.log.pack(fill="both", expand=True)
        ttk.Button(g, text="Open folder", command=self.open_folder).pack(anchor="e", pady=(4, 0))

        self.status = ttk.Label(root, text="", anchor="w", padding=(8, 2))
        self.status.grid(row=1, column=0, columnspan=2, sticky="ew")

    def _slider(self, parent, row, label, lo, hi, cmd):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=(4, 0))
        val = ttk.Label(parent, text="", width=10, anchor="e")
        val.grid(row=row, column=1, sticky="e", pady=(4, 0))
        scale = ttk.Scale(parent, from_=lo, to=hi, orient="horizontal", length=260,
                          command=lambda _v: None if self._syncing else cmd())
        scale.grid(row=row + 1, column=0, columnspan=2, sticky="ew")
        return scale, val

    @staticmethod
    def _short(p, n=30):
        s = str(p).replace(str(Path.home()), "~")
        return s if len(s) <= n else "…" + s[-(n - 1):]

    # ---------- camera controls
    def on_auto_exp(self):
        self.cam.set("ExposureAuto", "Continuous" if self.auto_exp_var.get() else "Off")
        if not self.auto_exp_var.get():
            self.cam.set("ExposureTime", float(pos_to_us(self.exp_scale.get())))

    def on_exposure(self):
        us = float(pos_to_us(self.exp_scale.get()))
        self.auto_exp_var.set(False)
        self.cam.set("ExposureAuto", "Off")
        self.cam.set("ExposureTime", us)
        self.exp_val.config(text=f"{us / 1000:.2f} ms")

    def on_max_exposure(self):
        us = float(pos_to_us(self.max_scale.get()))
        self.cam.set("AutoExposureTimeUpperLimit", us)
        self.max_val.config(text=f"{us / 1000:.1f} ms")

    def on_auto_gain(self):
        self.cam.set("GainAuto", "Continuous" if self.auto_gain_var.get() else "Off")
        if not self.auto_gain_var.get():
            self.cam.set("Gain", float(self.gain_scale.get()))

    def on_gain(self):
        g = float(self.gain_scale.get())
        self.auto_gain_var.set(False)
        self.cam.set("GainAuto", "Off")
        self.cam.set("Gain", g)
        self.gain_val.config(text=f"{g:.1f} dB")

    def on_target(self):
        t = float(self.tgt_scale.get())
        self.cam.set("AutoTargetBrightness", t)
        self.tgt_val.config(text=f"{t:.2f}")

    def sync_controls(self):
        """Move sliders to follow what auto exposure/gain are doing."""
        st = self.cam.state
        if st.get("connected"):
            if not self._gain_range_set and "gain_max" in st:
                self.gain_scale.config(from_=st["gain_min"], to=st["gain_max"])
                self.tgt_scale.config(from_=st["target_min"], to=st["target_max"])
                self._gain_range_set = True
            self._syncing = True
            if self.auto_exp_var.get() or not self.exp_val.cget("text"):
                self.exp_scale.set(us_to_pos(st["exposure_us"]))
                self.exp_val.config(text=f"{st['exposure_us'] / 1000:.2f} ms")
            if self.auto_gain_var.get() or not self.gain_val.cget("text"):
                self.gain_scale.set(st["gain_db"])
                self.gain_val.config(text=f"{st['gain_db']:.1f} dB")
            self._syncing = False
        self.root.after(200, self.sync_controls)

    # ---------- capture
    def _mouse_id(self):
        mid = safe_id(self.mouse_var.get())
        if not mid:
            messagebox.showwarning(APP_NAME, "Enter a mouse ID first.")
            self.mouse_box.focus_set()
            return None
        ids = [i for i in self.cfg.get("mouse_ids", []) if i != mid]
        self.cfg["mouse_ids"] = [mid] + ids[:49]
        self.cfg["last_mouse"] = mid
        self.mouse_box.config(values=self.cfg["mouse_ids"])
        self._save_cfg()
        return mid

    def _target_dir(self, mid):
        d = self.out_dir / mid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _log_session(self, row):
        path = self.out_dir / "sessions.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SESSION_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)

    def snapshot(self):
        frame, _ = self.cam.latest()
        if frame is None or not self.cam.state.get("connected"):
            messagebox.showwarning(APP_NAME, "No camera image yet.")
            return
        mid = self._mouse_id()
        if not mid:
            return
        img, _meta = frame
        now = datetime.now()
        path = self._target_dir(mid) / f"{mid}_{now:%Y%m%d_%H%M%S}.png"
        n = 1
        while path.exists():
            path = path.with_name(f"{mid}_{now:%Y%m%d_%H%M%S}_{n}.png")
            n += 1
        cv2.imwrite(str(path), img)
        st = self.cam.state
        self._log_session({"start": now.isoformat(timespec="seconds"), "end": now.isoformat(timespec="seconds"),
                           "mouse_id": mid, "kind": "snapshot", "file": str(path.relative_to(self.out_dir)),
                           "frames": 1, "duration_s": 0, "mean_fps": "", "dropped_frames": 0,
                           "exposure_ms": f"{st.get('exposure_us', 0) / 1000:.3f}",
                           "gain_db": f"{st.get('gain_db', 0):.2f}", "notes": self.notes_var.get()})
        self.log.insert(0, f"📷 {path.name}")
        self.flash = time.time()

    def toggle_record(self):
        if self.recorder:
            self.stop_record()
        else:
            self.start_record()

    def start_record(self):
        frame, _ = self.cam.latest()
        st = self.cam.state
        if frame is None or not st.get("connected"):
            messagebox.showwarning(APP_NAME, "No camera image yet.")
            return
        mid = self._mouse_id()
        if not mid:
            return
        dur = self.dur_var.get().strip()
        try:
            dur = float(dur) if dur else None
        except ValueError:
            messagebox.showwarning(APP_NAME, "'Stop after' must be a number of seconds (or blank).")
            return
        ext, fourcc = FORMATS[self.fmt_var.get()]
        now = datetime.now()
        path = self._target_dir(mid) / f"{mid}_{now:%Y%m%d_%H%M%S}{ext}"
        h, w = frame[0].shape
        fps = st.get("resulting_fps") or st.get("fps") or 30.0
        try:
            rec = Recorder(path, fourcc, fps, (w, h))
        except Exception as e:
            messagebox.showerror(APP_NAME, str(e))
            return
        self.recorder = rec
        self.rec_info = {"mid": mid, "start": now, "t0": time.time(), "dur": dur, "path": path,
                         "notes": self.notes_var.get(), "disconnects": self.cam.disconnects,
                         "exp_ms": st.get("exposure_us", 0) / 1000, "gain": st.get("gain_db", 0)}
        self.cam.recorder = rec
        self.rec_btn.config(text="■  Stop recording", fg="white", bg="#b00000", activebackground="#900000")
        self._save_cfg()

    def stop_record(self, note=""):
        rec, info = self.recorder, self.rec_info
        if not rec:
            return
        self.cam.recorder = None
        self.recorder = None
        summary = rec.stop()
        end = datetime.now()
        notes = "; ".join(x for x in (info["notes"], note) if x)
        self._log_session({"start": info["start"].isoformat(timespec="seconds"),
                           "end": end.isoformat(timespec="seconds"), "mouse_id": info["mid"], "kind": "video",
                           "file": str(info["path"].relative_to(self.out_dir)), "frames": summary["frames"],
                           "duration_s": f"{summary['duration_s']:.2f}", "mean_fps": f"{summary['mean_fps']:.2f}",
                           "dropped_frames": summary["dropped"], "exposure_ms": f"{info['exp_ms']:.3f}",
                           "gain_db": f"{info['gain']:.2f}", "notes": notes})
        drop = f", {summary['dropped']} dropped" if summary["dropped"] else ""
        self.log.insert(0, f"🎥 {info['path'].name}  ({summary['frames']} fr{drop})")
        self.rec_btn.config(text="●  Start recording", fg="#b00000", bg=self.root.cget("bg"),
                            activebackground=self.root.cget("bg"))
        self.rec_label.config(text=f"Saved {summary['frames']} frames, {summary['duration_s']:.1f} s"
                                   f" ({summary['mean_fps']:.1f} fps){drop}" + (f". {note}" if note else ""))
        self.last_video = info["path"]
        if self.avg_after_var.get() and summary["frames"] > 1 and note != "Stopped: app closed":
            self.queue_analysis([(info["path"], self.frames_var.get().strip())])

    # ---------- register & average
    def choose_analysis(self):
        spec = self.frames_var.get().strip()
        try:
            ra.parse_frames(spec, 10**9)          # check the syntax before picking files
        except ValueError as e:
            messagebox.showwarning(APP_NAME, str(e))
            return
        start = self.last_video.parent if self.last_video else self.out_dir
        files = filedialog.askopenfilenames(
            initialdir=str(start if start.exists() else Path.home()), title="Choose video(s) to register & average",
            filetypes=[("Videos", "*.mp4 *.mkv *.avi"), ("All files", "*")])
        if files:
            self.queue_analysis([(Path(f), spec) for f in files])

    def queue_analysis(self, jobs):
        """jobs: list of (video path, frame selection string)."""
        self.analysis_queue.extend(jobs)
        self._next_analysis()

    def _next_analysis(self):
        if self.analysis or not self.analysis_queue:
            return
        path, spec = self.analysis_queue.pop(0)
        job = {"path": path, "spec": spec, "progress": (0.0, "Starting…")}

        def work():
            try:
                result = ra.register_average(path, spec,
                                             lambda frac, text: job.__setitem__("progress", (frac, text)))
                ra.save_outputs(path, result)
                job["result"] = result
            except Exception as e:
                job["error"] = str(e)

        job["thread"] = threading.Thread(target=work, daemon=True)
        self.analysis = job
        self.ana_bar.pack(fill="x", pady=(4, 0))
        job["thread"].start()

    def _poll_analysis(self):
        job = self.analysis
        if not job:
            return
        frac, text = job["progress"]
        waiting = f"  (+{len(self.analysis_queue)} queued)" if self.analysis_queue else ""
        self.ana_bar["value"] = frac
        self.ana_label.config(text=f"{job['path'].name}: {text}{waiting}")
        if job["thread"].is_alive():
            return
        self.analysis = None
        if "error" in job:
            self.ana_label.config(text=f"{job['path'].name}: failed: {job['error']}")
            self.log.insert(0, f"⚠️ average failed: {job['path'].name}")
        else:
            name = ra.output_stem(job["path"], job["result"]).name
            self.ana_label.config(text=f"{job['path'].name}: saved {name}")
            self.log.insert(0, f"🧮 {name}")
            self.show_average(job["path"], job["result"])
        if not self.analysis_queue:
            self.ana_bar.pack_forget()
        self._next_analysis()

    @staticmethod
    def _shift_plot(result, width=1000, height=150):
        """Shift of each frame used (x orange, y blue) against frame number, as a grayscale-safe RGB image."""
        img = np.full((height, width, 3), 255, np.uint8)
        n_total, frames, sh = result["n_total"], result["frames"], result["shifts"]
        pad_l, pad_r, pad_t, pad_b = 46, 10, 8, 22
        pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
        lim = max(1.0, float(np.abs(sh).max()) * 1.1)
        X = lambda i: int(pad_l + pw * i / max(n_total - 1, 1))
        Y = lambda v: int(pad_t + ph * (0.5 - v / (2 * lim)))
        sel = np.zeros(n_total, bool)
        sel[frames] = True
        for i in range(n_total):                    # shade frames that were used
            if sel[i]:
                cv2.line(img, (X(i), pad_t), (X(i), pad_t + ph), (232, 240, 250), max(1, pw // n_total + 1))
        cv2.rectangle(img, (pad_l, pad_t), (pad_l + pw, pad_t + ph), (150, 150, 150), 1)
        cv2.line(img, (pad_l, Y(0)), (pad_l + pw, Y(0)), (200, 200, 200), 1)
        for col, color in ((0, (230, 120, 0)), (1, (30, 100, 200))):
            pts = np.array([[X(i), Y(v)] for i, v in zip(frames, sh[:, col])], np.int32)
            # break the line where the selection skips frames
            breaks = np.where(np.diff(frames) > 1)[0] + 1
            for seg in np.split(pts, breaks):
                cv2.polylines(img, [seg], False, color, 1, cv2.LINE_AA)
        font = cv2.FONT_HERSHEY_SIMPLEX
        for v in (lim, 0, -lim):
            cv2.putText(img, f"{v:+.1f}", (2, Y(v) + 4), font, 0.38, (80, 80, 80), 1, cv2.LINE_AA)
        for i in np.linspace(0, n_total - 1, 6).astype(int):
            cv2.putText(img, str(i), (X(i) - 8, height - 6), font, 0.38, (80, 80, 80), 1, cv2.LINE_AA)
        cv2.putText(img, "shift px:  x", (pad_l + 6, pad_t + 14), font, 0.4, (230, 120, 0), 1, cv2.LINE_AA)
        cv2.putText(img, "y", (pad_l + 102, pad_t + 14), font, 0.4, (30, 100, 200), 1, cv2.LINE_AA)
        cv2.putText(img, "frame number", (pad_l + pw - 96, pad_t + 14), font, 0.38, (80, 80, 80), 1, cv2.LINE_AA)
        return img

    def show_average(self, path, result):
        """Window with the registered average, a raw/registered toggle, the shift trace,
        and a box to re-average a different set of frames."""
        avg, raw = result["avg"], result["raw"]
        win = tk.Toplevel(self.root)
        win.title(f"Registered average: {path.name}")
        images = {"Registered": ra.stretch8(avg), "Raw (not registered)": ra.stretch8(raw)}
        mode = tk.StringVar(value="Registered")
        bar = ttk.Frame(win, padding=(8, 6))
        bar.pack(fill="x")
        for m in images:
            ttk.Radiobutton(bar, text=m, value=m, variable=mode, command=lambda: draw()).pack(side="left")
        ttk.Button(bar, text="Open folder",
                   command=lambda: __import__("subprocess").run(["open", str(path.parent)])).pack(side="right")
        ttk.Label(win, text=ra.shift_summary(result), padding=(8, 0)).pack(anchor="w")
        ttk.Label(win, text=f"Saved: {ra.output_stem(path, result).name}.tif / .png", foreground="#555",
                  padding=(8, 0)).pack(anchor="w")

        # re-average a different selection of frames
        sel_bar = ttk.Frame(win, padding=(8, 4))
        sel_bar.pack(fill="x", side="bottom")
        ttk.Label(sel_bar, text=f"Frames (0-{result['n_total'] - 1}):").pack(side="left")
        spec_var = tk.StringVar(value=ra.format_frames(result["frames"]))
        ttk.Entry(sel_bar, textvariable=spec_var, width=36).pack(side="left", padx=6)

        def reaverage():
            try:
                ra.parse_frames(spec_var.get(), result["n_total"])
            except ValueError as e:
                messagebox.showwarning(APP_NAME, str(e), parent=win)
                return
            self.queue_analysis([(path, spec_var.get().strip())])

        ttk.Button(sel_bar, text="Re-average these frames", command=reaverage).pack(side="left")
        ttk.Label(sel_bar, text="  e.g. 0-199, 250-", foreground="#777").pack(side="left")

        plot = tk.Label(win, bg="white")
        plot.pack(fill="x", side="bottom", padx=8)
        canvas = tk.Label(win, bg="black")
        canvas.pack(fill="both", expand=True, padx=8, pady=8)
        h, w = avg.shape
        win_w = min(w, 1100)
        win.geometry(f"{win_w + 16}x{int(win_w * h / w) + 300}")

        def draw(_e=None):
            img = images[mode.get()]
            cw, ch = max(canvas.winfo_width(), 100), max(canvas.winfo_height(), 100)
            s = min(cw / w, ch / h)
            disp = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            dh, dw = disp.shape
            canvas.photo = tk.PhotoImage(data=f"P5 {dw} {dh} 255\n".encode() + disp.tobytes(), format="PPM")
            canvas.config(image=canvas.photo)

        def draw_plot(_e=None):
            pw = max(plot.winfo_width(), 300)
            if getattr(plot, "drawn_w", None) == pw:
                return
            rgb = self._shift_plot(result, pw, 150)
            plot.photo = tk.PhotoImage(data=f"P6 {pw} 150 255\n".encode() + rgb.tobytes(), format="PPM")
            plot.config(image=plot.photo)
            plot.drawn_w = pw

        canvas.bind("<Configure>", draw)
        plot.bind("<Configure>", draw_plot)

    # ---------- main loop
    def tick(self):
        self._poll_analysis()
        st = self.cam.state
        info = self.rec_info if self.recorder else None
        if info:
            el = time.time() - info["t0"]
            if self.cam.disconnects != info["disconnects"]:
                self.stop_record("Stopped: camera disconnected")
            elif info["dur"] and el >= info["dur"]:
                self.stop_record()
            else:
                r = self.recorder
                drop = r.dropped_camera + r.dropped_queue
                self.rec_label.config(text=f"REC {int(el // 60):02d}:{el % 60:04.1f}  {r.frames} frames"
                                           + (f"  ({drop} dropped)" if drop else "")
                                           + (f"  / {info['dur']:.0f} s" if info["dur"] else ""))

        frame, seq = self.cam.latest()
        if frame is not None and seq != self.last_seq and st.get("connected"):
            self.last_seq = seq
            self.show(frame[0])
        elif not st.get("connected"):
            self.video.config(image="", text=st.get("status", ""))
            self.photo = None

        if st.get("connected") and "exposure_us" in st:
            img = frame[0] if frame is not None else None
            stats = ""
            if img is not None:
                sub = img[::8, ::8]
                stats = (f"   mean {sub.mean():.0f}   max {sub.max()}   "
                         f"saturated {(sub >= 255).mean() * 100:.2f}%")
            self.status.config(text=f"{st['status']}   |   {st['fps']:.1f} fps   exposure {st['exposure_us'] / 1000:.2f} ms"
                                    f"   gain {st['gain_db']:.1f} dB{stats}")
        else:
            self.status.config(text=st.get("status", ""))
        self.root.after(15, self.tick)

    def show(self, img):
        lw, lh = max(self.video.winfo_width(), 100), max(self.video.winfo_height(), 100)
        h, w = img.shape
        scale = min(lw / w, lh / h)
        disp = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        if self.stretch_var.get():
            lo, hi = np.percentile(disp, (0.5, 99.5))
            disp = np.clip((disp.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1)), 0, 255).astype(np.uint8)
        sat_mask = disp >= 255 if self.sat_var.get() and not self.stretch_var.get() else None
        rec = self.recorder is not None
        flash = time.time() - getattr(self, "flash", 0) < 0.15
        if sat_mask is not None and sat_mask.any() or rec or flash:
            rgb = cv2.cvtColor(disp, cv2.COLOR_GRAY2RGB)
            if sat_mask is not None:
                rgb[sat_mask] = (255, 0, 0)
            if rec:
                cv2.circle(rgb, (22, 22), 9, (230, 0, 0), -1)
                cv2.putText(rgb, "REC", (38, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 0, 0), 2, cv2.LINE_AA)
            if flash:
                rgb = cv2.addWeighted(rgb, 0.5, np.full_like(rgb, 255), 0.5, 0)
            hh, ww = rgb.shape[:2]
            data = f"P6 {ww} {hh} 255\n".encode() + rgb.tobytes()
        else:
            hh, ww = disp.shape
            data = f"P5 {ww} {hh} 255\n".encode() + disp.tobytes()
        self.photo = tk.PhotoImage(data=data, format="PPM")
        self.video.config(image=self.photo, text="")

    # ---------- misc
    def choose_folder(self):
        d = filedialog.askdirectory(initialdir=str(self.out_dir if self.out_dir.exists() else Path.home()),
                                    title="Choose where to save images and videos")
        if d:
            self.out_dir = Path(d)
            self.out_label.config(text=self._short(self.out_dir))
            self._save_cfg()

    def open_folder(self):
        import subprocess
        self.out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["open", str(self.out_dir)])

    def on_close(self):
        if self.recorder and not messagebox.askyesno(APP_NAME, "A recording is in progress. Stop it and quit?"):
            return
        self.stop_record("Stopped: app closed")
        self._save_cfg()
        self.cam.stop()
        self.cam.join(timeout=3)
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
