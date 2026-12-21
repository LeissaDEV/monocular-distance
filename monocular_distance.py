#!/usr/bin/env python3
"""
Distance to an object with a single camera (monocular distance estimation).

Idea: pinhole camera model / similar triangles.
    distance = (real_width * focal_length_px) / width_in_image_px

Depth does not come "for free" from one camera: you need to know the object's
real size and calibrate the camera once. There are 3 measuring modes:

  aruco  : Finds a printed ArUco marker and computes distance from its 3D pose
           with solvePnP. The most accurate mode (same idea as AprilTags in FRC).
  select : You select the object with the mouse, a CSRT tracker follows it, and
           distance is computed from its width. Works for any object.
  yolo   : (optional, `pip install ultralytics`) Finds objects automatically with
           YOLO and estimates distance from a known average size per class.

Example usage:
  # 1) Calibration: place the object exactly 50 cm from the camera, 7 cm wide
  python monocular_distance.py calibrate --distance 50 --width 7

  # 2) Measuring
  python monocular_distance.py select --width 7
  python monocular_distance.py select --width 22 --dim height --log measurements.csv   # bottle height
  python monocular_distance.py aruco  --marker-size 5      # marker side 5 cm
  python monocular_distance.py yolo

  # To print a marker:
  python monocular_distance.py make-marker --id 0

Keys: q / ESC = quit, r = (select mode) reselect the object
Units: whatever unit you give (cm) is the unit you get back.
"""

import argparse
import json
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

# The calibration file lives next to the script, so it is found whichever folder you run from.
CALIB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")

# Rough average real sizes (cm) for YOLO (COCO) classes, and which dimension
# to measure. A person's width changes a lot with pose; height is more stable.
# These are estimates; adjust them for your own objects.
KNOWN_SIZES_CM = {
    "person": (170.0, "height"),
    "bottle": (23.0, "height"),
    "cup": (9.5, "height"),
    "cell phone": (7.5, "width"),
    "laptop": (33.0, "width"),
    "keyboard": (44.0, "width"),
    "mouse": (6.5, "width"),
    "book": (15.0, "width"),
    "chair": (45.0, "width"),
    "sports ball": (22.0, "width"),
    "car": (180.0, "width"),
}


# ---------------------------------------------------------------- helpers
def load_calib(path=None):
    path = path or CALIB_FILE
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (ValueError, OSError) as e:
        print(f"[warn] Could not read {path} ({e}), continuing without calibration.")
        return None


def save_calib(data, path=None):
    path = path or CALIB_FILE
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[ok] Calibration saved -> {path}: {data}")


_warned_aspect = False


def focal_from_calib(frame_w, calib, fallback_fov_deg=70.0, frame_h=None):
    """Returns the saved focal length; if there is none, estimates it from the horizontal FOV."""
    global _warned_aspect
    if calib and "focal_px" in calib:
        # Scale if calibration was done at a different resolution
        cw = calib.get("frame_w", frame_w)
        scale = frame_w / cw
        ch = calib.get("frame_h")
        if frame_h and ch and not _warned_aspect and abs(frame_h / frame_w - ch / cw) > 0.01:
            _warned_aspect = True
            print(f"[warn] Calibration was done at {cw}x{ch}, the camera now gives "
                  f"{frame_w}x{frame_h}. The aspect ratio differs, so results may drift; recalibrate.")
        return calib["focal_px"] * scale, True
    # Rough estimate: f = (W/2) / tan(FOV/2). MacBook cameras are ~70-80 degrees.
    f = (frame_w / 2) / np.tan(np.radians(fallback_fov_deg / 2))
    return f, False


def distance_from_width(real_width, focal_px, pixel_width):
    if pixel_width is None or pixel_width <= 1:
        return None
    return real_width * focal_px / pixel_width


class Smoother:
    """Suppresses jitter: first the median of the last N values (drops sudden
    spikes), then an EMA (smooth transitions). Also reports a ± spread (how
    noisy the measurement is)."""

    def __init__(self, n=9, alpha=0.35, jump=0.25):
        self.buf = deque(maxlen=n)
        self.alpha = alpha
        self.jump = jump  # reset the EMA on a jump larger than 25% (the object really moved)
        self.ema = None

    def __call__(self, v):
        if v is None:
            return None
        self.buf.append(v)
        med = float(np.median(self.buf))
        if self.ema is None or abs(med - self.ema) / max(self.ema, 1e-6) > self.jump:
            self.ema = med
        else:
            self.ema = self.alpha * med + (1 - self.alpha) * self.ema
        return self.ema

    def spread(self):
        """Half the interquartile range of recent measurements (approx. ± error)."""
        if len(self.buf) < 3:
            return None
        q1, q3 = np.percentile(self.buf, [25, 75])
        return float(q3 - q1) / 2

    def reset(self):
        self.buf.clear()
        self.ema = None


def is_black(frame, thresh=8.0):
    return frame is None or float(frame.mean()) < thresh


def open_camera(index, warmup_sec=3.0):
    """Opens the camera and waits for it to warm up.

    macOS cameras give pitch-black frames for the first ~0.5-2 s. If such a frame
    goes to selection you see a black screen, so we wait for a non-black frame.
    """
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap = cv2.VideoCapture(index)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"[error] Could not open camera {index}. On macOS, give Terminal camera access "
                 "(System Settings > Privacy & Security > Camera), then restart Terminal.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("[..] Camera warming up...")
    t0 = time.time()
    frame = None
    while time.time() - t0 < warmup_sec:
        ok, frame = cap.read()
        if ok and not is_black(frame):
            break
        time.sleep(0.03)
    if frame is None:
        sys.exit(f"[error] Camera {index} opened but gives no frames. Another app "
                 "(Zoom, FaceTime, a browser) may be using it, or try --camera 1.")
    if is_black(frame):
        print(f"[warn] Still getting black frames after {warmup_sec:.0f} s. Without camera "
              "permission macOS returns a black image. Make sure the lens is not covered and "
              "Terminal has camera access. Continuing...")
    else:
        print(f"[ok] Camera ready ({frame.shape[1]}x{frame.shape[0]}, {time.time() - t0:.1f} s)")
    return cap


def read_frame(cap):
    ok, frame = cap.read()
    if not ok or frame is None:
        sys.exit("[error] Could not read a frame from the camera (was it disconnected?).")
    return frame


def live_select(cap, window, prompt):
    """Shows a live preview; SPACE/s freezes the frame and lets you select the object.

    Returns: (frame, (x, y, w, h)), or None if the user quits.
    """
    while True:
        frame = None
        while True:
            frame = read_frame(cap)
            show = frame.copy()
            draw_label(show, prompt, (10, 30))
            draw_label(show, "SPACE/s = freeze and select   q = quit", (10, 65), (255, 255, 255))
            if is_black(frame):
                draw_label(show, "Frame is BLACK - check camera permission / lens", (10, 100), (0, 0, 255))
            cv2.imshow(window, show)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                print("[info] User quit.")
                return None
            if k in (32, ord("s")):
                if is_black(frame):
                    print("[warn] This frame is black, cannot select. Try again once there is an image.")
                    continue
                break
        print("[..] Draw a box around the object with the mouse, then SPACE or ENTER. (c = cancel)")
        roi = cv2.selectROI(window, frame, showCrosshair=True, fromCenter=False)
        roi = tuple(int(v) for v in roi)
        if roi[2] < 5 or roi[3] < 5:
            print("[warn] No box drawn or it is too small (cancelled). Back to live view.")
            continue
        print(f"[ok] Selected box: x={roi[0]} y={roi[1]} w={roi[2]} h={roi[3]}")
        return frame, roi


def snap_to_object(frame, roi):
    """Fits a hand-drawn box to the object's actual color boundary.

    Hand drawing is usually off by a few pixels; on a 70 px object at 50 cm a
    4 px error means ~6% distance error. Leaves the box as is if colors don't separate.
    """
    cm = ColorModel(frame, roi)
    snapped = cm.refine(frame, roi)
    if snapped is None:
        return roi, False
    # Don't trust it if it differs a lot from the selection (may have leaked into the background)
    if not (0.8 < snapped[2] / roi[2] < 1.25 and 0.8 < snapped[3] / roi[3] < 1.25):
        return roi, False
    return tuple(int(v) for v in snapped), True


def draw_label(img, text, org, color=(0, 255, 0)):
    x, y = org
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 6, y + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def hud(img, focal_ok):
    if not focal_ok:
        draw_label(img, "NOT CALIBRATED - distance is a rough guess", (10, img.shape[0] - 10),
                   (0, 165, 255))


# ---------------------------------------------------------------- calibration
def cmd_calibrate(args):
    """Put the object at a known distance, select it a few times -> median focal length (px).

    A hand-drawn box is off by a few pixels; taking several samples and the
    median greatly reduces calibration error.
    """
    cap = open_camera(args.camera)
    dim_i = 2 if args.dim == "width" else 3
    focals = []
    frame_w = frame_h = None
    try:
        for i in range(args.samples):
            got = live_select(cap, "calibration",
                              f"Sample {i + 1}/{args.samples}: object exactly {args.distance:g} cm away")
            if got is None:
                break
            frame, roi = got
            frame_h, frame_w = frame.shape[:2]
            if not args.no_snap:
                roi2, snapped = snap_to_object(frame, roi)
                if snapped:
                    print(f"[ok] Box snapped to the object's edge: {roi[dim_i]} px -> {roi2[dim_i]} px")
                    roi = roi2
            f = roi[dim_i] * args.distance / args.width
            focals.append(f)
            print(f"[ok] Sample {i + 1}: {roi[dim_i]} px -> focal {f:.1f} px")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    if not focals:
        sys.exit("[error] No samples taken, calibration not saved.")
    focal = float(np.median(focals))
    if len(focals) > 1:
        rel = (max(focals) - min(focals)) / focal * 100
        print(f"[info] Spread between samples: {rel:.1f}%" +
              ("  (high! draw the boxes more carefully on the object's edges)" if rel > 8 else ""))
    save_calib({"focal_px": focal, "frame_w": frame_w, "frame_h": frame_h, "dim": args.dim,
                "ref_width": args.width, "ref_distance": args.distance,
                "samples": [round(x, 1) for x in focals]})


# ---------------------------------------------------------------- select mode
def make_tracker(quiet=False):
    for name in ("TrackerCSRT_create", "TrackerKCF_create"):
        for mod in (cv2, getattr(cv2, "legacy", None)):
            if mod is not None and hasattr(mod, name):
                try:
                    t = getattr(mod, name)()
                    if not quiet:
                        print(f"[ok] Tracker: {name}")
                    return t
                except cv2.error as e:
                    print(f"[warn] Could not create {name}: {e}")
    sys.exit("[error] No tracker available. Install `pip install opencv-contrib-python`.")


class ColorModel:
    """Builds a color model of the selected object (object / background ratio histogram).

    It is used for two things:
      1) refine(): the tracker box scales with a lag; finding the object's real
         boundary by color fixes the width -> more accurate distance.
      2) coverage(): if the object's color is no longer inside the box, the tracker drifted.
    """

    def __init__(self, frame, roi):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        x, y, w, h = roi
        H, W = frame.shape[:2]
        obj_mask = np.zeros((H, W), np.uint8)
        # Inner 70% of the box, to avoid background left at the edges
        cv2.rectangle(obj_mask, (x + int(w * .15), y + int(h * .15)),
                      (x + int(w * .85), y + int(h * .85)), 255, -1)
        bg_mask = np.zeros((H, W), np.uint8)
        pad = max(w, h) // 2
        cv2.rectangle(bg_mask, (max(x - pad, 0), max(y - pad, 0)),
                      (min(x + w + pad, W), min(y + h + pad, H)), 255, -1)
        cv2.rectangle(bg_mask, (x, y), (x + w, y + h), 0, -1)
        valid = cv2.inRange(hsv, (0, 30, 30), (180, 255, 255))  # drop very dark/grey pixels
        bins, rng = [30, 32], [0, 180, 0, 256]
        ho = cv2.calcHist([hsv], [0, 1], cv2.bitwise_and(obj_mask, valid), bins, rng)
        hb = cv2.calcHist([hsv], [0, 1], cv2.bitwise_and(bg_mask, valid), bins, rng)
        ho /= max(ho.sum(), 1)
        hb /= max(hb.sum(), 1)
        ratio = ho / (ho + hb + 1e-6)
        ratio[ho < 0.002] = 0
        self.hist = (ratio * 255).astype(np.float32)
        # Is the object colorful/distinct enough? If not, refine is not used.
        self.usable = float(ho[ratio > 0.6].sum()) > 0.4
        self.base_cov = None
        if self.usable:
            self.base_cov = self.coverage(frame, roi) or None
            if not self.base_cov or self.base_cov < 0.25:
                self.usable = False

    def _backproject(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        bp = cv2.calcBackProject([hsv], [0, 1], self.hist, [0, 180, 0, 256], 1)
        valid = cv2.inRange(hsv, (0, 30, 30), (180, 255, 255))
        return cv2.bitwise_and(bp, valid)

    def coverage(self, frame, box):
        x, y, w, h = [int(v) for v in box]
        x0, y0 = max(x, 0), max(y, 0)
        patch = frame[y0:max(y + h, 0), x0:max(x + w, 0)]
        if patch.size == 0:
            return 0.0
        bp = self._backproject(patch)
        return float((bp > 100).mean())

    def refine(self, frame, box):
        """Finds the object's color boundary around the tracker box. None on failure."""
        if not self.usable:
            return None
        H, W = frame.shape[:2]
        x, y, w, h = [int(v) for v in box]
        cx, cy = x + w // 2, y + h // 2
        sx0, sy0 = max(x - w // 2, 0), max(y - h // 2, 0)
        sx1, sy1 = min(x + w + w // 2, W), min(y + h + h // 2, H)
        win = frame[sy0:sy1, sx0:sx1]
        if win.size == 0:
            return None
        bp = self._backproject(win)
        _, m = cv2.threshold(cv2.GaussianBlur(bp, (5, 5), 0), 100, 255, cv2.THRESH_BINARY)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k, iterations=2)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # The object may split into several pieces because of a label/logo: merge
        # every meaningful piece whose center lies inside the tracker box.
        bx0, by0 = x - sx0, y - sy0
        parts = []
        for c in cnts:
            if cv2.contourArea(c) < 0.03 * w * h:
                continue
            mo = cv2.moments(c)
            if mo["m00"] == 0:
                continue
            px_, py_ = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
            if bx0 <= px_ <= bx0 + w and by0 <= py_ <= by0 + h:
                parts.append(c)
        if not parts:
            return None
        best = np.vstack(parts)
        rx, ry, rw, rh = cv2.boundingRect(best)
        # Reject implausible results (merged with background, fragmented, etc.)
        if not (0.6 < rw / w < 1.6 and 0.6 < rh / h < 1.6):
            return None
        if sum(cv2.contourArea(c) for c in parts) < 0.35 * rw * rh:
            return None
        return (sx0 + rx, sy0 + ry, rw, rh)


class Reacquirer:
    """When the object is lost, tries to find it again with multi-scale template matching."""

    SCALES = (0.5, 0.63, 0.8, 1.0, 1.25, 1.6, 2.0)

    def __init__(self, frame, roi, thresh=0.62):
        self.thresh = thresh
        self.update(frame, roi)

    def update(self, frame, roi):
        x, y, w, h = [int(v) for v in roi]
        patch = frame[max(y, 0):max(y + h, 0), max(x, 0):max(x + w, 0)]
        if patch.size:
            self.tpl = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

    def search(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        f = 0.5  # search at half resolution -> faster
        gs = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        best = (0.0, None)
        for sc in self.SCALES:
            tw, th = int(self.tpl.shape[1] * sc * f), int(self.tpl.shape[0] * sc * f)
            if tw < 8 or th < 8 or tw >= gs.shape[1] or th >= gs.shape[0]:
                continue
            t = cv2.resize(self.tpl, (tw, th), interpolation=cv2.INTER_AREA)
            r = cv2.matchTemplate(gs, t, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(r)
            if mx > best[0]:
                best = (mx, (int(loc[0] / f), int(loc[1] / f), int(tw / f), int(th / f)))
        return best if best[0] >= self.thresh else (best[0], None)


def draw_panel(img, lines):
    """Semi-transparent info panel in the top left."""
    pad, lh = 10, 26
    w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0] for t, _ in lines) + 2 * pad
    h = lh * len(lines) + pad
    ov = img.copy()
    cv2.rectangle(ov, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.55, img, 0.45, 0, img)
    for i, (t, c) in enumerate(lines):
        cv2.putText(img, t, (pad, pad + lh * i + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)


def cmd_select(args):
    cap = open_camera(args.camera)
    calib = load_calib()
    if calib is None:
        print(f"[warn] {CALIB_FILE} not found. Distance will be a rough guess. "
              "Run `calibrate` first.")
    elif calib.get("dim", "width") != args.dim:
        print(f"[warn] Calibration was done with '{calib.get('dim', 'width')}', you are measuring "
              f"'{args.dim}'. The focal length is the same, so that's fine; just make sure --width "
              f"is the object's {args.dim}.")
    dim_i = 2 if args.dim == "width" else 3
    log = None
    if args.log:
        log = open(args.log, "a", buffering=1)  # line-buffered: data survives a crash
        if log.tell() == 0:
            log.write("time,px,distance_cm,raw_cm,source\n")
        print(f"[ok] Writing measurements to {args.log}")

    smooth = Smoother()
    win = "distance"
    tracker = color = reacq = None
    lost = frames_since_reinit = 0
    last_fps_t, fps, fps_n = time.time(), 0.0, 0
    try:
        while True:
            if tracker is None:
                got = live_select(cap, win, f"Show the object to measure ({args.width:g} cm {args.dim})")
                if got is None:
                    break
                frame, roi = got
                if not args.no_snap:
                    roi2, snapped = snap_to_object(frame, roi)
                    if snapped:
                        print(f"[ok] Box snapped to the object's edge: {roi} -> {roi2}")
                        roi = roi2
                tracker = make_tracker()
                try:
                    tracker.init(frame, roi)
                except cv2.error as e:
                    sys.exit(f"[error] Could not start the tracker: {e}")
                color = ColorModel(frame, roi)
                reacq = Reacquirer(frame, roi)
                print("[ok] Color refinement: " + ("ON" if color.usable else
                      "OFF (object does not stand out from the background by color, using only the tracker box)"))
                smooth.reset()
                lost = frames_since_reinit = 0
                print("[ok] Tracking started. r = reselect, q = quit")
                continue

            frame = read_frame(cap)
            focal, focal_ok = focal_from_calib(frame.shape[1], calib, frame_h=frame.shape[0])
            view = frame.copy()
            found, box = tracker.update(frame)
            frames_since_reinit += 1

            # Even if the tracker says "found", it drifted if the object's color is gone from the box
            if found and color.usable:
                cov = color.coverage(frame, box)
                if cov < 0.35 * color.base_cov:
                    found = False

            src = "-"
            raw = d = px = None
            if found:
                lost = 0
                meas_box, src = tuple(int(v) for v in box), "tracker"
                ref = color.refine(frame, box)
                if ref is not None:
                    meas_box, src = ref, "color"
                    # Fix the tracker's scale if it is off by more than 15% (CSRT adapts scale slowly)
                    tw = box[dim_i]
                    if frames_since_reinit > 10 and abs(ref[dim_i] - tw) / max(tw, 1) > 0.15:
                        try:
                            t2 = make_tracker(quiet=True)
                            t2.init(frame, tuple(int(v) for v in ref))
                            tracker, frames_since_reinit = t2, 0
                        except cv2.error:
                            pass  # if the fix fails, keep the old tracker
                if frames_since_reinit == 0 or frames_since_reinit % 30 == 0:
                    reacq.update(frame, meas_box)
                x, y, w, h = meas_box
                px = meas_box[dim_i]
                raw = distance_from_width(args.width, focal, px)
                d = smooth(raw)
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
                if d is not None:
                    draw_label(view, f"{d:.1f} cm", (x, max(y - 8, 25)))
            else:
                lost += 1
                if lost == 1:
                    print("[warn] Object lost, searching automatically... (r = reselect manually)")
                if lost % 5 == 0:
                    score, hit = reacq.search(frame)
                    if hit is not None:
                        tracker = make_tracker(quiet=True)
                        tracker.init(frame, tuple(int(v) for v in hit))
                        frames_since_reinit = 0
                        smooth.reset()
                        lost = 0
                        print(f"[ok] Object found again (similarity {score:.2f})")
                draw_label(view, "Object lost - searching... (r = reselect)",
                           (10, view.shape[0] - 45), (0, 0, 255))

            # FPS
            fps_n += 1
            if time.time() - last_fps_t >= 1.0:
                fps = fps_n / (time.time() - last_fps_t)
                last_fps_t, fps_n = time.time(), 0

            sp = smooth.spread()
            lines = [(f"Distance: {d:.1f} cm" + (f"  +/-{sp:.1f}" if sp is not None else "")
                      if d is not None else "Distance: --", (0, 255, 0)),
                     (f"{args.dim}: {px if px is not None else '-'} px   source: {src}", (255, 255, 255)),
                     (f"focal: {focal:.0f} px " + ("(calibrated)" if focal_ok else "(GUESS)"),
                      (255, 255, 255) if focal_ok else (0, 165, 255)),
                     (f"FPS: {fps:.0f}", (200, 200, 200))]
            draw_panel(view, lines)
            cv2.imshow(win, view)

            if log is not None and d is not None:
                log.write(f"{time.time():.3f},{px},{d:.2f},{raw:.2f},{src}\n")

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                print("[info] User quit.")
                break
            if k == ord("r"):
                tracker = None
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if log is not None:
            log.close()


# ---------------------------------------------------------------- aruco mode
def aruco_detector(dict_name):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    return cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())


def marker_distances(frame, detector, marker_size, focal):
    """Returns (id, corners, straight-line distance to the camera) for each marker."""
    h, w = frame.shape[:2]
    K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros(5)
    s = marker_size / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)
    corners, ids, _ = detector.detectMarkers(frame)
    out = []
    if ids is None:
        return out
    for c, i in zip(corners, ids.flatten()):
        ok, rvec, tvec = cv2.solvePnP(obj, c.reshape(4, 2).astype(np.float64), K, dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            out.append((int(i), c, float(np.linalg.norm(tvec)), rvec, tvec, K))
    return out


def cmd_aruco(args):
    cap = open_camera(args.camera)
    calib = load_calib()
    det = aruco_detector(args.dict)
    smoothers = {}
    try:
        while True:
            frame = read_frame(cap)
            focal, focal_ok = focal_from_calib(frame.shape[1], calib, frame_h=frame.shape[0])
            view = frame.copy()  # draw on a separate copy so detection is not affected
            found = marker_distances(frame, det, args.marker_size, focal)
            for mid, c, d, rvec, tvec, K in found:
                d = smoothers.setdefault(mid, Smoother())(d)
                cv2.aruco.drawDetectedMarkers(view, [c], np.array([[mid]]))
                cv2.drawFrameAxes(view, K, np.zeros(5), rvec, tvec, args.marker_size / 2)
                p = c.reshape(4, 2)[0].astype(int)
                draw_label(view, f"id {mid}: {d:.1f} cm", (int(p[0]), max(int(p[1]) - 10, 25)))
            hud(view, focal_ok)
            cv2.imshow("distance (aruco)", view)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def cmd_make_marker(args):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    img = cv2.aruco.generateImageMarker(d, args.id, 600)
    img = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    name = f"marker_{args.id}.png"
    cv2.imwrite(name, img)
    print(f"[ok] Wrote {name}. Print it, measure the side of the BLACK square with a ruler, "
          "and pass that value to --marker-size.")


# ---------------------------------------------------------------- yolo mode
def cmd_yolo(args):
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("[error] Install `pip install ultralytics`.")
    model = YOLO(args.model)
    cap = open_camera(args.camera)
    calib = load_calib()
    try:
        while True:
            frame = read_frame(cap)
            H, W = frame.shape[:2]
            focal, focal_ok = focal_from_calib(W, calib, frame_h=H)
            res = model(frame, verbose=False, conf=args.conf)[0]
            for b in res.boxes:
                name = model.names[int(b.cls)]
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
                size = KNOWN_SIZES_CM.get(name)
                if size is None:
                    draw_label(frame, f"{name} (size unknown)", (x1, max(y1 - 5, 25)), (200, 200, 200))
                    continue
                real, dim = size
                px = (y2 - y1) if dim == "height" else (x2 - x1)
                # If the box touches the frame edge the object is cut off -> size incomplete, distance wrong
                cut = (y1 <= 2 or y2 >= H - 2) if dim == "height" else (x1 <= 2 or x2 >= W - 2)
                d = distance_from_width(real, focal, px)
                if d is None:
                    continue
                txt = f"{name}: ~{d:.0f} cm" + (" (cut off!)" if cut else "")
                draw_label(frame, txt, (x1, max(y1 - 5, 25)), (0, 165, 255) if cut else (0, 255, 0))
            hud(frame, focal_ok)
            cv2.imshow("distance (yolo)", frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


# ---------------------------------------------------------------- main
def main():
    def positive(v):
        v = float(v)
        if v <= 0:
            raise argparse.ArgumentTypeError("must be greater than 0")
        return v

    cam = argparse.ArgumentParser(add_help=False)
    cam.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p = argparse.ArgumentParser(description="Distance to an object with a single camera")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", parents=[cam], help="compute focal length from a known distance")
    c.add_argument("--distance", type=positive, required=True, help="real distance to the camera (cm)")
    c.add_argument("--width", type=positive, required=True, help="real width of the object (cm)")
    c.add_argument("--no-snap", action="store_true", help="don't auto-fit the box to the object's edges")
    c.add_argument("--samples", type=int, default=3, help="how many selections to take (median is used)")
    c.add_argument("--dim", choices=["width", "height"], default="width",
                   help="measure width or height (height is better for tall objects like bottles)")
    c.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("select", parents=[cam], help="select an object with the mouse and track it")
    s.add_argument("--width", type=positive, required=True,
                   help="real size of the object (cm); its height if --dim height")
    s.add_argument("--dim", choices=["width", "height"], default="width",
                   help="measure width or height")
    s.add_argument("--no-snap", action="store_true", help="don't auto-fit the box to the object's edges")
    s.add_argument("--log", help="append measurements to this CSV file (e.g. measurements.csv)")
    s.set_defaults(func=cmd_select)

    a = sub.add_parser("aruco", parents=[cam], help="precise measurement with ArUco markers")
    a.add_argument("--marker-size", type=positive, required=True, help="marker side length (cm)")
    a.add_argument("--dict", default="DICT_4X4_50")
    a.set_defaults(func=cmd_aruco)

    m = sub.add_parser("make-marker", help="generate a printable ArUco marker")
    m.add_argument("--id", type=int, default=0)
    m.add_argument("--dict", default="DICT_4X4_50")
    m.set_defaults(func=cmd_make_marker)

    y = sub.add_parser("yolo", parents=[cam], help="automatic detection with YOLO + distance")
    y.add_argument("--model", default="yolov8n.pt")
    y.add_argument("--conf", type=float, default=0.5)
    y.set_defaults(func=cmd_yolo)

    args = p.parse_args()
    if getattr(args, "samples", 1) < 1:
        p.error("--samples must be at least 1")
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\n[info] Stopped with Ctrl+C.")


if __name__ == "__main__":
    main()
