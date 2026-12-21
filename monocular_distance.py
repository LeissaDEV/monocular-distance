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

Keys: q / ESC = quit, r = (select mode) reselect the object, m = (select mode) show the color mask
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

    def __init__(self, n=5, alpha=0.5, jump=0.15):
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


class RecordingCapture:
    """Wraps a capture and saves every raw frame to a video file (--record).

    A recording of a failure can be replayed exactly with --video, which is the
    only reliable way to debug tracking problems seen on a real camera.
    """

    def __init__(self, cap, path, fps=30.0):
        self.cap, self.path, self.fps, self.writer = cap, path, fps, None

    def read(self):
        ok, frame = self.cap.read()
        if ok and frame is not None:
            if self.writer is None:
                h, w = frame.shape[:2]
                self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"),
                                              self.fps, (w, h))
                if not self.writer.isOpened():
                    sys.exit(f"[error] Could not write {self.path}")
                print(f"[ok] Recording the camera to {self.path}")
            self.writer.write(frame)
        return ok, frame

    def release(self):
        if self.writer is not None:
            self.writer.release()
            print(f"[ok] Recording saved: {self.path}")
        self.cap.release()

    def __getattr__(self, name):
        return getattr(self.cap, name)


def open_source(args):
    """Camera (default), or a video file with --video; optionally recorded with --record."""
    if getattr(args, "video", None):
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            sys.exit(f"[error] Could not open video {args.video}")
        print(f"[ok] Playing {args.video} instead of the camera")
    else:
        cap = open_camera(args.camera)
    if getattr(args, "record", None):
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap = RecordingCapture(cap, args.record, fps if 1 < fps < 121 else 30.0)
    return cap


def read_frame(cap):
    ok, frame = cap.read()
    if not ok or frame is None:
        if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:  # a video file, not a camera
            sys.exit("[info] End of the video.")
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
    cap = open_source(args)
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
# VitTrack: a small neural-network tracker built into OpenCV (>= 4.9). On real webcam
# footage (a white AirPods case held in hand in front of a white wall) CSRT slid onto
# the wall, VitTrack stayed on the case the whole time, at ~2-3 ms per frame.
VIT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vittrack.onnx")
VIT_URL = ("https://raw.githubusercontent.com/opencv/opencv_extra/4.x/"
           "testdata/dnn/onnx/models/vitTracker.onnx")
VIT_SHA256 = "4cbc4639c6967746a0523c22fcd284833cb0d0011ba1d811e00dfe9327ad2b02"
VIT_MIN_SCORE = 0.2  # below this VitTrack is not looking at the object any more
TRACKER_KIND = "vit"  # set from --tracker


def ensure_vit_model():
    """Downloads the VitTrack model (~0.7 MB) next to the script on first use."""
    import hashlib
    if os.path.exists(VIT_MODEL):
        return True
    print(f"[..] Downloading the VitTrack model (0.7 MB) to {VIT_MODEL} ...")
    try:
        import urllib.request
        data = urllib.request.urlopen(VIT_URL, timeout=30).read()
    except Exception as e:  # no internet, proxy, ...
        print(f"[warn] Could not download the model ({e}). Falling back to CSRT. "
              f"You can download it yourself from {VIT_URL} and save it as {VIT_MODEL}.")
        return False
    if hashlib.sha256(data).hexdigest() != VIT_SHA256:
        print("[warn] Downloaded model has the wrong checksum, not using it. Falling back to CSRT.")
        return False
    with open(VIT_MODEL, "wb") as f:
        f.write(data)
    return True


def make_tracker(quiet=False):
    """Returns (tracker, kind). kind is 'vit' or 'csrt'."""
    global TRACKER_KIND
    if TRACKER_KIND == "vit":
        if hasattr(cv2, "TrackerVit_create") and ensure_vit_model():
            try:
                p = cv2.TrackerVit_Params()
                p.net = VIT_MODEL
                t = cv2.TrackerVit_create(p)
                if not quiet:
                    print("[ok] Tracker: VitTrack (neural network)")
                return t, "vit"
            except cv2.error as e:
                print(f"[warn] Could not start VitTrack: {e}")
        elif not hasattr(cv2, "TrackerVit_create"):
            print("[warn] This OpenCV has no VitTrack (needs >= 4.9). Falling back to CSRT.")
        TRACKER_KIND = "csrt"  # don't retry the download every time
    for name in ("TrackerCSRT_create", "TrackerKCF_create"):
        for mod in (cv2, getattr(cv2, "legacy", None)):
            if mod is not None and hasattr(mod, name):
                try:
                    t = getattr(mod, name)()
                    if not quiet:
                        print(f"[ok] Tracker: {name}")
                    return t, "csrt"
                except cv2.error as e:
                    print(f"[warn] Could not create {name}: {e}")
    sys.exit("[error] No tracker available. Install `pip install opencv-contrib-python`.")


class ColorModel:
    """Builds a color model of the selected object (object / background ratio histogram).

    It is used for two things:
      1) refine(): the tracker box scales with a lag; finding the object's real
         boundary by color fixes the width -> more accurate distance.
      2) coverage(): if the object's color is no longer inside the box, the tracker drifted.

    Guards against mixing up colors:
      - the background model uses the local ring AND the whole frame, so colors
        that appear anywhere in the scene (desk, wall, skin) are down-weighted;
      - only the blob under the tracker center is used, plus pieces that are
        mostly inside the tracker box (label/logo splits), never a neighbor
        of the same color;
      - the size is the median of per-row (or per-column) spans, so a hand or
        another blob touching one part of the object does not widen it;
      - the model slowly adapts to lighting changes, only while measurements are stable.
    """

    VALID_LO, VALID_HI = (0, 40, 40), (180, 255, 255)  # drop very dark/grey pixels
    BINS, RANGES = [36, 32], [0, 180, 0, 256]

    def __init__(self, frame, roi):
        self.hist = None
        ratio, ho = self._ratio_hist(frame, roi)
        self.hist = ratio
        # Is the object colorful/distinct enough? If not, refine is not used.
        self.usable = float(ho[ratio > 150].sum()) > 0.4
        self.base_cov = None
        if self.usable:
            self.base_cov = self.coverage(frame, roi) or None
            if not self.base_cov or self.base_cov < 0.25:
                self.usable = False

    def _ratio_hist(self, frame, roi):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        x, y, w, h = [int(v) for v in roi]
        H, W = frame.shape[:2]
        valid = cv2.inRange(hsv, self.VALID_LO, self.VALID_HI)
        obj_mask = np.zeros((H, W), np.uint8)
        # Inner 70% of the box, to avoid background left at the edges
        cv2.rectangle(obj_mask, (x + int(w * .15), y + int(h * .15)),
                      (x + int(w * .85), y + int(h * .85)), 255, -1)
        ring = np.zeros((H, W), np.uint8)
        pad = max(w, h) // 2
        cv2.rectangle(ring, (max(x - pad, 0), max(y - pad, 0)),
                      (min(x + w + pad, W), min(y + h + pad, H)), 255, -1)
        cv2.rectangle(ring, (x, y), (x + w, y + h), 0, -1)
        glob = np.full((H, W), 255, np.uint8)
        cv2.rectangle(glob, (x, y), (x + w, y + h), 0, -1)
        ho = cv2.calcHist([hsv], [0, 1], cv2.bitwise_and(obj_mask, valid), self.BINS, self.RANGES)
        hr = cv2.calcHist([hsv], [0, 1], cv2.bitwise_and(ring, valid), self.BINS, self.RANGES)
        hg = cv2.calcHist([hsv], [0, 1], cv2.bitwise_and(glob, valid), self.BINS, self.RANGES)
        ho /= max(ho.sum(), 1)
        hb = 0.6 * hr / max(hr.sum(), 1) + 0.4 * hg / max(hg.sum(), 1)
        # Blur the histogram a little so small hue shifts (lighting) don't drop to 0
        ho_s = cv2.GaussianBlur(ho, (3, 3), 0)
        ratio = ho_s / (ho_s + 1.5 * hb + 1e-6)
        ratio[ho_s < 0.002] = 0
        return (ratio * 255).astype(np.float32), ho

    def adapt(self, frame, box, rate=0.05):
        """Slowly blend in the object's current colors (lighting / white balance drift)."""
        ratio, _ = self._ratio_hist(frame, box)
        self.hist = ((1 - rate) * self.hist + rate * ratio).astype(np.float32)
        cov = self.coverage(frame, box)
        if cov > 0 and self.base_cov:
            self.base_cov = (1 - rate) * self.base_cov + rate * cov

    def _backproject(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        bp = cv2.calcBackProject([hsv], [0, 1], self.hist, self.RANGES, 1)
        valid = cv2.inRange(hsv, self.VALID_LO, self.VALID_HI)
        return cv2.bitwise_and(bp, valid)

    def mask(self, frame):
        """Binary object mask for the whole frame (for the debug view)."""
        bp = self._backproject(frame)
        _, m = cv2.threshold(cv2.GaussianBlur(bp, (5, 5), 0), 110, 255, cv2.THRESH_BINARY)
        return m

    def coverage(self, frame, box):
        x, y, w, h = [int(v) for v in box]
        x0, y0 = max(x, 0), max(y, 0)
        patch = frame[y0:max(y + h, 0), x0:max(x + w, 0)]
        if patch.size == 0:
            return 0.0
        bp = self._backproject(patch)
        return float((bp > 110).mean())

    def refine(self, frame, box):
        """Finds the object's color boundary around the tracker box. None on failure."""
        if not self.usable:
            return None
        H, W = frame.shape[:2]
        x, y, w, h = [int(v) for v in box]
        if w < 6 or h < 6:
            return None
        sx0, sy0 = max(x - w // 2, 0), max(y - h // 2, 0)
        sx1, sy1 = min(x + w + w // 2, W), min(y + h + h // 2, H)
        win = frame[sy0:sy1, sx0:sx1]
        if win.size == 0:
            return None
        m = self.mask(win)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k, iterations=2)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return None
        bx0, by0 = x - sx0, y - sy0
        cx, cy = bx0 + w // 2, by0 + h // 2
        inbox = np.zeros(m.shape, np.uint8)
        cv2.rectangle(inbox, (bx0, by0), (bx0 + w - 1, by0 + h - 1), 1, -1)
        keep = np.zeros(n, bool)
        # 1) the blob under (or nearest to) the tracker center
        core = lab[min(max(cy, 0), m.shape[0] - 1), min(max(cx, 0), m.shape[1] - 1)]
        if core == 0:
            ys, xs = np.nonzero(lab * inbox)
            if len(xs) == 0:
                return None
            j = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
            core = lab[ys[j], xs[j]]
        keep[core] = True
        # 2) other pieces only if they are mostly INSIDE the tracker box (label splits),
        #    so a neighbor of the same color is never merged in
        inside = np.bincount(lab[inbox > 0].ravel(), minlength=n)
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if not keep[i] and area >= 0.03 * w * h and inside[i] >= 0.7 * area:
                keep[i] = True
        obj = keep[lab]
        # Robust size: median span over rows (width) and columns (height).
        # A hand or another blob touching only part of the object does not widen it.
        rows = np.nonzero(obj.any(axis=1))[0]
        cols = np.nonzero(obj.any(axis=0))[0]
        if len(rows) < 5 or len(cols) < 5:
            return None
        rw = self._median_span(obj, axis=1)
        rh = self._median_span(obj, axis=0)
        if rw is None or rh is None:
            return None
        # Center from the object's columns/rows that are actually "on" in most of the span
        rx = int(np.median([np.nonzero(r)[0][0] for r in obj[rows] if r.any()]))
        ry = int(np.median([np.nonzero(c)[0][0] for c in obj[:, cols].T if c.any()]))
        # Reject implausible results (merged with background, fragmented, etc.)
        if not (0.7 < rw / w < 1.4 and 0.7 < rh / h < 1.4):
            return None
        if obj.sum() < 0.35 * rw * rh:
            return None
        return (sx0 + rx, sy0 + ry, int(rw), int(rh))

    def find_near(self, frame, center, size_wh, radius):
        """After a fast move: the blob of the object's color closest to `center`
        whose size fits the object (allowing for motion blur). Returns a box or None."""
        H, W = frame.shape[:2]
        cx, cy = int(center[0]), int(center[1])
        r = int(radius)
        x0, y0 = max(cx - r, 0), max(cy - r, 0)
        x1, y1 = min(cx + r, W), min(cy + r, H)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        m = self.mask(frame[y0:y1, x0:x1])
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k, iterations=2)
        n, _, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        w0, h0 = size_wh
        best, best_d, count = None, None, 0
        for i in range(1, n):
            bx, by, bw, bh, area = stats[i]
            # the label/logo can split the object; blur can stretch it in one direction
            if not (0.4 * w0 < bw < 2.5 * w0 and 0.4 * h0 < bh < 2.5 * h0):
                continue
            if not (0.5 < (bw / w0) / (bh / h0) < 2.0) and not (bw > w0 or bh > h0):
                continue
            count += 1
            dist = np.hypot(cents[i][0] + x0 - cx, cents[i][1] + y0 - cy)
            if best_d is None or dist < best_d:
                best, best_d = (int(bx + x0), int(by + y0), int(bw), int(bh)), dist
        self.last_count = count  # how many plausible blobs were around
        if best is None:
            return None
        # Re-centre a box of the remembered size on the blob (blur makes the blob longer)
        bcx, bcy = best[0] + best[2] / 2, best[1] + best[3] / 2
        return (int(bcx - w0 / 2), int(bcy - h0 / 2), int(w0), int(h0))

    @staticmethod
    def _median_span(obj, axis):
        """Median of (last - first + 1) of the mask along each row (axis=1) / column (axis=0)."""
        lines = obj if axis == 1 else obj.T
        spans = []
        for ln in lines:
            nz = np.flatnonzero(ln)
            if len(nz):
                spans.append(nz[-1] - nz[0] + 1)
        if len(spans) < 5:
            return None
        spans = np.array(spans)
        # rows cut by a label/logo give short spans; ignore the clearly partial ones
        spans = spans[spans >= 0.5 * spans.max()]
        return float(np.median(spans))


class Reacquirer:
    """Keeps the object's appearance and finds it again when it is lost.

    - Templates: the one from your selection (always kept) plus up to 5 learned
      views as the object turns or tilts. New views are only learned while the
      measurement is stable, so a drifted tracker can't teach it the wrong object.
    - verify(): is the tracker box still showing *our* object? (catches the tracker
      sliding onto another target that has a similar color)
    - search(): multi-scale template matching; every candidate must also pass the
      color check and have a plausible size, otherwise it is not accepted.
    """

    SCALES = (0.5, 0.63, 0.8, 1.0, 1.25, 1.6, 2.0)

    def __init__(self, frame, roi, thresh=0.7):
        self.thresh = thresh
        self.orig = self._patch(frame, roi)
        self.views = [self.orig]  # learned looks of the object (it turns / tilts)

    @staticmethod
    def _patch(frame, roi):
        x, y, w, h = [int(v) for v in roi]
        patch = frame[max(y, 0):max(y + h, 0), max(x, 0):max(x + w, 0)]
        if patch.size == 0:
            return None
        return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

    def update(self, frame, roi):
        p = self._patch(frame, roi)
        if p is None or p.shape[0] < 8 or p.shape[1] < 8:
            return
        # Remember it as a new view only if it looks different from what we know;
        # keep the selection + the 5 most recent views.
        # Too different (< 0.4) means it is probably NOT our object any more (the tracker
        # slid onto a look-alike): never learn that. Turning objects change gradually.
        sim = self.similarity_patch(p)
        if 0.4 <= sim < 0.6:
            self.views.append(p)
            if len(self.views) > 6:
                del self.views[1]

    def similarity(self, frame, box):
        """0..1: how much the box content looks like the object (best of both templates)."""
        p = self._patch(frame, box)
        if p is None or p.shape[0] < 8 or p.shape[1] < 8:
            return 0.0
        return self.similarity_patch(p)

    def similarity_patch(self, p):
        best = 0.0
        for t in self.views:
            if t is None:
                continue
            q = cv2.resize(p, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_AREA)
            r = cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED)
            best = max(best, float(r.max()))
        return best

    def search(self, frame, color=None, last_size=None):
        """Returns (score, box) of the best verified candidate, or (best_score, None)."""
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        f = 0.5  # search at half resolution -> faster
        gs = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        cands = []
        for tpl in self.views:
            if tpl is None:
                continue
            for sc in self.SCALES:
                tw, th = int(tpl.shape[1] * sc * f), int(tpl.shape[0] * sc * f)
                if tw < 8 or th < 8 or tw >= gs.shape[1] or th >= gs.shape[0]:
                    continue
                t = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
                r = cv2.matchTemplate(gs, t, cv2.TM_CCOEFF_NORMED)
                for _ in range(3):  # top 3 peaks per scale
                    _, mx, _, loc = cv2.minMaxLoc(r)
                    if mx < self.thresh:
                        break
                    cands.append((mx, (int(loc[0] / f), int(loc[1] / f), int(tw / f), int(th / f))))
                    cv2.rectangle(r, (loc[0] - tw // 2, loc[1] - th // 2),
                                  (loc[0] + tw // 2, loc[1] + th // 2), -1, -1)
        best_score = max([c[0] for c in cands], default=0.0)
        for score, box in sorted(cands, key=lambda c: -c[0]):
            if last_size and not (0.6 < box[2] / last_size < 1.6):
                continue  # objects don't change size that much while briefly lost
            if color is not None and color.usable and \
                    color.coverage(frame, box) < 0.5 * color.base_cov:
                continue  # looks similar in grey but the color is wrong -> another object
            return score, box
        return best_score, None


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


class ScaledTracker:
    """Thin wrapper around VitTrack / CSRT so it can be swapped/re-created in one place.

    (Tracking on a downscaled frame was tried for speed, but it made CSRT drift
    onto a hand holding the object, so tracking stays at full resolution.)
    """

    def __init__(self, frame, box):
        self.t, self.kind = make_tracker(quiet=True)
        self.t.init(frame, tuple(int(round(v)) for v in box))
        self.score = 1.0

    def update(self, frame):
        ok, b = self.t.update(frame)
        if self.kind == "vit":
            # VitTrack always returns a box; its confidence says whether it is the object
            self.score = float(self.t.getTrackingScore())
            ok = ok and self.score >= VIT_MIN_SCORE
        return ok, tuple(int(round(v)) for v in b)


def box_center(b):
    return np.array([b[0] + b[2] / 2.0, b[1] + b[3] / 2.0])


def cmd_select(args):
    cap = open_source(args)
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
            log.write("time,px,distance_cm,raw_cm,source,box_x,box_y,box_w,box_h\n")
        print(f"[ok] Writing measurements to {args.log}")

    smooth = Smoother()
    win = "distance"
    tracker = color = reacq = None
    show_mask = False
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
                make_tracker()  # prints which tracker is used / falls back / exits if none
                try:
                    tracker = ScaledTracker(frame, roi)
                except cv2.error as e:
                    sys.exit(f"[error] Could not start the tracker: {e}")
                color = ColorModel(frame, roi)
                reacq = Reacquirer(frame, roi)
                print("[ok] Color refinement: " + ("ON" if color.usable else
                      "OFF (object does not stand out from the background by color, using only the tracker box)"))
                smooth.reset()
                # --- tracking state
                box = tuple(roi)            # last good box
                vel = np.zeros(2)           # pixels / frame, for predicting fast moves
                lost = frames_since_reinit = stable = bad_looks = 0
                last_color_px = roi[dim_i]  # last accepted color measurement
                ref_size = tuple(roi[2:])   # object size (w, h) from the last good color fit
                was_moving, settle = False, 5
                pending = deque(maxlen=4)   # recent rejected color sizes (to accept a real new size)
                print("[ok] Tracking started. r = reselect, m = show color mask, q = quit")
                continue

            frame = read_frame(cap)
            focal, focal_ok = focal_from_calib(frame.shape[1], calib, frame_h=frame.shape[0])
            view = frame.copy()
            frames_since_reinit += 1
            size = max(box[2], box[3])
            pred = box_center(box) + vel  # where the object should be now

            found = False
            nbox = None
            vit = tracker.kind == "vit"
            if vit:
                # VitTrack keeps searching on its own after a loss and its confidence score
                # is reliable; the extra guards below were made for CSRT and only hurt it
                # (on real footage they made it re-lock onto a face).
                found, nbox = tracker.update(frame)
                if found and lost:
                    print(f"[ok] Object found again after {lost} frame(s)")
                    smooth.reset()
                    vel = np.zeros(2)
                    lost = 0
            elif not lost:
                found, nbox = tracker.update(frame)
                if found:
                    # A tracker that suddenly lands far from where the object was heading
                    # has jumped onto something else.
                    if np.linalg.norm(box_center(nbox) - pred) > 1.5 * size + 0.5 * np.linalg.norm(vel):
                        found = False
                if found and color.usable and color.coverage(frame, nbox) < 0.3 * color.base_cov:
                    found = False  # the object's color is gone from the box -> drifted
                # Does the box still look like OUR object? Every 5 frames; 3 bad checks -> lost
                if found and frames_since_reinit % 5 == 0:
                    if reacq.similarity(frame, nbox) < 0.35:
                        bad_looks += 1
                        found = bad_looks < 3
                    else:
                        bad_looks = 0

            if not found and vit:
                lost += 1
                if lost == 1:
                    print("[warn] Object lost, searching... (r = reselect manually)")
            elif not found:
                lost += 1
                if lost == 1:
                    print("[warn] Object lost, searching... (r = reselect manually)")
                hit = None
                # 1) fast: look for the object's color near where it was heading (every frame)
                if color.usable and lost <= 30:
                    radius = 3 * size + 2 * np.linalg.norm(vel) * lost
                    hit = color.find_near(frame, pred if lost <= 3 else box_center(box),
                                          ref_size, radius)
                    # The only blob of our color and size near where the object was heading
                    # is accepted even if it looks different (it may have turned); if there
                    # are several, it must also look like our object.
                    if hit is not None and reacq.similarity(frame, hit) < 0.3:
                        near = np.linalg.norm(box_center(hit) - pred) < 1.5 * size
                        if not (color.last_count == 1 and lost <= 5 and near):
                            hit = None
                # 2) slower: whole-frame template search with color + size checks
                if hit is None and lost % 3 == 0:
                    _, hit = reacq.search(frame, color, last_size=box[2])
                if hit is not None:
                    try:
                        tracker = ScaledTracker(frame, hit)
                    except cv2.error:
                        hit = None
                if hit is not None:
                    nc = box_center(hit)
                    vel = (nc - box_center(box)) / max(lost, 1) if lost <= 3 else np.zeros(2)
                    box, found = tuple(int(v) for v in hit), True
                    frames_since_reinit = stable = bad_looks = 0
                    pending.clear()
                    if lost > 3:
                        smooth.reset()
                    print(f"[ok] Object found again after {lost} frame(s)")
                    lost = 0
            else:
                v_new = box_center(nbox) - box_center(box)
                vel = 0.6 * v_new + 0.4 * vel
                box = tuple(int(v) for v in nbox)

            src = "-"
            raw = d = px = None
            meas_box = box
            if found:
                speed = float(np.linalg.norm(vel))
                meas_box, src = box, "tracker"
                ref = color.refine(frame, box)
                if ref is not None:
                    rp = ref[dim_i]
                    if last_color_px is None:
                        # Right after a fast move the old size is stale (and the tracker box
                        # is smeared by blur): take the color fit if it is roughly plausible.
                        if abs(rp - box[dim_i]) / max(box[dim_i], 1) > 0.5:
                            ref = None
                    elif abs(rp - last_color_px) / last_color_px <= 0.12:
                        pending.clear()
                    else:
                        # A big jump is normally the mask grabbing something else (hand,
                        # desk, a twin). But if several frames in a row agree on the new
                        # size, it is real (the tracker box had drifted): accept it.
                        pending.append(rp)
                        if len(pending) == pending.maxlen and \
                                (max(pending) - min(pending)) / np.median(pending) < 0.08:
                            pending.clear()
                        else:
                            ref = None
                if ref is not None:
                    meas_box, src = ref, "color"
                    last_color_px = ref[dim_i]
                    ref_size = tuple(ref[2:])
                    stable += 1
                    # Fix the tracker's scale (CSRT adapts scale slowly), but only after the
                    # color measurement has been consistent for a while.
                    if not vit and stable >= 5 and frames_since_reinit > 10 and \
                            abs(ref[dim_i] - box[dim_i]) / max(box[dim_i], 1) > 0.15:
                        try:
                            tracker = ScaledTracker(frame, ref)
                            box, frames_since_reinit = tuple(ref), 0
                        except cv2.error:
                            pass  # if the fix fails, keep the old tracker
                    if stable >= 5 and stable % 5 == 0 and speed < 0.05 * size:
                        color.adapt(frame, ref)  # follow slow lighting changes
                else:
                    stable = 0
                # Refresh the recent template only while we are confident it is our object
                # Learn how the object looks as it turns/tilts, only while confident:
                # slow, no bad looks, and (if we have one) the color model agrees.
                if frames_since_reinit % 10 == 0 and speed < 0.1 * size and bad_looks == 0 and \
                        (not color.usable or stable >= 10 or
                         color.coverage(frame, meas_box) >= 0.6 * color.base_cov):
                    reacq.update(frame, meas_box)

                px = meas_box[dim_i]
                # Motion blur smears the object along the direction it moves and makes it
                # look wider (= closer). While it moves fast, hold the last distance instead
                # of showing a wrong one; measuring resumes as soon as it slows down.
                if speed > 0.1 * px:  # motion blur would add more than ~5% error
                    src += " (moving)"
                    d = smooth.ema
                    raw = None
                    was_moving = True
                    last_color_px = None
                else:
                    if was_moving:
                        smooth.reset()  # old readings are from before the move
                        was_moving, settle = False, 0
                    settle += 1
                    if settle < 5 and not src.startswith("color"):
                        # Just stopped: the tracker box is still smeared by blur. Wait for a
                        # clean color fit (or a few still frames) before trusting it.
                        src += " (settling)"
                        d, raw = smooth.ema, None
                    else:
                        raw = distance_from_width(args.width, focal, px)
                        d = smooth(raw)
                x, y, w, h = meas_box
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
                if d is not None:
                    draw_label(view, f"{d:.1f} cm", (x, max(y - 8, 25)))
            else:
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

            if log is not None and found:
                raw_s = f"{raw:.2f}" if raw is not None else ""  # empty while moving fast
                d_s = f"{d:.2f}" if d is not None else ""
                log.write(f"{time.time():.3f},{px},{d_s},{raw_s},{src},"
                          f"{meas_box[0]},{meas_box[1]},{meas_box[2]},{meas_box[3]}\n")

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                print("[info] User quit.")
                break
            if k == ord("r"):
                tracker = None
            if k == ord("m"):
                show_mask = not show_mask
                if not show_mask:
                    cv2.destroyWindow("color mask")
            if show_mask and color is not None and color.usable:
                cv2.imshow("color mask", color.mask(frame))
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
    cap = open_source(args)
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
    cap = open_source(args)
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
    cam.add_argument("--video", help="read this video file instead of the camera (e.g. a --record file)")
    cam.add_argument("--record", help="save the raw camera video to this file (e.g. test.mp4)")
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
    s.add_argument("--tracker", choices=["vit", "csrt"], default="vit",
                   help="vit = neural-network tracker (default, much more robust), csrt = classic")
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
    global TRACKER_KIND
    TRACKER_KIND = getattr(args, "tracker", "vit")
    if getattr(args, "samples", 1) < 1:
        p.error("--samples must be at least 1")
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\n[info] Stopped with Ctrl+C.")


if __name__ == "__main__":
    main()
