"""Simulated hard scenes for select mode (similar background, hand, same-colored twin, lighting drift).

Run: python tests/sim_hard_scenes.py   -- prints the distance error per scene. No camera needed."""
import sys, io, contextlib, importlib.util, json, csv, os, numpy as np, cv2
import tempfile
mod_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "monocular_distance.py")
OUT = os.environ.get("SIM_OUT") or tempfile.mkdtemp()
F, REAL, N = 538.46, 6.5, 150
OBJ = (20, 140, 230)

def truth(k): return 60 - 30 * k / (N - 1)

def make_scene(kind, k, rng, bg):
    f = bg.copy()
    t = truth(k); w = int(round(REAL * F / t)); h = int(w * 2.2)
    cx, cy = 640 + int(60 * np.sin(k / 20)), 380
    if kind == "wander":  # moved around fast, past look-alike objects, briefly out of frame
        cx = 640 + int(450 * np.sin(k / 9))
        if 60 <= k < 75:
            cx = -400  # out of the frame
        cv2.circle(f, (1080, 380), 70, (35, 125, 215), -1)             # similar color, other shape
        cv2.rectangle(f, (180, 300), (250, 450), OBJ, -1)               # same color, no label
    if kind == "fast":  # quick swings (up to ~110 px/frame) with motion blur, past look-alikes
        ph = k / 6.0
        cx = 640 + int(430 * np.cos(ph)); vx = -430 * np.sin(ph) / 6.0
        # look-alikes in view but off the swing path (overlap is covered by "twin")
        cv2.circle(f, (1180, 110), 60, (35, 125, 215), -1)
        cv2.rectangle(f, (60, 560), (130, 710), OBJ, -1)
        x0, y0 = cx - w // 2, cy - h // 2
        canvas = f.copy()
        cv2.rectangle(canvas, (x0, y0), (x0 + w - 1, y0 + h - 1), OBJ, -1)
        cv2.rectangle(canvas, (x0 + 3, cy - h // 6), (x0 + w - 4, cy + h // 8), (235, 235, 235), -1)
        L = max(1, int(abs(vx) * 0.5))  # exposure ~half a frame
        if L > 1:
            canvas = cv2.filter2D(canvas, -1, np.ones((1, L), np.float32) / L)
        f = cv2.add(canvas, rng.integers(0, 14, f.shape, dtype=np.uint8))
        return f, (x0 - L // 2, y0, w + L, h)
    if kind in ("spin", "tilt"):  # turned around by hand, past look-alike objects
        cx = 640 + int(250 * np.sin(k / 15))
        cv2.circle(f, (1080, 380), 70, (35, 125, 215), -1)             # similar color, other shape
        cv2.rectangle(f, (150, 300), (220, 450), OBJ, -1)               # same color, no label
    x0, y0 = cx - w // 2, cy - h // 2
    if kind == "spin":  # bottle turning around its own axis: logo/label come and go
        obj = np.zeros((h, w, 3), np.uint8); obj[:] = OBJ
        shade = (0.75 + 0.25 * np.cos(np.linspace(-np.pi / 2, np.pi / 2, w)))[None, :, None]
        ang = k * 2 * np.pi / 70  # ~2 turns
        xs = np.arcsin(np.clip(np.linspace(-1, 1, w), -1, 1))  # surface angle of each column
        surf = (xs + ang) % (2 * np.pi)
        lab = (surf < 2.0)                                     # white label, 115 degrees wide
        logo = (surf > 3.3) & (surf < 4.6)                     # blue logo on the other side
        obj[h // 3:h // 2, lab] = (235, 235, 235)
        obj[int(h * .55):int(h * .7), logo] = (200, 80, 30)
        obj = (obj * shade).astype(np.uint8)
        f[y0:y0 + h, x0:x0 + w] = obj
        f = cv2.add(f, rng.integers(0, 14, f.shape, dtype=np.uint8))
        return f, (x0, y0, w, h)
    if kind == "tilt":  # tilted left/right in the image plane
        canvas = np.zeros((720, 1280, 3), np.uint8); m = np.zeros((720, 1280), np.uint8)
        cv2.rectangle(canvas, (x0, y0), (x0 + w - 1, y0 + h - 1), OBJ, -1)
        cv2.rectangle(canvas, (x0 + 3, cy - h // 6), (x0 + w - 4, cy + h // 8), (235, 235, 235), -1)
        cv2.rectangle(m, (x0, y0), (x0 + w - 1, y0 + h - 1), 255, -1)
        R = cv2.getRotationMatrix2D((cx, cy), 45 * np.sin(k / 12), 1.0)
        canvas = cv2.warpAffine(canvas, R, (1280, 720)); m = cv2.warpAffine(m, R, (1280, 720))
        f[m > 127] = canvas[m > 127]
        bx, by, bw, bh = cv2.boundingRect(m)
        f = cv2.add(f, rng.integers(0, 14, f.shape, dtype=np.uint8))
        return f, (bx, by, bw, bh)
    if kind == "similar_bg":   # wooden desk-like region touching the object's right side
        cv2.rectangle(f, (x0 + w, 0), (1280, 720), (45, 105, 175), -1)
    if kind == "twin" and 50 < k < 110:  # same-colored second object passing close by
        tx = x0 + w + 25 + int(3 * (80 - k))
        cv2.rectangle(f, (tx, y0 - 10), (tx + int(w * 1.3), y0 + int(h * 1.1)), OBJ, -1)
    cv2.rectangle(f, (x0, y0), (x0 + w - 1, y0 + h - 1), OBJ, -1)
    cv2.rectangle(f, (x0 + 3, cy - h // 6), (x0 + w - 4, cy + h // 8), (235, 235, 235), -1)  # label
    if kind == "hand":  # skin blob holding the bottom of the object, wider than it
        cv2.ellipse(f, (cx, y0 + int(h * 0.8)), (int(w * 0.9), int(h * 0.22)), 0, 0, 360, (120, 165, 225), -1)
        cv2.rectangle(f, (x0, y0 + int(h * 0.62)), (x0 + w - 1, y0 + int(h * 0.75)), OBJ, -1)
    f = cv2.add(f, rng.integers(0, 14, f.shape, dtype=np.uint8))
    if kind == "light":  # auto-exposure / white balance drift
        g = 1.0 - 0.4 * k / (N - 1)
        f = np.clip(f.astype(np.float32) * g + np.array([12 * k / N, 0, -10 * k / N]), 0, 255).astype(np.uint8)
    return f, (x0, y0, w, h)

def run(kind):
    spec = importlib.util.spec_from_file_location("md_" + kind, mod_path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    rng = np.random.default_rng(3)
    bg = cv2.GaussianBlur(rng.integers(40, 120, (720, 1280, 3), dtype=np.uint8), (0, 0), 3)
    st = {"i": -1}
    class Cap:
        def isOpened(self): return True
        def set(self, *a): pass
        def release(self): pass
        def read(self):
            st["i"] += 1
            k = max(st["i"] - 3, 0)
            if st["i"] < 3: return True, np.zeros((720, 1280, 3), np.uint8)
            return True, make_scene(kind, min(k, N - 1), rng, bg)[0]
    m.cv2.VideoCapture = lambda *a: Cap()
    m.cv2.imshow = lambda *a: None; m.cv2.destroyAllWindows = lambda: None
    m.cv2.namedWindow = lambda *a, **k: None
    n = [0]
    def wk(d):
        n[0] += 1
        return 32 if n[0] == 2 else (ord("q") if st["i"] - 3 >= N - 1 else 255)
    m.cv2.waitKey = wk
    def sel(*a, **k):
        _, (x, y, w, h) = make_scene(kind, max(st["i"] - 3, 0), rng, bg)
        return (x - 3, y - 4, w + 5, h + 6)  # slightly sloppy hand-drawn box
    m.cv2.selectROI = sel
    m.CALIB_FILE = os.path.join(OUT, "calib.json")
    json.dump({"focal_px": F, "frame_w": 1280, "frame_h": 720}, open(m.CALIB_FILE, "w"))
    m.time.time = lambda: float(st["i"] - 3)
    logp = os.path.join(OUT, f"{kind}.csv")
    if os.path.exists(logp): os.remove(logp)
    class A: camera = 0; width = REAL; dim = "width"; log = logp; no_snap = False
    with contextlib.redirect_stdout(io.StringIO()):
        m.cmd_select(A())
    rows = list(csv.DictReader(open(logp)))
    t_cx = {k: make_scene(kind, k, rng, bg)[1] for k in range(N)}
    wrong = 0
    if "box_w" in rows[0]:
        for r in rows:  # box center must lie inside the real object's box
            k = int(float(r["time"])); x0, y0, w, h = t_cx[min(k, N - 1)]
            bcx = int(r["box_x"]) + int(r["box_w"]) / 2; bcy = int(r["box_y"]) + int(r["box_h"]) / 2
            if not (x0 <= bcx <= x0 + w and y0 <= bcy <= y0 + h):
                wrong += 1
    if kind == "tilt":  # tilted object: width is not the real width, only check the target
        print(f"{kind:11s} tracked {len(rows):3d}/{N}  (distance n/a for tilted objects)  wrong-target frames {wrong}")
        return
    moving = sum(1 for r in rows if not r["raw_cm"])
    meas = [r for r in rows if r["raw_cm"]]  # frames where a distance was measured (not moving fast)
    errs = [abs(float(r["raw_cm"]) - truth(int(float(r["time"])))) / truth(int(float(r["time"]))) for r in meas]
    serrs = [abs(float(r["distance_cm"]) - truth(int(float(r["time"])))) / truth(int(float(r["time"]))) for r in meas]
    e = np.array(errs) * 100; se = np.array(serrs) * 100
    print(f"{kind:11s} tracked {len(rows):3d}/{N} (moving {moving:3d})  raw mean {e.mean():5.1f}%  >10%: {(e>10).mean()*100:4.0f}% of frames  smoothed mean {se.mean():5.1f}%  max {se.max():5.1f}%  wrong-target frames {wrong}")

for kind in ["plain", "similar_bg", "hand", "twin", "light", "wander", "spin", "tilt", "fast"]:
    run(kind)
