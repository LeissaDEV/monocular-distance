# monocular-distance

Measure the distance from a single camera (e.g. a MacBook webcam) to an object, using OpenCV.

It is based on the pinhole camera model (similar triangles):

```
distance = (real_size * focal_length_px) / size_in_image_px
```

A single camera cannot see depth on its own, so you need two things: the object's real size, and a one-time calibration of the camera's focal length.

## Modes

| Mode | What it does | Accuracy |
|------|--------------|----------|
| `calibrate` | Computes the camera's focal length (px) from an object at a known distance | – |
| `select` | You draw a box around any object with the mouse; a neural-network tracker (OpenCV's VitTrack) follows it and the distance is computed from its width or height | Good, after calibration |
| `aruco` | Detects printed ArUco markers and gets the distance from their 3D pose (`solvePnP`), the same idea as AprilTags in FRC | Best |
| `make-marker` | Generates a printable ArUco marker PNG | – |
| `yolo` | Detects objects automatically with YOLO and estimates distance from typical sizes per class (optional) | Rough estimate |

## Requirements

- Python 3.9 or newer
- A webcam
- Tested on macOS (Apple Silicon). Linux and Windows should work but are untested.

```bash
pip install -r requirements.txt
# optional, only for yolo mode:
pip install ultralytics
```

`opencv-contrib-python` is required (not plain `opencv-python`), because the trackers and ArUco live in the contrib modules. Version 4.9 or newer is needed for VitTrack; the first `select` run downloads its small model file (0.7 MB, checksum-verified) next to the script. Without internet it falls back to CSRT. If both are installed, uninstall `opencv-python` first.

### macOS camera permission

The first time you run it, macOS asks for camera permission for Terminal (or your IDE). If you get a black image, go to **System Settings > Privacy & Security > Camera**, enable your terminal, and restart it. The script waits a few seconds at startup because Mac cameras give black frames for the first 1-2 seconds.

## Usage

### 1. Calibrate (once per camera / resolution)

Put an object of known size at a known distance from the camera, e.g. 7 cm wide at exactly 50 cm:

```bash
python monocular_distance.py calibrate --distance 50 --width 7
```

Press `SPACE` (or `s`) to freeze the frame, draw a box around the object, then press `SPACE`/`ENTER`. By default it takes 3 samples and uses the median. The result is saved to `calibration.json` next to the script.

Options:
- `--samples N` number of selections (default 3)
- `--dim height` measure height instead of width (better for tall objects like bottles)
- `--no-snap` don't auto-fit the box to the object's color edges
- `--tracker csrt` use the classic CSRT tracker instead of VitTrack

Without calibration, the script still runs but guesses the focal length from a ~70° field of view, and shows a "not calibrated" warning.

### 2. Measure any object (`select`)

```bash
python monocular_distance.py select --width 7
python monocular_distance.py select --width 22 --dim height --log measurements.csv   # bottle height
```

- `--width` is the object's real size in cm (its height if `--dim height`)
- `--log FILE` appends every measurement to a CSV (`time,px,distance_cm,raw_cm,source`)

On screen you get the smoothed distance with a ± spread, the box size in pixels, the focal length, and FPS. If the object is lost, the script tries to find it again automatically with template matching.

### 3. ArUco markers (most accurate)

```bash
python monocular_distance.py make-marker --id 0          # writes marker_0.png
python monocular_distance.py aruco --marker-size 5       # black square side = 5 cm
```

Print the marker, then measure the side of the **black square** with a ruler and pass that value to `--marker-size`. Default dictionary is `DICT_4X4_50` (change with `--dict`). Multiple markers are tracked at the same time.

### 4. YOLO (optional)

```bash
python monocular_distance.py yolo
python monocular_distance.py yolo --model yolov8s.pt --conf 0.4
```

Distance is estimated from average real sizes in `KNOWN_SIZES_CM` (person, bottle, cup, phone, laptop...). These are rough guesses: edit them for your own objects. If a box touches the frame edge the object is cut off and the reading is marked as unreliable.

### Common options and keys

- `--camera N` camera index (default 0). Try `1` if you have an external camera or the default one is busy.
- `q` / `ESC` quit, `r` reselect the object, `m` show the color mask: white is what the program thinks is your object (in `select` mode). If the mask also lights up the background or your hand, the box will drift: pick an object with a more distinct color or use `--no-snap`.
- Units: whatever unit you give (cm) is the unit you get back.

## Measured accuracy

Real-camera test of `select` mode (VitTrack): an AirPods case on a MacBook webcam, calibrated once at 50 cm, then placed on a surface at measured distances from the lens. Each distance was measured 3 times, and the case was lifted and put back between readings.

| True distance | Readings (cm) | Mean | Mean abs. error | Worst reading |
|---|---|---|---|---|
| 100 cm | 101.5, 98.9, 100.8 | 100.4 cm | 1.1 cm (1.1%) | 1.5 cm off (1.5%) |
| 150 cm | 147, 154, 151 | 150.7 cm | 2.7 cm (1.8%) | 4 cm off (2.7%) |
| 200 cm | 208, 193, 210 | 203.7 cm | 8.3 cm (4.2%) | 10 cm off (5.0%) |

The error grows with distance because the object covers fewer pixels: at 200 cm a one-pixel change in the measured width moves the result by several centimetres. This is a single object and only 3 readings per distance, so treat these numbers as a rough guide, not a spec.

## Tips for accuracy

- Calibrate at the same resolution you measure at. If the aspect ratio changes, the script warns you to recalibrate.
- Draw boxes tight to the object's edges: a few pixels of error at 50 cm can mean ~5% distance error.
- Objects with a color that stands out from the background work best in `select` mode (the color refinement turns on automatically).
- For real precision, use `aruco` mode.
- Two objects of the *same* color touching each other will still merge for a few frames; keep them apart while measuring.
- While the object moves fast, motion blur makes it look wider (closer). The display then shows `(moving)` and holds the last distance; measuring resumes once it is still again. Hold it still to read a distance.
- Turning or tilting the object is fine: the program learns its new look as it turns. If you move it extremely fast (more than about one object width per frame), it may lose it for a moment and pick it up again by its color.

## Reporting a tracking problem

Record what the camera sees while it goes wrong, then the exact same footage can be replayed and debugged:

```bash
python monocular_distance.py select --width 7 --record problem.mp4   # reproduce the problem, then q
python monocular_distance.py select --width 7 --video problem.mp4    # replay it later, no camera needed
```

## Testing without a camera

`python tests/sim_hard_scenes.py` runs `select` mode on simulated scenes (similar-colored background, a hand holding the object, a same-colored object passing by, lighting drift, moving it around past look-alike objects, turning it, tilting it, fast swings with motion blur) and prints the distance error and how many frames locked onto the wrong target.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Black window | Give camera permission to your terminal and restart it; check nothing covers the lens |
| "Camera could not be opened" / no frames | Close Zoom, FaceTime or browser tabs using the camera, or try `--camera 1` |
| "Tracker not found" | `pip uninstall opencv-python` then `pip install opencv-contrib-python` |
| Distance is consistently off | Recalibrate, and make sure `--width` matches the dimension you measure |
| Box grows onto your hand / the desk, or jumps to another object | Press `m` to see the color mask. If the background lights up too, the object's color isn't distinct enough: use a more colorful object, or `--no-snap`. When the box is lost the program now waits for a verified match instead of following the wrong target; press `r` to reselect if it doesn't come back |
