# Vehicle Detection and Counting

A Python program that watches a traffic video, detects the vehicles in it,
counts how many pass a line on the road, and estimates each vehicle's speed
in km/h. It writes out an annotated copy of the video (bounding boxes,
per-vehicle speed, and a running count) and prints the final total.

---

## 1. What the project does

Given an input video (e.g. `original.mp4`), the program:

1. Reads the video frame by frame.
2. **Detects** every vehicle in each frame using a neural-network object
   detector (YOLOv4-tiny).
3. Keeps **only** vehicle categories — `car`, `motorbike`, `bus`, `truck` —
   and ignores everything else (people, road signs, shadows, …).
4. **Tracks** each vehicle across frames so the same car keeps a stable
   identity instead of being re-detected as "new" every frame.
5. **Counts** a vehicle exactly once, the moment its centre crosses one of
   two horizontal lines drawn across the road.
6. **Estimates speed** (km/h) by timing how long each vehicle takes to travel
   between the two lines, which are a known real-world distance apart.
7. Writes an annotated video (`<input_name>_output_vehicle_detection.mp4`)
   showing the boxes, class + confidence + speed labels, the two lines, and
   the live count, and prints `Total vehicles counted: N`.

---

## 2. How it works (pipeline)

```
video frame
    │
    ▼
[ YOLOv4-tiny detector ]  →  boxes for ALL objects + class + confidence
    │
    ▼
[ filter ]  keep only car/motorbike/bus/truck above a confidence threshold
    │
    ▼
[ NMS ]  remove duplicate/overlapping boxes for the same vehicle
    │
    ▼
[ tracker ]  match this frame's detections to existing tracks (by centroid),
             give new ones an ID, drop ones that vanished
    │
    ▼
[ counter ]  when a track's centroid crosses a line → count it ONCE
    │
    ▼
[ speed ]    time between crossing the two lines + known distance → km/h
    │
    ▼
annotated frame  →  output video
```

### 2.1 Detection (the "what is it" step)

* The detector is **YOLOv4-tiny**, a small/fast convolutional neural network
  trained on the **COCO** dataset (80 object classes).
* It runs through **OpenCV's DNN module** (`cv2.dnn`) — no PyTorch or
  TensorFlow needed. The model is just three files in `models/`:
  * `yolov4-tiny.cfg` — the network architecture
  * `yolov4-tiny.weights` — the trained weights (~24 MB)
  * `coco.names` — the list of class names
* Each frame is converted to a normalized "blob" (`blobFromImage`, scaled to
  `INPUT_SIZE × INPUT_SIZE`, BGR→RGB) and pushed through the network.
* The network outputs, for every candidate box: a centre `(x, y)`, a width
  and height (all normalized 0–1), and a confidence score per class.
* We keep a detection only if its best class is a vehicle **and** its
  confidence ≥ `CONF_THRESH`.

This is the key change that fixes the old "it counts things that aren't cars"
problem: the network actually *recognizes* object types, so non-vehicles are
discarded by design.

### 2.2 Non-Maximum Suppression (NMS)

A single vehicle often produces several overlapping boxes. `cv2.dnn.NMSBoxes`
keeps the highest-confidence box and suppresses the rest (controlled by
`NMS_THRESH`), so each vehicle becomes one detection.

### 2.3 Tracking (the "is this the same car as before" step)

We use lightweight **centroid tracking**:

* Each active track stores its last centroid, a "frames missed" counter, and
  a `counted` flag.
* Every new detection is matched to the nearest existing track, as long as it
  moved less than `MAX_MATCH_DIST` pixels.
* Matching is done **one-to-one, closest pair first**: all candidate
  (detection, track) pairs are sorted by distance and each track/detection is
  used at most once. This prevents two vehicles that pass close together from
  collapsing onto a single track (which would lose a count).
* A detection that matches nothing becomes a **new track** with a new ID.
* A track that goes unseen for more than `MAX_MISSED` frames is **dropped**
  (the vehicle left the frame).

### 2.4 Counting (the "should I add 1" step)

* Two horizontal lines are drawn at `LINE1_Y` / `LINE2_Y` (defaults: 40% and
  68% of the frame height).
* Each frame, for every track we compare its **previous** y to its **current**
  y. If a line sits between them, the centroid crossed that line.
* Crossing is detected in **either direction** (traffic can flow both ways),
  and each track is counted **once** (on its first crossing of either line)
  thanks to its `counted` flag.

### 2.5 Speed estimation (the "how fast" step)

We use the classic **two-line / tripwire** method:

* The two counting lines are a **known real-world distance apart**
  (`REAL_WORLD_DISTANCE_M`, in metres).
* For each track we record the **frame number** at which it crosses each line.
* The travel time is `frames_between_lines / source_fps` seconds, so:

  ```
  speed (km/h) = REAL_WORLD_DISTANCE_M / time_seconds * 3.6
  ```

* The speed is computed once (when the vehicle has crossed both lines) and
  then drawn on its box.

**Why two lines spaced well apart?** Timing is quantized to whole frames, so a
±1-frame error matters less when more frames elapse between the lines. Lines
that are too close together give jumpy speed readings.

> **Calibration is required for correct numbers.** The speed is only as
> accurate as `REAL_WORLD_DISTANCE_M`. Measure the true distance between the
> two lines in your video — e.g. from lane-dash spacing (dashes/gaps have
> standard lengths) or a map. Using the wrong distance scales every speed by
> the same wrong factor.

---

## 3. Techniques and concepts used

| Technique | Where | Why |
|---|---|---|
| **CNN object detection (YOLOv4-tiny)** | `detect_vehicles()` | Recognizes vehicles by appearance, not just motion. |
| **Transfer learning / pretrained model** | COCO weights | We reuse a model trained on millions of images instead of training our own. |
| **OpenCV DNN inference** | `cv2.dnn.readNetFromDarknet`, `forward()` | Runs the network without a deep-learning framework. |
| **Image preprocessing (blob)** | `blobFromImage` | Scales/normalizes/reorders channels into the format the network expects. |
| **Confidence thresholding** | `CONF_THRESH` | Drops weak/uncertain detections. |
| **Non-Maximum Suppression** | `NMSBoxes` | Removes duplicate boxes on one object. |
| **Centroid tracking** | the `tracks` dict | Gives each vehicle a persistent identity across frames. |
| **Greedy one-to-one data association** | the `pairs` sort + assign | Robustly matches detections to tracks without double-assigning. |
| **Virtual line / tripwire counting** | `crossed` check | Counts each vehicle exactly once. |
| **Two-line speed estimation** | `t1` / `t2` / `speed` | Distance ÷ time between two lines → km/h. |
| **Video I/O** | `VideoCapture`, `VideoWriter` | Reads input, writes the annotated result. |

> **History:** earlier versions used **frame differencing** (subtract
> consecutive frames → threshold → find moving blobs) and later **MOG2
> background subtraction**. Those count *motion*, not *vehicles*, so they
> also counted pedestrians, shadows, and noise, and they merged two
> side-by-side cars into one blob. Switching to a real detector solved both
> issues.

---

## 4. How to run

Requirements (already in the project's `.venv`):

* Python 3
* `opencv-python`
* `numpy`
* The three model files in `models/` (`yolov4-tiny.cfg`,
  `yolov4-tiny.weights`, `coco.names`).

Run:

```powershell
# from the project folder
.\.venv\Scripts\python.exe vehicle_detection_and_counting.py
```

Set the input file near the top of `vehicle_detection_and_counting.py`:

```python
input_video = 'original.mp4'
```

The output video is written next to it as
`<input_name>_output_vehicle_detection.mp4`.

### Tunables (top of the script)

| Setting | Default | Effect |
|---|---|---|
| `CONF_THRESH` | `0.40` | Lower → detect more (incl. uncertain) vehicles; higher → stricter. |
| `NMS_THRESH` | `0.40` | Overlap allowed before boxes are merged. |
| `INPUT_SIZE` | `416` | Detector resolution. `608` detects small/distant vehicles better but is slower. |
| `LINE1_Y` / `LINE2_Y` | `None` (= 40% / 68%) | Pixel y of the two counting/speed lines. |
| `REAL_WORLD_DISTANCE_M` | `12.0` | **Real metres between the two lines — measure this for correct km/h.** |
| `MAX_MATCH_DIST` | `80` | Max pixels a vehicle may move between frames and still be "the same". |
| `MAX_MISSED` | `15` | Frames a track survives without a detection before being dropped. |

---

## 5. Limitations

* **YOLOv4-tiny** is the small/fast variant — it misses very small, distant
  vehicles (e.g. far up a highway). Raising `INPUT_SIZE` to 608 helps.
* **CPU-only** inference. Fine for short clips (~15 s for ~335 frames at
  1080p), but not real-time on long videos without a GPU.
* The single counting line assumes vehicles actually cross it. Vehicles that
  enter and leave on the same side of the line are not counted.
* Heavy occlusion (one vehicle fully hiding another) can still merge two
  vehicles into one detection.

---

## 6. How we could upgrade it

**Accuracy**
* Swap **YOLOv4-tiny → full YOLOv4** (or **YOLOv8/YOLO11**) for far better
  detection of small/occluded vehicles. Same code path for YOLOv4; YOLOv8/11
  via the `ultralytics` package.
* Increase `INPUT_SIZE`, or detect on cropped regions (tiling) for far-away
  vehicles.

**Tracking**
* Replace centroid tracking with **SORT / DeepSORT / ByteTrack**, which use
  motion prediction (Kalman filter) and appearance features to keep IDs
  stable through occlusion — fewer ID switches and missed counts.

**Counting & analytics**
* Count **per lane** and **per direction** separately.
* Count **per class** (how many cars vs trucks vs buses).
* **Improve speed accuracy**: the current two-line method assumes the road is
  flat and the lines are at a fixed distance. A **homography** (bird's-eye
  transform) would correct perspective across the whole frame and let speed be
  measured anywhere, not just between the lines. Averaging speed over several
  frames would also reduce jitter.
* Use a polygon region instead of lines for more reliable counting.

**Performance**
* Run on **GPU** (CUDA via OpenCV DNN, or PyTorch/ultralytics) for real-time
  speed.
* Detect every Nth frame and rely on the tracker in between.
* Export the model to **ONNX/TensorRT** for faster inference.

**Usability / engineering**
* Command-line arguments (`--input`, `--line-y`, `--conf`) instead of editing
  the script.
* Auto-download the model files if missing.
* Live webcam / RTSP stream support and an on-screen preview window.
* Write counts to a CSV/JSON log with timestamps.

---

## 7. Files in this project

| File | Purpose |
|---|---|
| `vehicle_detection_and_counting.py` | The main program. |
| `models/yolov4-tiny.cfg` | Detector network definition. |
| `models/yolov4-tiny.weights` | Pretrained detector weights. |
| `models/coco.names` | Class names (COCO dataset). |
| `original.mp4` | Example input video. |
| `*_output_vehicle_detection.mp4` | Annotated output video (generated). |
| `README.md` | This document. |
