import os
import cv2
import numpy as np

input_video = '27260-362770008.mp4'
cap = cv2.VideoCapture(input_video)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {input_video}")
base_name = os.path.splitext(os.path.basename(input_video))[0]

font = cv2.FONT_HERSHEY_SIMPLEX

MODEL_DIR = "models"
CONF_THRESH = 0.40
NMS_THRESH = 0.40
INPUT_SIZE = 416
                      

LINE_Y = None
MAX_MATCH_DIST = 80

MAX_MISSED = 15
OUTPUT_FPS = 30.0

VEHICLE_NAMES = {"car", "motorbike", "motorcycle", "bus", "truck"}

cfg = os.path.join(MODEL_DIR, "yolov4-tiny.cfg")
weights = os.path.join(MODEL_DIR, "yolov4-tiny.weights")
names_path = os.path.join(MODEL_DIR, "coco.names")
for p in (cfg, weights, names_path):
    if not os.path.isfile(p):
        raise FileNotFoundError(f"Missing model file: {p}")

with open(names_path) as f:
    class_names = [line.strip() for line in f if line.strip()]
vehicle_ids = {i for i, n in enumerate(class_names) if n in VEHICLE_NAMES}

net = cv2.dnn.readNetFromDarknet(cfg, weights)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
layer_names = net.getLayerNames()
out_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]


def detect_vehicles(frame):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        frame, 1 / 255.0, (INPUT_SIZE, INPUT_SIZE), swapRB=True, crop=False
    )
    net.setInput(blob)
    outputs = net.forward(out_layers)

    boxes, confidences, class_ids = [], [], []
    for output in outputs:
        for det in output:
            scores = det[5:]
            class_id = int(np.argmax(scores))
            conf = float(scores[class_id])
            if conf < CONF_THRESH or class_id not in vehicle_ids:
                continue
            cx, cy, bw, bh = det[0] * w, det[1] * h, det[2] * w, det[3] * h
            x = int(cx - bw / 2)
            y = int(cy - bh / 2)
            boxes.append([x, y, int(bw), int(bh)])
            confidences.append(conf)
            class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESH, NMS_THRESH)
    detections = []
    for i in np.array(indices).flatten():
        x, y, bw, bh = boxes[i]
        detections.append((x + bw // 2, y + bh // 2,
                           (x, y, bw, bh), class_ids[i], confidences[i]))
    return detections


def main():
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    line_y = LINE_Y if LINE_Y is not None else height // 2

    out = cv2.VideoWriter(
        base_name + '_output_vehicle_detection.mp4',
        cv2.VideoWriter_fourcc(*'mp4v'), OUTPUT_FPS, (width, height)
    )

    next_id = 0
    tracks = {}
    counter = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detect_vehicles(frame)

        for t in tracks.values():
            t["missed"] += 1

        pairs = []
        for di, (cx, cy, *_rest) in enumerate(detections):
            for tid, t in tracks.items():
                d = np.hypot(cx - t["centroid"][0], cy - t["centroid"][1])
                if d < MAX_MATCH_DIST:
                    pairs.append((d, di, tid))
        pairs.sort(key=lambda p: p[0])

        det_to_track, used_tracks = {}, set()
        for d, di, tid in pairs:
            if di in det_to_track or tid in used_tracks:
                continue
            det_to_track[di] = tid
            used_tracks.add(tid)

        for di, (cx, cy, box, class_id, conf) in enumerate(detections):
            tid = det_to_track.get(di)
            if tid is None:
                tid = next_id
                tracks[tid] = {"centroid": (cx, cy), "prev_y": cy,
                               "missed": 0, "counted": False}
                next_id += 1
            else:
                t = tracks[tid]
                t["prev_y"] = t["centroid"][1]
                t["centroid"] = (cx, cy)
                t["missed"] = 0

            t = tracks[tid]
            crossed = (t["prev_y"] < line_y <= cy) or (t["prev_y"] > line_y >= cy)
            if not t["counted"] and crossed:
                t["counted"] = True
                counter += 1

            x, y, bw, bh = box
            color = (0, 200, 0) if t["counted"] else (0, 165, 255)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
            label = f"{class_names[class_id]} {conf:.2f}"
            cv2.putText(frame, label, (x, y - 6), font, 0.5, color, 2)

        tracks = {tid: t for tid, t in tracks.items() if t["missed"] <= MAX_MISSED}

        cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 255), 2)
        cv2.putText(frame, f"vehicles: {counter}", (20, 50),
                    font, 1.2, (0, 180, 0), 3)
        out.write(frame)

    cap.release()
    out.release()
    print("Total vehicles counted:", counter)


if __name__ == "__main__":
    main()
