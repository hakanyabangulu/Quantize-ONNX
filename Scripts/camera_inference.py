import cv2
import numpy as np
import onnxruntime as ort
import time

# --- Config ---
MODEL_PATH = "card_detector_fp16.onnx"
CONF_THRESHOLD = 0.4
IOU_THRESHOLD = 0.45
INPUT_SIZE = 640

# --- Model yükle ---
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

def preprocess(frame):
    img = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img

def nms(boxes, scores, iou_threshold):
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou <= iou_threshold)[0] + 1]
    return keep

def postprocess(output, orig_h, orig_w):
    predictions = output[0]  # [1, 25200, 38]
    predictions = predictions[0]  # [25200, 38]

    # İlk 5 kolon: cx, cy, w, h, conf
    boxes_cxcywh = predictions[:, :4]
    obj_conf = predictions[:, 4]
    # Kolon 5'ten sonrası class scores (mask coefficients hariç)
    class_scores = predictions[:, 5:6]  # tek sınıf: kart
    scores = obj_conf * class_scores[:, 0]

    mask = scores > CONF_THRESHOLD
    if mask.sum() == 0:
        return []

    filtered_boxes = boxes_cxcywh[mask]
    filtered_scores = scores[mask]

    # cx,cy,w,h → x1,y1,x2,y2
    x1 = (filtered_boxes[:, 0] - filtered_boxes[:, 2] / 2) / INPUT_SIZE * orig_w
    y1 = (filtered_boxes[:, 1] - filtered_boxes[:, 3] / 2) / INPUT_SIZE * orig_h
    x2 = (filtered_boxes[:, 0] + filtered_boxes[:, 2] / 2) / INPUT_SIZE * orig_w
    y2 = (filtered_boxes[:, 1] + filtered_boxes[:, 3] / 2) / INPUT_SIZE * orig_h

    boxes = np.stack([x1, y1, x2, y2], axis=1)
    keep = nms(boxes, filtered_scores, IOU_THRESHOLD)

    results = []
    for i in keep:
        results.append({
            "box": boxes[i].astype(int).tolist(),
            "score": float(filtered_scores[i]),
        })
    return results

# --- Kamera ---
cap = cv2.VideoCapture(0)
print("Kamera başladı. Çıkmak için 'q'.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    orig_h, orig_w = frame.shape[:2]
    inp = preprocess(frame)

    t0 = time.perf_counter()
    outputs = session.run(None, {input_name: inp})
    t1 = time.perf_counter()
    latency_ms = (t1 - t0) * 1000

    detections = postprocess(outputs, orig_h, orig_w)

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        score = det["score"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{score:.2f}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(frame, f"FPS: {1000/latency_ms:.1f}  |  {latency_ms:.1f}ms",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

    cv2.imshow("Card Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()