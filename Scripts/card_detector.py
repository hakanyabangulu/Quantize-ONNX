#!/usr/bin/env python3
"""
card_detector.py
----------------
FP16 ONNX model ile gerçek zamanlı kart tespiti + instance segmentation.

Optimizasyonlar:
  - FP16 input (model FP16 ise float16 tensor gönder, cast overhead yok)
  - Numpy pipeline vektörize (transpose yerine np.ascontiguousarray)
  - PostProcessor sınıfı (postprocess.py'den) ile NMS + mask decode
  - Mask overlay için pre-allocated buffer
  - OpenCV letterbox ile aspect-ratio korumalı resize

Kullanım:
    python card_detector.py --model card_detector_fp16.onnx
    python card_detector.py --model card_detector_fp16.onnx --no-mask   # sadece bbox
    python card_detector.py --model card_detector_fp16.onnx --cam 1     # farklı kamera
"""

import argparse
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort


# ══════════════════════════════════════════════════════════════
#  1. PREPROCESS
# ══════════════════════════════════════════════════════════════

def letterbox(
    img: np.ndarray,
    target: int = 640,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Aspect-ratio korumalı resize + pad.
    Doğrudan cv2.resize yerine letterbox kullanmak,
    sınır tespitini daha doğru yapar.

    Returns:
        (padded_img, scale, (pad_w, pad_h))
    """
    h, w = img.shape[:2]
    scale = target / max(h, w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = (target - new_w) // 2
    pad_h = (target - new_h) // 2

    padded = cv2.copyMakeBorder(
        resized, pad_h, target - new_h - pad_h,
        pad_w, target - new_w - pad_w,
        cv2.BORDER_CONSTANT, value=color,
    )
    return padded, scale, (pad_w, pad_h)


def preprocess(frame: np.ndarray, input_size: int, use_fp16: bool) -> np.ndarray:
    """
    BGR frame → model input tensor.
    FP16 model için float16, FP32 için float32 döner.
    """
    img, scale, pad = letterbox(frame, input_size)
    # BGR→RGB, HWC→CHW, normalize — tek satırda, kopya yok
    img = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1), dtype=np.float16 if use_fp16 else np.float32)
    img /= 255.0
    return img[np.newaxis], scale, pad  # (1, 3, H, W)


# ══════════════════════════════════════════════════════════════
#  2. POSTPROCESS  (bbox + NMS + mask decode)
# ══════════════════════════════════════════════════════════════

@dataclass
class Detection:
    bbox: np.ndarray       # [x1, y1, x2, y2] orijinal koordinatlar
    confidence: float
    class_id: int
    mask: Optional[np.ndarray] = field(default=None)  # (H, W) uint8 0/255


class PostProcessor:
    """
    YOLOv5-seg postprocess pipeline — optimize edilmiş versiyon.

    Farklar:
      - letterbox offset (pad_w, pad_h) koordinat düzeltmesi
      - scale/pad bilgisiyle tek seferlik koordinat dönüşümü
      - mask decode tamamen numpy vektörize
    """

    def __init__(
        self,
        conf_thres: float = 0.4,
        iou_thres: float = 0.45,
        max_det: int = 50,
        input_size: int = 640,
        num_classes: int = 1,
        num_masks: int = 32,
        mask_thres: float = 0.5,
    ):
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.max_det = max_det
        self.input_size = input_size
        self.num_classes = num_classes
        self.num_masks = num_masks
        self.mask_thres = mask_thres

    def run(
        self,
        output0: np.ndarray,           # (1, 25200, 38)
        output1: Optional[np.ndarray], # (1, 32, 160, 160) veya None
        orig_shape: Tuple[int, int],   # (H, W)
        scale: float = 1.0,
        pad: Tuple[int, int] = (0, 0), # (pad_w, pad_h)
        decode_masks: bool = True,
    ) -> List[Detection]:

        preds = output0[0].astype(np.float32)   # FP16 gelirse cast et

        # 1. Confidence filtresi
        obj_conf = preds[:, 4]
        keep_mask = obj_conf > self.conf_thres
        preds = preds[keep_mask]
        if len(preds) == 0:
            return []

        # 2. Class score
        cls_scores = preds[:, 5: 5 + self.num_classes]
        cls_ids = np.argmax(cls_scores, axis=1)
        cls_confs = cls_scores[np.arange(len(preds)), cls_ids]
        scores = obj_conf[keep_mask] * cls_confs

        # 3. xywh → xyxy (model space)
        boxes = self._xywh2xyxy(preds[:, :4])

        # 4. NMS
        keep = self._nms(boxes, scores, self.iou_thres)[: self.max_det]
        boxes = boxes[keep]
        scores = scores[keep]
        cls_ids = cls_ids[keep]
        coeffs = preds[keep, 5 + self.num_classes:]   # (K, 32)

        # 5. Letterbox koordinat düzeltmesi → orijinal frame koordinatları
        pad_w, pad_h = pad
        boxes[:, [0, 2]] -= pad_w
        boxes[:, [1, 3]] -= pad_h
        boxes /= scale
        orig_h, orig_w = orig_shape
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h)

        # 6. Mask decode
        detections = []
        protos = output1[0] if (output1 is not None and decode_masks) else None

        for i in range(len(boxes)):
            mask = None
            if protos is not None:
                mask = self._decode_mask(coeffs[i], protos, boxes[i], orig_shape, scale, pad)
            detections.append(Detection(
                bbox=boxes[i].astype(np.int32),
                confidence=float(scores[i]),
                class_id=int(cls_ids[i]),
                mask=mask,
            ))

        return detections

    # ── helpers ──────────────────────────────────────────────

    @staticmethod
    def _xywh2xyxy(b: np.ndarray) -> np.ndarray:
        out = np.empty_like(b)
        out[:, 0] = b[:, 0] - b[:, 2] / 2
        out[:, 1] = b[:, 1] - b[:, 3] / 2
        out[:, 2] = b[:, 0] + b[:, 2] / 2
        out[:, 3] = b[:, 1] + b[:, 3] / 2
        return out

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            ix1 = np.maximum(x1[i], x1[order[1:]])
            iy1 = np.maximum(y1[i], y1[order[1:]])
            ix2 = np.minimum(x2[i], x2[order[1:]])
            iy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)
            order = order[1:][iou <= iou_thres]
        return np.array(keep, dtype=np.int32)

    def _decode_mask(
        self,
        coeffs: np.ndarray,       # (32,)
        protos: np.ndarray,       # (32, 160, 160)
        bbox_orig: np.ndarray,    # [x1,y1,x2,y2] orijinal koordinat
        orig_shape: Tuple[int, int],
        scale: float,
        pad: Tuple[int, int],
    ) -> np.ndarray:
        proto_h, proto_w = protos.shape[1], protos.shape[2]

        # Ham mask: (32,) @ (32, 160*160) → (160, 160)
        raw = (coeffs @ protos.reshape(self.num_masks, -1)).reshape(proto_h, proto_w)

        # Sigmoid (numerically stable)
        raw = np.where(raw >= 0, 1 / (1 + np.exp(-raw)), np.exp(raw) / (1 + np.exp(raw)))

        # Proto koordinatlarına karşılık gelen bbox crop
        # (proto_space bbox = orig_bbox * scale_proto / orig)
        orig_h, orig_w = orig_shape
        scale_x = proto_w / orig_w
        scale_y = proto_h / orig_h
        px1 = int(np.clip(bbox_orig[0] * scale_x, 0, proto_w))
        py1 = int(np.clip(bbox_orig[1] * scale_y, 0, proto_h))
        px2 = int(np.clip(bbox_orig[2] * scale_x, 0, proto_w))
        py2 = int(np.clip(bbox_orig[3] * scale_y, 0, proto_h))

        # Sadece bbox ROI'yi upsample et → çok daha hızlı
        roi_proto = raw[py1:py2, px1:px2]
        if roi_proto.size == 0:
            return np.zeros((orig_h, orig_w), dtype=np.uint8)

        x1, y1, x2, y2 = (int(bbox_orig[0]), int(bbox_orig[1]),
                           int(bbox_orig[2]), int(bbox_orig[3]))
        roi_w, roi_h = max(1, x2 - x1), max(1, y2 - y1)

        roi_full = cv2.resize(roi_proto, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)

        # Pre-allocated full mask
        full_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        full_mask[y1:y2, x1:x2] = (roi_full > self.mask_thres).astype(np.uint8) * 255
        return full_mask


# ══════════════════════════════════════════════════════════════
#  3. RENDER
# ══════════════════════════════════════════════════════════════

# Sabit renk paleti (class_id % len)
PALETTE = [
    (50, 220, 80),    # yeşil
    (50, 120, 220),   # mavi
    (220, 80, 50),    # kırmızı
    (220, 200, 50),   # sarı
    (160, 50, 220),   # mor
]


def draw(
    frame: np.ndarray,
    detections: List[Detection],
    class_names: Optional[List[str]] = None,
    mask_alpha: float = 0.45,
    draw_masks: bool = True,
) -> np.ndarray:
    """
    Bbox + label + mask overlay — minimal kopya.
    Mask overlay için tek bir addWeighted çağrısı (tüm maskeler birleştirilir).
    """
    out = frame.copy()

    if draw_masks:
        # Tüm maskeleri tek bir overlay'de birleştir → tek addWeighted
        overlay = np.zeros_like(frame, dtype=np.uint8)
        for det in detections:
            if det.mask is not None:
                color = PALETTE[det.class_id % len(PALETTE)]
                overlay[det.mask > 0] = color
        if overlay.any():
            out = cv2.addWeighted(out, 1.0, overlay, mask_alpha, 0)

    for det in detections:
        color = PALETTE[det.class_id % len(PALETTE)]
        x1, y1, x2, y2 = det.bbox
        label = f"{class_names[det.class_id] if class_names else 'card'} {det.confidence:.2f}"

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

    return out


# ══════════════════════════════════════════════════════════════
#  4. MAIN LOOP
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="card_detector_fp16.onnx")
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--no-mask", action="store_true", help="Mask decode'u devre dışı bırak")
    parser.add_argument("--mask-alpha", type=float, default=0.45)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    # Session
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = args.threads
    session = ort.InferenceSession(args.model, sess_options=opts, providers=["CPUExecutionProvider"])

    inp_meta = session.get_inputs()[0]
    input_name = inp_meta.name
    use_fp16 = inp_meta.type == "tensor(float16)"
    has_seg = len(session.get_outputs()) >= 2   # seg model mi bbox-only mi?

    print(f"[model] {args.model}")
    print(f"[model] FP16 input: {use_fp16}  |  Segmentation: {has_seg}")

    pp = PostProcessor(
        conf_thres=args.conf,
        iou_thres=args.iou,
        input_size=args.input_size,
        num_classes=1,
    )

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # latency azalt: buffer'da bekletme

    # FPS ölçümü için rolling window
    fps_buf = []
    decode_masks = has_seg and not args.no_mask

    print("Kamera başladı. Çıkmak için 'q'  |  Mask toggle: 'm'")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        orig_h, orig_w = frame.shape[:2]

        # Preprocess
        inp, scale, pad = preprocess(frame, args.input_size, use_fp16)

        # Inference
        t0 = time.perf_counter()
        outputs = session.run(None, {input_name: inp})
        infer_ms = (time.perf_counter() - t0) * 1000

        output0 = outputs[0]
        output1 = outputs[1] if has_seg else None

        # Postprocess
        t1 = time.perf_counter()
        detections = pp.run(
            output0, output1,
            orig_shape=(orig_h, orig_w),
            scale=scale, pad=pad,
            decode_masks=decode_masks,
        )
        post_ms = (time.perf_counter() - t1) * 1000

        # Render
        frame = draw(frame, detections, mask_alpha=args.mask_alpha, draw_masks=decode_masks)

        # FPS overlay
        total_ms = infer_ms + post_ms
        fps_buf.append(total_ms)
        if len(fps_buf) > 30:
            fps_buf.pop(0)
        avg_ms = sum(fps_buf) / len(fps_buf)

        info = (
            f"Infer: {infer_ms:.1f}ms  Post: {post_ms:.1f}ms  "
            f"FPS: {1000/avg_ms:.1f}  Det: {len(detections)}"
        )
        cv2.putText(frame, info, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2, cv2.LINE_AA)

        cv2.imshow("Card Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("m"):
            decode_masks = not decode_masks
            print(f"[toggle] Mask: {'ON' if decode_masks else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()