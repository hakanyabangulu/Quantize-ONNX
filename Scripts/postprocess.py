#!/usr/bin/env python3
"""
postprocess.py
--------------
YOLOv5-seg modelinin iki çıktısını işler:
  output0: (1, 25200, 38) → bbox + conf + class + 32 mask coeff
  output1: (1, 32, 160, 160) → prototype masks

Pipeline:
  1. Confidence threshold filtresi
  2. NMS (Non-Maximum Suppression)
  3. Mask decode (coeff @ prototypes → sigmoid → resize)

Kullanım (standalone test):
    python postprocess.py

Import olarak kullanım:
    from postprocess import PostProcessor
    pp = PostProcessor(conf_thres=0.25, iou_thres=0.45)
    detections = pp.run(output0, output1, orig_shape=(1080, 1920))
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


# ── Veri yapısı ───────────────────────────────────────────────────────────────

@dataclass
class Detection:
    """Tek bir tespit sonucunu temsil eder."""
    bbox: np.ndarray          # [x1, y1, x2, y2] — orijinal görüntü koordinatları
    confidence: float
    class_id: int
    mask: Optional[np.ndarray] = field(default=None)   # (H, W) binary uint8 mask


# ── PostProcessor ─────────────────────────────────────────────────────────────

class PostProcessor:
    """
    YOLOv5-seg modeli için tam postprocess pipeline.

    Args:
        conf_thres:    Minimum object confidence (default 0.25)
        iou_thres:     NMS IoU eşiği (default 0.45)
        max_det:       Çıktıdaki maksimum tespit sayısı
        input_size:    Modelin giriş boyutu (default 640)
        num_classes:   Sınıf sayısı (output0'dan otomatik çıkar)
        num_masks:     Mask prototype sayısı (default 32)
        mask_thres:    Binary mask için sigmoid eşiği (default 0.5)
    """

    def __init__(
        self,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 100,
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

    # ── Public API ────────────────────────────────────────────────────────────

    def run(
        self,
        output0: np.ndarray,          # (1, 25200, 38)
        output1: np.ndarray,          # (1, 32, 160, 160)
        orig_shape: Tuple[int, int],  # (H, W) — kamera frame'inin orijinal boyutu
    ) -> List[Detection]:
        """
        Ham model çıktılarını işleyip Detection listesi döner.

        Args:
            output0:    Bbox + score + mask coeff tensörü
            output1:    Prototype mask tensörü
            orig_shape: Orijinal frame boyutu (H, W)

        Returns:
            List[Detection] — NMS sonrası tespitler, mask decode edilmiş
        """
        preds = output0[0]          # (25200, 38)
        protos = output1[0]         # (32, 160, 160)

        # 1. Confidence filtresi
        scores = preds[:, 4]        # object confidence
        mask_candidates = scores > self.conf_thres
        preds = preds[mask_candidates]

        if len(preds) == 0:
            return []

        # 2. Class scores
        class_scores = preds[:, 5: 5 + self.num_classes]   # (N, num_classes)
        class_ids = np.argmax(class_scores, axis=1)         # (N,)
        class_confs = class_scores[np.arange(len(preds)), class_ids]
        confidences = preds[:, 4] * class_confs             # obj_conf * cls_conf

        # 3. xywh → xyxy (model koordinatları)
        boxes_xywh = preds[:, :4]
        boxes_xyxy = self._xywh2xyxy(boxes_xywh)

        # 4. NMS
        keep = self._nms(boxes_xyxy, confidences, self.iou_thres)
        keep = keep[: self.max_det]

        boxes_xyxy = boxes_xyxy[keep]
        confidences = confidences[keep]
        class_ids = class_ids[keep]
        mask_coeffs = preds[keep, 5 + self.num_classes:]    # (K, 32)

        # 5. Koordinatları orijinal boyuta scale et
        scale_x = orig_shape[1] / self.input_size
        scale_y = orig_shape[0] / self.input_size
        boxes_orig = self._scale_boxes(boxes_xyxy, scale_x, scale_y, orig_shape)

        # 6. Mask decode
        detections = []
        for i in range(len(boxes_orig)):
            mask = self._decode_mask(
                coeffs=mask_coeffs[i],
                protos=protos,
                bbox_orig=boxes_orig[i],
                orig_shape=orig_shape,
            )
            detections.append(Detection(
                bbox=boxes_orig[i].astype(np.int32),
                confidence=float(confidences[i]),
                class_id=int(class_ids[i]),
                mask=mask,
            ))

        return detections

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _xywh2xyxy(boxes: np.ndarray) -> np.ndarray:
        """Merkez-format → köşe-format dönüşümü."""
        out = np.empty_like(boxes)
        out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2   # x1
        out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2   # y1
        out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2   # x2
        out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2   # y2
        return out

    @staticmethod
    def _nms(
        boxes: np.ndarray,
        scores: np.ndarray,
        iou_thres: float,
    ) -> np.ndarray:
        """
        Saf NumPy NMS implementasyonu.
        OpenCV veya torchvision bağımlılığı olmadan çalışır.
        """
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            # IoU hesabı — kalan kutularla
            ix1 = np.maximum(x1[i], x1[order[1:]])
            iy1 = np.maximum(y1[i], y1[order[1:]])
            ix2 = np.minimum(x2[i], x2[order[1:]])
            iy2 = np.minimum(y2[i], y2[order[1:]])

            inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
            union = areas[i] + areas[order[1:]] - inter
            iou = inter / (union + 1e-7)

            order = order[1:][iou <= iou_thres]

        return np.array(keep, dtype=np.int32)

    @staticmethod
    def _scale_boxes(
        boxes: np.ndarray,
        scale_x: float,
        scale_y: float,
        orig_shape: Tuple[int, int],
    ) -> np.ndarray:
        """Model koordinatlarını orijinal frame boyutuna scale eder ve kliplar."""
        out = boxes.copy().astype(np.float32)
        out[:, 0] *= scale_x
        out[:, 1] *= scale_y
        out[:, 2] *= scale_x
        out[:, 3] *= scale_y
        out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, orig_shape[1])
        out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, orig_shape[0])
        return out

    def _decode_mask(
        self,
        coeffs: np.ndarray,         # (32,)
        protos: np.ndarray,         # (32, 160, 160)
        bbox_orig: np.ndarray,      # [x1, y1, x2, y2] orijinal koordinatlar
        orig_shape: Tuple[int, int],
    ) -> np.ndarray:
        """
        Mask decode adımları:
          1. coeffs @ protos → (160, 160) ham mask
          2. Sigmoid aktivasyonu
          3. Orijinal frame boyutuna upsample
          4. Bbox ROI dışını sıfırla
          5. Binary threshold → uint8 mask
        """
        # (32,) @ (32, 160*160) → (160*160,) → (160, 160)
        proto_h, proto_w = protos.shape[1], protos.shape[2]
        raw_mask = (coeffs @ protos.reshape(self.num_masks, -1)).reshape(proto_h, proto_w)

        # Sigmoid
        raw_mask = 1.0 / (1.0 + np.exp(-raw_mask))

        # Orijinal boyuta upsample (bilinear)
        orig_h, orig_w = orig_shape
        mask_full = cv2.resize(raw_mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # Bbox dışını maskele
        x1, y1, x2, y2 = (
            int(bbox_orig[0]), int(bbox_orig[1]),
            int(bbox_orig[2]), int(bbox_orig[3]),
        )
        roi_mask = np.zeros((orig_h, orig_w), dtype=np.float32)
        roi_mask[y1:y2, x1:x2] = mask_full[y1:y2, x1:x2]

        # Binary threshold
        binary_mask = (roi_mask > self.mask_thres).astype(np.uint8) * 255
        return binary_mask


# ── Görselleştirme yardımcısı ─────────────────────────────────────────────────

def draw_detections(
    frame: np.ndarray,
    detections: List[Detection],
    class_names: Optional[List[str]] = None,
    mask_alpha: float = 0.4,
) -> np.ndarray:
    """
    Tespitleri frame üzerine çizer.

    Args:
        frame:       BGR görüntü (orijinal boyutta)
        detections:  PostProcessor.run() çıktısı
        class_names: Sınıf isimleri listesi (opsiyonel)
        mask_alpha:  Mask overlay saydamlığı

    Returns:
        Annotated BGR frame
    """
    output = frame.copy()
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]

    for det in detections:
        color = colors[det.class_id % len(colors)]
        x1, y1, x2, y2 = det.bbox

        # Bbox
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        # Label
        label = f"{class_names[det.class_id] if class_names else det.class_id} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(output, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(output, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

        # Mask overlay
        if det.mask is not None:
            colored_mask = np.zeros_like(frame, dtype=np.uint8)
            colored_mask[det.mask > 0] = color
            output = cv2.addWeighted(output, 1.0, colored_mask, mask_alpha, 0)

    return output


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import onnxruntime as ort

    MODEL_PATH = "card_detector.onnx"
    INPUT_SHAPE = (1, 3, 640, 640)
    ORIG_SHAPE  = (720, 1280)   # simüle edilen kamera frame'i

    print(f"Model yükleniyor: {MODEL_PATH}")
    sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    # Rastgele frame simülasyonu
    frame_np = np.random.rand(*INPUT_SHAPE).astype(np.float32)

    # Inference
    t0 = time.perf_counter()
    out0, out1 = sess.run(None, {inp_name: frame_np})
    infer_ms = (time.perf_counter() - t0) * 1000

    print(f"Inference: {infer_ms:.1f} ms")
    print(f"output0: {out0.shape}  output1: {out1.shape}")

    # Postprocess
    pp = PostProcessor(conf_thres=0.25, iou_thres=0.45, num_classes=1)

    t0 = time.perf_counter()
    detections = pp.run(out0, out1, orig_shape=ORIG_SHAPE)
    post_ms = (time.perf_counter() - t0) * 1000

    print(f"Postprocess: {post_ms:.1f} ms")
    print(f"Tespit sayısı: {len(detections)}")

    for i, det in enumerate(detections):
        print(
            f"  [{i}] class={det.class_id}  conf={det.confidence:.3f}"
            f"  bbox={det.bbox.tolist()}"
            f"  mask_shape={det.mask.shape if det.mask is not None else None}"
        )

    print(f"\nToplam pipeline: {infer_ms + post_ms:.1f} ms")