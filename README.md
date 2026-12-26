# Card Detector — ONNX/ORT Mobile

ONNX/ORT mobile pipeline for one-class card detection and instance segmentation, including FP16/INT8 model variants, post-processing, webcam inference, and ONNX Runtime Mobile exports.

## GitHub description

> ONNX/ORT mobile card detection and instance segmentation pipeline with FP16/INT8 exports.

## What is included?

- `Model/`: FP32, FP16, and INT8 ONNX model artifacts.
- `Scripts/card_detector.py`: real-time webcam inference with bounding boxes and optional masks.
- `Scripts/postprocess.py`: NumPy/OpenCV NMS and mask decoding utilities.
- `Scripts/fp16_export.py`: FP32 → FP16 conversion and benchmark helper.
- `Scripts/export_ort.py`: ONNX → ORT Mobile conversion and benchmark helper.
- `ort_mobile/`: optimized ONNX/ORT artifacts and reduced-operator configuration files.
- `docs/card_detector_mobile_assessment.md`: mobile deployment assessment and optimization notes.

## Quick start

Create an environment and install the runtime dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy opencv-python onnx onnxruntime
```

Run webcam inference from the project root:

```bash
python Scripts/card_detector.py --model Model/card_detector_fp16.onnx
```

Useful options:

```bash
python Scripts/card_detector.py --model Model/card_detector_fp16.onnx --no-mask
python Scripts/card_detector.py --model Model/card_detector_fp16.onnx --cam 1
python Scripts/fp16_export.py --model Model/card_detector.onnx
python Scripts/export_ort.py --model Model/card_detector_int8.onnx
```

Press `q` to exit the camera window. Press `m` to toggle mask rendering.

## Model and deployment notes

The models use a fixed `640x640` input and expose detection output plus mask prototypes. The included benchmarks were measured on a desktop CPU and should not be treated as mobile performance guarantees. See the [mobile assessment](docs/card_detector_mobile_assessment.md) before choosing a deployment target or execution provider.

## Legal, privacy, and responsible-use notes

- This repository contains a computer-vision detector; no feature in the included code is intended to enable unlawful access, payment fraud, identity theft, or bypassing security controls.
- Camera inference should be used only with the necessary permissions and with the consent of people being recorded. Do not collect, store, or share camera frames unless there is a lawful basis and a clear purpose.
- The provenance and license of the supplied ONNX model files and their training data are not documented in this repository. Verify those rights before publishing, redistributing, or using the model commercially.
- No project license has been declared yet. Until a license is added by the project owner, treat the source code and model artifacts as “all rights reserved” and obtain permission before reuse or redistribution.

## Status

Experimental. Accuracy, latency, model provenance, and mobile delegate compatibility still need to be validated on the target device and dataset.
