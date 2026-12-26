# Card Detector Mobile Assessment

## Snapshot

- Model file: `card_detector.onnx`
- File size: `28.66 MB`
- Parameter count: `7,398,422`
- Weight precision: `float32`
- Input tensor: `images` -> `[1, 3, 640, 640]`
- Outputs:
  - `output0` -> `[1, 25200, 38]`
  - `output1` -> `[1, 32, 160, 160]`
- Opset: `ai.onnx = 12`
- Producer: `pytorch 2.8.0`

## What The Model Looks Like

This is not a plain bounding-box detector. The second output is a mask prototype tensor, which means the model behaves like a one-class detection plus segmentation head. In practice that changes the mobile pipeline in two ways:

1. Postprocess must decode both detection logits and mask coefficients.
2. If the product only needs card boxes or corners, the segmentation branch is extra latency and memory cost.

The `38` channels in `output0` strongly suggest a structure close to `box + obj + class + mask coeffs`, so the current export is better treated as a segmentation-capable detector rather than a lightweight box-only model.

## Measured Results In This Workspace

Benchmarks were collected on the local desktop CPU using ONNX Runtime CPUExecutionProvider, so they are only a reference point, not a mobile guarantee.

| Artifact | Load Time | Avg Inference |
| --- | ---: | ---: |
| `card_detector.onnx` | `17.42 ms` | `74.81 ms` |
| `ort_mobile/card_detector.optimized.onnx` | `16.00 ms` | `73.71 ms` |
| `ort_mobile/card_detector.ort` | `13.45 ms` | `79.02 ms` |
| `ort_mobile/card_detector.with_runtime_opt.ort` | `24.91 ms` | `93.08 ms` |

Interpretation:

- The model is already relatively compact for FP32 at roughly `29 MB`, but it is not lightweight enough to assume `20-50 ms` live inference on mobile CPU.
- The current `640x640` fixed input is the biggest latency driver.
- ORT conversion helps packaging and mobile deployment, but by itself does not solve runtime latency for this model.
- The `Runtime` optimization style is not faster on plain CPU here, which is expected because it is intended for compiling execution providers such as `NNAPI` and `CoreML`.

## Mobile Readiness Verdict

Current status: `deployable with optimization`, but `not yet safe` for the target real-time budget if we rely on plain FP32 CPU inference.

Why:

- `71-81 ms` class reference latency is already above the requested `20-50 ms` window.
- `74-93 ms` class reference latency is already above the requested `20-50 ms` window.
- The model uses a mask branch, which increases postprocess and memory pressure.
- All weights are `float32`, so there is clear room for FP16 or INT8 optimization.
- Input shape is fixed at `640x640`, which blocks easy runtime downscaling without re-exporting the model.

## Recommended Deployment Path

Primary path: `ONNX Runtime Mobile`

- Keep the model in ONNX/ORT format instead of converting first to TFLite.
- Use `ort_mobile/card_detector.with_runtime_opt.ort` for iOS CoreML EP or Android NNAPI, because ONNX Runtime recommends `Runtime` style when using compiling execution providers.
- Use `ort_mobile/card_detector.ort` for pure CPU or simpler fixed-kernel deployments.

Pipeline:

1. Camera frame capture in native layer.
2. Fast YUV420/BGRA to RGB conversion.
3. Resize and normalize to `640x640`.
4. Run ONNX Runtime session on a worker thread.
5. Decode `output0` detections.
6. Decode `output1` mask prototypes only for high-confidence detections.
7. Apply NMS and optional temporal smoothing/tracking.
8. Render overlays on preview thread.

## Platform Guidance

### Android

- First try `NNAPI` on Android 9+ devices.
- If NNAPI coverage is inconsistent across devices, use `XNNPACK` as the dependable CPU acceleration fallback.
- Avoid running inference on every frame; start with `10-15 FPS` inference on top of `30 FPS` camera preview and interpolate overlays between runs.

### iOS

- First try `CoreML Execution Provider` with static input shapes.
- The current model already has a static `640x640` input, which is good for CoreML partitioning.
- Use `MLProgram` format where target iOS version allows it.

## Optimization Priorities

1. Quantization:
   - Best next step is post-training static INT8 quantization with a calibration set.
   - If accuracy drops too much, use FP16 as the safer compromise.
2. Input Resolution:
   - Re-export a `320x320` or `416x416` variant and compare recall against latency.
3. Architecture Simplification:
   - If segmentation is not a product requirement, train/export a detection-only head.
4. Frame Scheduling:
   - Run inference every `2nd` or `3rd` frame and track between detections.
5. Memory Control:
   - Reuse image buffers, tensors, and mask workspaces.
   - Keep preprocessing and postprocessing native to avoid repeated allocations across the bridge.

## Why ONNX Runtime Is The Best Fit Here

- The model is already ONNX, so no conversion tax is required to reach mobile.
- We generated `.ort` artifacts and reduced-operator configs in `ort_mobile/`.
- ONNX Runtime supports mobile execution providers that matter here:
  - `NNAPI` for Android acceleration
  - `CoreML` for iOS acceleration
  - `XNNPACK` as an optimized Arm CPU fallback

## Important Caveat About Reduced Mobile Builds

The generated operator config files are useful only if you build a custom reduced ONNX Runtime package. Current ONNX Runtime documentation notes that pre-built ORT Mobile packages with reduced operator support are no longer provided starting from `1.19`, so prebuilt packages should be treated as full-operator builds unless you compile a custom runtime yourself. Also note that the generated config includes a `com.microsoft` contrib op, so a custom reduced build must include that contrib kernel set as well.

## Files Added During This Assessment

- `ort_mobile/card_detector.ort`
- `ort_mobile/card_detector.with_runtime_opt.ort`
- `ort_mobile/card_detector.required_operators_and_types.config`
- `ort_mobile/card_detector.required_operators_and_types.with_runtime_opt.config`
- `scripts/analyze_onnx_mobile.py`

## Suggested Next Step

The highest-leverage next action is to produce two new variants and benchmark them on an actual device:

1. `FP16 640x640`
2. `INT8 320x320` or `INT8 416x416`

If you want, the next step can be building a concrete Android or iOS sample inference wrapper around the generated ORT model artifacts.
