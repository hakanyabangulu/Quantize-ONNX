#!/usr/bin/env python3
"""
fp16_export.py
--------------
FP32 ONNX modelini FP16'ya convert eder.
onnxruntime.transformers.optimizer kullanır — ekstra paket gerekmez.

Kullanım:
    python fp16_export.py --model card_detector.onnx
"""

import argparse
import os
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.transformers.float16 import convert_float_to_float16


# ── FP16 Convert ──────────────────────────────────────────────────────────────

def convert_fp16(model_path: str, output_path: str) -> str:
    print(f"[fp16] Yükleniyor: {model_path}")
    model = onnx.load(model_path)

    print("[fp16] FP16'ya convert ediliyor...")
    model_fp16 = convert_float_to_float16(
        model,
        keep_io_types=True,   # input/output FP32 kalır, içi FP16
        disable_shape_infer=False,
    )

    onnx.save(model_fp16, output_path)
    print(f"[fp16] Kaydedildi: {output_path}")
    return output_path


# ── Benchmark ─────────────────────────────────────────────────────────────────

def make_session(model_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(
        model_path,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def benchmark(model_path: str, warmup: int, runs: int) -> dict:
    session = make_session(model_path)
    inp = session.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    sample = np.random.rand(*shape).astype(np.float32)

    for _ in range(warmup):
        session.run(None, {inp.name: sample})

    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {inp.name: sample})
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies = np.array(latencies)
    return {
        "path": model_path,
        "size_mb": round(os.path.getsize(model_path) / (1024 * 1024), 2),
        "avg_ms": round(float(latencies.mean()), 2),
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "min_ms": round(float(latencies.min()), 2),
        "max_ms": round(float(latencies.max()), 2),
    }


# ── Output Verify ─────────────────────────────────────────────────────────────

def verify_outputs(fp32_path: str, fp16_path: str):
    sample = np.random.rand(1, 3, 640, 640).astype(np.float32)
    sess_fp32 = make_session(fp32_path)
    sess_fp16 = make_session(fp16_path)
    inp_name = sess_fp32.get_inputs()[0].name

    out_fp32 = sess_fp32.run(None, {inp_name: sample})
    out_fp16 = sess_fp16.run(None, {inp_name: sample})

    print("\n[verify] Output karşılaştırması (FP32 vs FP16):")
    for i, (a, b) in enumerate(zip(out_fp32, out_fp16)):
        b = b.astype(np.float32)
        mae = float(np.abs(a - b).mean())
        max_err = float(np.abs(a - b).max())
        status = "✅" if mae < 0.05 else ("⚠️ " if mae < 0.2 else "❌")
        print(
            f"  {status} output{i}: shape={list(a.shape)}"
            f"  MAE={mae:.5f}  MaxErr={max_err:.5f}"
        )


# ── Rapor ─────────────────────────────────────────────────────────────────────

def print_report(fp32: dict, fp16: dict):
    speedup = round(fp32["avg_ms"] / fp16["avg_ms"], 2)
    size_reduction = round((1 - fp16["size_mb"] / fp32["size_mb"]) * 100, 1)

    col = 22
    print("\n" + "═" * 58)
    print(f"{'Metrik':<{col}} {'FP32':>10} {'FP16':>10} {'Kazanım':>12}")
    print("─" * 58)
    print(f"{'Boyut (MB)':<{col}} {fp32['size_mb']:>10} {fp16['size_mb']:>10} {f'↓{size_reduction}%':>12}")
    print(f"{'Avg latency (ms)':<{col}} {fp32['avg_ms']:>10} {fp16['avg_ms']:>10} {f'{speedup}x hız':>12}")
    print(f"{'P50 (ms)':<{col}} {fp32['p50_ms']:>10} {fp16['p50_ms']:>10}")
    print(f"{'P95 (ms)':<{col}} {fp32['p95_ms']:>10} {fp16['p95_ms']:>10}")
    print(f"{'Min (ms)':<{col}} {fp32['min_ms']:>10} {fp16['min_ms']:>10}")
    print(f"{'Max (ms)':<{col}} {fp32['max_ms']:>10} {fp16['max_ms']:>10}")
    print("═" * 58)

    target_ms, target_mb = 50, 15
    print("\n[hedef değerlendirmesi]")
    print(f"  {'✅' if fp16['avg_ms'] <= target_ms else '⚠️ '} Latency : {fp16['avg_ms']} ms  (hedef ≤{target_ms} ms)")
    print(f"  {'✅' if fp16['size_mb'] <= target_mb else '⚠️ '} Boyut   : {fp16['size_mb']} MB  (hedef ≤{target_mb} MB)")
    print()
    print("  [not] Mac CPU FP16 için optimize değil.")
    print("        Gerçek kazanım: iOS Metal/CoreML veya Android GPU delegate.")
    print("        Sonraki adım  : CoreML export → iPhone üzerinde benchmark.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    if args.output is None:
        base, ext = os.path.splitext(args.model)
        fp16_path = f"{base}_fp16{ext}"
    else:
        fp16_path = args.output

    convert_fp16(args.model, fp16_path)

    if not args.skip_verify:
        verify_outputs(args.model, fp16_path)

    print(f"\n[benchmark] FP32 ({args.warmup} warmup, {args.runs} run)...")
    fp32_result = benchmark(args.model, args.warmup, args.runs)

    print(f"[benchmark] FP16 ({args.warmup} warmup, {args.runs} run)...")
    fp16_result = benchmark(fp16_path, args.warmup, args.runs)

    print_report(fp32_result, fp16_result)
    print(f"\n[çıktı] FP16 model: {fp16_path}")


if __name__ == "__main__":
    main()