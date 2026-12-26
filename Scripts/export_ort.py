#!/usr/bin/env python3
"""
export_ort.py
-------------
ONNX modelini ORT Mobile formatına (.ort) export eder.

Kullanım:
    python export_ort.py --model card_detector_int8.onnx
    python export_ort.py --model card_detector_int8.onnx --compare card_detector.onnx
    python export_ort.py --model card_detector_int8.onnx --delegate-guide
"""

import argparse
import inspect
import os
import pathlib
import shutil
import time

import numpy as np
import onnxruntime as ort


# ── ORT Export ────────────────────────────────────────────────────────────────

def export_ort_format(model_path: str, output_path: str) -> str:
    try:
        from onnxruntime.tools import convert_onnx_models_to_ort

        tmp_dir = pathlib.Path("_ort_tmp")
        tmp_dir.mkdir(exist_ok=True)

        tmp_model = tmp_dir / pathlib.Path(model_path).name
        shutil.copy2(model_path, tmp_model)

        print(f"[export] ORT format dönüşümü başlıyor: {model_path}")

        sig    = inspect.signature(convert_onnx_models_to_ort.convert_onnx_models_to_ort)
        params = sig.parameters

        # Path objesi gerekiyor — string kabul etmiyor (>= 1.16)
        kwargs = dict(model_path_or_dir=tmp_dir, output_dir=tmp_dir)

        if "optimization_style" in params:
            kwargs["optimization_style"] = "Fixed"
        elif "optimization_level" in params:
            kwargs["optimization_level"] = "all"

        convert_onnx_models_to_ort.convert_onnx_models_to_ort(**kwargs)

        ort_stem    = pathlib.Path(model_path).stem
        ort_file    = tmp_dir / (ort_stem + ".ort")

        # bazı sürümlerde farklı isimle üretilebilir
        if not ort_file.exists():
            candidates = list(tmp_dir.glob("*.ort"))
            if not candidates:
                print("[export] .ort dosyası üretilemedi.")
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return None
            ort_file = candidates[0]

        shutil.move(str(ort_file), output_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)

        size_mb = os.path.getsize(output_path) / 1024 / 1024
        print(f"[export] Tamamlandı → {output_path}  ({size_mb:.2f} MB)")
        return output_path

    except ImportError:
        print("[export] onnxruntime.tools bulunamadı.")
        print("         pip install onnxruntime-tools")
        return None
    except Exception as e:
        shutil.rmtree("_ort_tmp", ignore_errors=True)
        print(f"[export] Hata: {e}")
        return None


# ── Benchmark ─────────────────────────────────────────────────────────────────

def benchmark_ort(model_path: str, warmup: int = 5, runs: int = 30) -> dict:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4

    t_load  = time.perf_counter()
    session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t_load) * 1000

    inp    = session.get_inputs()[0]
    shape  = [d if isinstance(d, int) else 1 for d in inp.shape]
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
        "path":    model_path,
        "size_mb": round(os.path.getsize(model_path) / 1024 / 1024, 2),
        "load_ms": round(load_ms, 2),
        "avg_ms":  round(float(latencies.mean()), 2),
        "p50_ms":  round(float(np.percentile(latencies, 50)), 2),
        "p95_ms":  round(float(np.percentile(latencies, 95)), 2),
    }


# ── Delegate Rehberi ──────────────────────────────────────────────────────────

def print_delegate_guide():
    print("""
╔══════════════════════════════════════════════════════════╗
║           MOBİL DELEGATE KURULUM REHBERİ                ║
╠══════════════════════════════════════════════════════════╣
║                                                          ║
║  iOS (Swift)                                             ║
║  ─────────────────────────────────────────────────────── ║
║  Podfile:                                                ║
║    pod 'onnxruntime-objc'                                ║
║                                                          ║
║  let options = try ORTSessionOptions()                   ║
║  let coreML  = ORTCoreMLExecutionProviderOptions()       ║
║  coreML.enableOnSubgraphs = true                         ║
║  try options.appendCoreMLExecutionProvider(              ║
║      with: coreML)                                       ║
║  let session = try ORTSession(                           ║
║      env: env,                                           ║
║      modelPath: "card_detector_int8.ort",                ║
║      sessionOptions: options)                            ║
║                                                          ║
║  Android (Kotlin)                                        ║
║  ─────────────────────────────────────────────────────── ║
║  build.gradle:                                           ║
║    implementation 'com.microsoft.onnxruntime:            ║
║        onnxruntime-android:latest.release'               ║
║                                                          ║
║  val options = OrtSession.SessionOptions()               ║
║  options.addNnapi()           // Android 8.1+            ║
║  options.addXnnpack(mapOf())  // CPU fallback            ║
║  val session = OrtEnvironment                            ║
║      .getEnvironment()                                   ║
║      .createSession(modelBytes, options)                 ║
║                                                          ║
║  Model: app/src/main/assets/ klasörüne koy               ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
""")


# ── Rapor ─────────────────────────────────────────────────────────────────────

def print_comparison(results: list):
    col = 32
    print("\n" + "═" * 68)
    print(f"{'Model':<{col}} {'Boyut':>8} {'Load':>8} {'Avg':>8} {'P95':>8}")
    print("─" * 68)
    for r in results:
        name = os.path.basename(r["path"])
        print(
            f"{name:<{col}} {r['size_mb']:>7}M {r['load_ms']:>7}ms"
            f" {r['avg_ms']:>7}ms {r['p95_ms']:>7}ms"
        )
    print("═" * 68)
    print()
    print("[not] Mac CPU latency yanıltıcıdır.")
    print("      Gerçek kazanım cihaz üzerinde (CoreML / NNAPI) ölçülecek.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ONNX → ORT Mobile export ve benchmark.")
    parser.add_argument("--model",          required=True)
    parser.add_argument("--compare",        default=None)
    parser.add_argument("--output",         default=None)
    parser.add_argument("--warmup",         type=int, default=5)
    parser.add_argument("--runs",           type=int, default=30)
    parser.add_argument("--skip-export",    action="store_true")
    parser.add_argument("--delegate-guide", action="store_true")
    args = parser.parse_args()

    if args.delegate_guide:
        print_delegate_guide()
        return

    results = []

    if not args.skip_export:
        ort_path = args.output or str(pathlib.Path(args.model).with_suffix(".ort"))
        exported = export_ort_format(args.model, ort_path)
        if exported and os.path.exists(exported):
            print(f"\n[benchmark] ORT ({args.runs} run)...")
            results.append(benchmark_ort(exported, args.warmup, args.runs))

    print(f"\n[benchmark] ONNX ({args.runs} run)...")
    results.append(benchmark_ort(args.model, args.warmup, args.runs))

    if args.compare:
        print(f"\n[benchmark] Compare ({args.runs} run)...")
        results.append(benchmark_ort(args.compare, args.warmup, args.runs))

    if results:
        print_comparison(results)

    print("\n[bilgi] iOS/Android entegrasyon rehberi için:")
    print(f"   python export_ort.py --model {args.model} --delegate-guide")


if __name__ == "__main__":
    main()