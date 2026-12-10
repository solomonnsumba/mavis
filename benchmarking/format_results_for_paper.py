"""Turn benchmark_all_models.py's output JSON into LaTeX-ready numbers and
table rows (LaTeX). Run locally on the Mac
after pulling benchmark_results.json back from the Pi:

    scp pi@<device-ip>:~/inference_files/benchmark_results.json .
    python3 format_results_for_paper.py benchmark_results.json
"""
import json
import sys

BMC_GPU_MS = 56.0  # reported A100 figure, nsumba2026bmc

def fmt(x, nd=1):
    return f"{x:,.{nd}f}"

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "benchmark_results.json"
    with open(path) as f:
        d = json.load(f)

    print(f"Video: {d['total_frames']} frames @ {d['fps']:.2f}fps, "
          f"{len(d['sample_indices'])} samples\n")

    print("=== Latency summary table (LaTeX row format) ===")
    print("Model & N & Mean (ms) & Std & Min & Max & Median & vs.\\ GPU (56ms) \\\\")
    for name, mres in d["models"].items():
        s = mres["summary"]
        gap = s["mean_ms"] / BMC_GPU_MS
        print(f"{name} & {s['n_frames']} & {fmt(s['mean_ms'])} & {fmt(s['std_ms'])} & "
              f"{fmt(s['min_ms'])} & {fmt(s['max_ms'])} & {fmt(s['median_ms'])} & "
              f"{fmt(gap)}$\\times$ \\\\")

    print("\n=== Thermal summary table (LaTeX row format) ===")
    print("Model & N inferences & Start temp & End temp & Max temp & Delta \\\\")
    for name, mres in d["models"].items():
        t = mres["thermal_summary"]
        print(f"{name} & {t['n_inferences']} & {fmt(t['start_temp_c'])}\\,C & "
              f"{fmt(t['end_temp_c'])}\\,C & {fmt(t['max_temp_c'])}\\,C & "
              f"{fmt(t['delta_temp_c'])}\\,C \\\\")

    print("\n=== Detection summary (per model) ===")
    for name, mres in d["models"].items():
        n_frames_with_det = sum(1 for fr in mres["frames"] if fr["n_detections"] > 0)
        total_dets = sum(fr["n_detections"] for fr in mres["frames"])
        classes_seen = set()
        top_conf = 0.0
        for fr in mres["frames"]:
            for det in fr["detections"]:
                classes_seen.add(det["class"])
                top_conf = max(top_conf, det["conf"])
        print(f"{name}: {n_frames_with_det}/{len(mres['frames'])} frames with >=1 detection, "
              f"{total_dets} total detections, classes seen: {sorted(classes_seen)}, "
              f"top confidence: {top_conf:.3f}")

    print("\n=== Headline numbers for abstract/conclusion ===")
    yolo_means = [d["models"][m]["summary"]["mean_ms"] for m in d["models"] if "rtdetr" not in m]
    if yolo_means:
        best_yolo = min(yolo_means)
        print(f"Best nano-model mean latency: {fmt(best_yolo)} ms "
              f"({fmt(best_yolo / BMC_GPU_MS)}x the reported {BMC_GPU_MS}ms GPU figure)")
    if "rtdetr" in d["models"]:
        rt = d["models"]["rtdetr"]["summary"]["mean_ms"]
        print(f"RT-DETR mean latency: {fmt(rt)} ms ({fmt(rt / BMC_GPU_MS)}x GPU figure)")

if __name__ == "__main__":
    main()
