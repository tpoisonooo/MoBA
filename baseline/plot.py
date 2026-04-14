#!/usr/bin/env python3
"""Parse train.log and plot loss/MFU curves for baseline run."""
import json
import re
import csv
import argparse
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--input_dir", type=str, default="baseline/run_16k")
parser.add_argument("--title_suffix", type=str, default="seq=16384, chunk=2048, topk=3")
args = parser.parse_args()

INPUT_DIR = Path(args.input_dir)
log_path = INPUT_DIR / "train.log"
report_json = INPUT_DIR / "baseline_report.json"
report_csv = INPUT_DIR / "baseline_metrics.csv"
plot_path = INPUT_DIR / "baseline_plots.png"

loss_pattern = re.compile(r"\{'loss':\s*([0-9.eE+-]+),\s*'grad_norm':\s*([0-9.eE+-]+),\s*'learning_rate':\s*([0-9.eE+-]+),\s*'epoch':\s*([0-9.eE+-]+)\}")
mfu_pattern = re.compile(r"\[MFU\] step=\s*(\d+)\s*time=\s*([0-9.]+)ms\s*throughput=\s*([0-9.]+)\s*tok/s\s*MFU=\s*([0-9.]+)%")

loss_records = []
mfu_records = defaultdict(list)

with open(log_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        m = loss_pattern.search(line)
        if m:
            loss_records.append({
                "loss": float(m.group(1)),
                "grad_norm": float(m.group(2)),
                "learning_rate": float(m.group(3)),
                "epoch": float(m.group(4)),
            })
        m = mfu_pattern.search(line)
        if m:
            step = int(m.group(1))
            mfu_records[step].append({
                "time_ms": float(m.group(2)),
                "throughput": float(m.group(3)),
                "mfu": float(m.group(4)),
            })

# Aggregate MFU per global step
mfu_avg = {}
for step, vals in sorted(mfu_records.items()):
    mfu_avg[step] = {
        "mfu_avg": sum(v["mfu"] for v in vals) / len(vals),
        "throughput_avg": sum(v["throughput"] for v in vals) / len(vals),
        "time_ms_avg": sum(v["time_ms"] for v in vals) / len(vals),
        "micro_batches": len(vals),
    }

# Align metrics
metrics = []
for idx, loss_rec in enumerate(loss_records):
    step = idx + 1
    m = mfu_avg.get(step, {})
    metrics.append({
        "step": step,
        "loss": loss_rec["loss"],
        "epoch": loss_rec["epoch"],
        "learning_rate": loss_rec["learning_rate"],
        "mfu": m.get("mfu_avg"),
        "throughput": m.get("throughput_avg"),
        "time_ms": m.get("time_ms_avg"),
    })

valid_mfus = [m["mfu"] for m in metrics if m["mfu"] is not None]
summary = {
    "total_steps": len(metrics),
    "final_loss": metrics[-1]["loss"] if metrics else None,
    "avg_loss": sum(m["loss"] for m in metrics) / len(metrics) if metrics else None,
    "min_loss": min(m["loss"] for m in metrics) if metrics else None,
    "avg_mfu": sum(valid_mfus) / len(valid_mfus) if valid_mfus else None,
    "max_mfu": max(valid_mfus) if valid_mfus else None,
    "min_mfu": min(valid_mfus) if valid_mfus else None,
}

# Save JSON
with open(report_json, "w", encoding="utf-8") as f:
    json.dump({"summary": summary, "metrics": metrics}, f, indent=2, ensure_ascii=False)

# Save CSV
with open(report_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["step", "epoch", "loss", "learning_rate", "mfu", "throughput", "time_ms"])
    writer.writeheader()
    writer.writerows(metrics)

# Plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

steps = [m["step"] for m in metrics]
losses = [m["loss"] for m in metrics]
mfus = [m["mfu"] if m["mfu"] is not None else float("nan") for m in metrics]

fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

axes[0].plot(steps, losses, color="steelblue", linewidth=1.2)
axes[0].set_ylabel("Loss", fontsize=12)
axes[0].set_title(f"Baseline: Qwen2.5-0.5B + MoBA ({args.title_suffix})", fontsize=13)
axes[0].grid(True, alpha=0.3)
if summary["avg_loss"]:
    axes[0].axhline(summary["avg_loss"], color="orange", linestyle="--", label=f"Avg Loss={summary['avg_loss']:.3f}")
    axes[0].legend(loc="upper right")

valid_steps = [s for s, m in zip(steps, mfus) if m == m]
valid_mfus_plot = [m for m in mfus if m == m]
axes[1].scatter(valid_steps, valid_mfus_plot, s=10, color="green", alpha=0.6, label="MFU per step")
window = max(1, min(10, len(valid_mfus_plot)//2))
if len(valid_mfus_plot) >= window:
    rolling = []
    for i in range(len(mfus)):
        window_vals = [mfus[j] for j in range(max(0, i-window+1), i+1) if mfus[j] == mfus[j]]
        rolling.append(sum(window_vals)/len(window_vals) if window_vals else float("nan"))
    axes[1].plot(steps, rolling, color="darkgreen", linewidth=1.5, label=f"Rolling mean ({window})")
axes[1].set_xlabel("Training Step", fontsize=12)
axes[1].set_ylabel("MFU (%)", fontsize=12)
if summary["avg_mfu"]:
    axes[1].set_title(f"MFU (avg={summary['avg_mfu']:.2f}%, max={summary['max_mfu']:.2f}%)", fontsize=13)
else:
    axes[1].set_title("MFU", fontsize=13)
axes[1].grid(True, alpha=0.3)
axes[1].legend(loc="lower right")

plt.tight_layout()
fig.savefig(plot_path, dpi=150)

print(f"Saved JSON: {report_json}")
print(f"Saved CSV:  {report_csv}")
print(f"Saved Plot: {plot_path}")
print("\n=== Baseline Summary ===")
for k, v in summary.items():
    print(f"  {k}: {v}")
