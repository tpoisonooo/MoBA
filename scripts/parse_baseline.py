"""Parse train.log and generate baseline report (JSON + plots)."""
import json
import re
import csv
from collections import defaultdict

log_path = "outputs/moba_baseline/train.log"
report_json = "outputs/moba_baseline/baseline_report.json"
report_csv = "outputs/moba_baseline/baseline_metrics.csv"
plot_path = "outputs/moba_baseline/baseline_plots.png"

# 1. Parse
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

# 2. Aggregate MFU per global step
mfu_avg = {}
for step, vals in sorted(mfu_records.items()):
    avg_mfu = sum(v["mfu"] for v in vals) / len(vals)
    avg_throughput = sum(v["throughput"] for v in vals) / len(vals)
    avg_time = sum(v["time_ms"] for v in vals) / len(vals)
    mfu_avg[step] = {
        "mfu_avg": avg_mfu,
        "throughput_avg": avg_throughput,
        "time_ms_avg": avg_time,
        "micro_batches": len(vals),
    }

# 3. Align loss with MFU by step (loss idx+1 = step)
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

# 4. Summary stats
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

# 5. Save JSON
report = {
    "summary": summary,
    "metrics": metrics,
}
with open(report_json, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)
print(f"Saved JSON report: {report_json}")

# 6. Save CSV
with open(report_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["step", "epoch", "loss", "learning_rate", "mfu", "throughput", "time_ms"])
    writer.writeheader()
    writer.writerows(metrics)
print(f"Saved CSV report: {report_csv}")

# 7. Plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

steps = [m["step"] for m in metrics]
losses = [m["loss"] for m in metrics]
mfus = [m["mfu"] if m["mfu"] is not None else float('nan') for m in metrics]

fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Loss curve
axes[0].plot(steps, losses, color="steelblue", linewidth=1.2)
axes[0].set_ylabel("Loss", fontsize=12)
axes[0].set_title("Baseline Training: Qwen2.5-0.5B + MoBA (chunk=512, topk=3, seq=1024)", fontsize=13)
axes[0].grid(True, alpha=0.3)
axes[0].axhline(summary["avg_loss"], color="orange", linestyle="--", label=f"Avg Loss={summary['avg_loss']:.3f}")
axes[0].legend(loc="upper right")

# MFU curve
# Only plot valid MFU points
valid_steps = [s for s, m in zip(steps, mfus) if not (m != m)]  # nan check
valid_mfus_plot = [m for m in mfus if not (m != m)]
axes[1].scatter(valid_steps, valid_mfus_plot, s=8, color="green", alpha=0.6, label="MFU per step")
# Add rolling mean over valid values only
window = 20
if len(valid_mfus_plot) >= window:
    rolling = []
    for i in range(len(mfus)):
        window_vals = [mfus[j] for j in range(max(0, i-window+1), i+1) if not (mfus[j] != mfus[j])]
        rolling.append(sum(window_vals)/len(window_vals) if window_vals else float('nan'))
    axes[1].plot(steps, rolling, color="darkgreen", linewidth=1.5, label=f"Rolling mean ({window})")
axes[1].set_xlabel("Training Step", fontsize=12)
axes[1].set_ylabel("MFU (%)", fontsize=12)
axes[1].set_title(f"MFU (avg={summary['avg_mfu']:.2f}%, max={summary['max_mfu']:.2f}%)", fontsize=13)
axes[1].grid(True, alpha=0.3)
axes[1].legend(loc="lower right")

plt.tight_layout()
fig.savefig(plot_path, dpi=150)
print(f"Saved plot: {plot_path}")

# Print summary
print("\n=== Baseline Summary ===")
for k, v in summary.items():
    print(f"  {k}: {v}")
