#!/usr/bin/env python3
"""Plot loss curves to verify alignment across experiment branches."""

import pandas as pd
import matplotlib.pyplot as plt

experiments = [
    ("baseline/qwen2.5-3b-seq4096-baseline", "Baseline", "#888888"),
    ("experiments/involve-torch-compile", "+ torch.compile", "#E69F00"),
    ("experiments/disable-use-cache", "+ disable use_cache", "#56B4E9"),
    ("experiments/increase-batch-size-v2", "+ increase batch size", "#009E73"),
    ("experiments/moba_fa4_demo", "+ FA4 demo", "#CC79A7"),
]

fig, ax = plt.subplots(figsize=(10, 6))

for path, label, color in experiments:
    df = pd.read_csv(f"{path}/baseline_metrics.csv")
    ax.plot(df["step"], df["loss"], marker='o', markersize=3, label=label, color=color, alpha=0.8)

ax.set_xlabel("Step", fontsize=12)
ax.set_ylabel("Loss", fontsize=12)
ax.set_title("Loss Curve Alignment Across Optimizations", fontsize=14, fontweight='bold')
ax.legend(loc='upper right')
ax.grid(True, linestyle='--', alpha=0.5)
ax.set_ylim(7, 15)
plt.tight_layout()
plt.savefig("loss_alignment.png", dpi=150)
print("Saved loss_alignment.png")
