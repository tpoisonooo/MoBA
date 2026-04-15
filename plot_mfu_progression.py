#!/usr/bin/env python3
"""Plot MFU progression across optimization steps."""

import matplotlib.pyplot as plt
import numpy as np

steps = [
    "Baseline",
    "+ torch.compile", # 
    "+ disable use_cache",  # 776a7e91fd6c33e66098929b923dfb4a59ef86f1  68.24
    "+ increase batch size", # 688236b0d14ae25aa2c8c7f5bf004d1b6259429b
    "+ FA4 + cuDNN TF32", 
]

mfus = [
    61.01,
    66.35,
    68.24,
    71.67,
    72.93,
]

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(steps, mfus, marker='o', markersize=8, linewidth=2, color='#2E86AB')

# annotate each point with MFU value and improvement over previous
for i, (step, mfu) in enumerate(zip(steps, mfus)):
    ax.annotate(f"{mfu:.2f}%", (i, mfu), textcoords="offset points", xytext=(0, 10), ha='center', fontsize=10, fontweight='bold')
    if i > 0:
        delta = mfu - mfus[i - 1]
        ax.annotate(f"+{delta:.2f}%", (i, mfu), textcoords="offset points", xytext=(0, -18), ha='center', fontsize=9, color='#A23B72')

ax.set_ylabel("MFU (%)", fontsize=12)
ax.set_title("MoBA Training MFU Progression (Qwen2.5-3B, seq=4096)", fontsize=14, fontweight='bold')
ax.set_ylim(58, 80)
ax.grid(True, linestyle='--', alpha=0.5)
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig("mfu_progression.png", dpi=150)
print("Saved mfu_progression.png")
