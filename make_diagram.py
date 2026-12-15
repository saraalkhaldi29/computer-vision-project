"""make_diagram.py - draws the system pipeline diagram used in the report and slides."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

steps = [
    ("Conveyor\nsimulator", "items, lighting,\nnoise, blur"),
    ("Camera\nwindow", "ROI crop\n240 x 300 px"),
    ("Pre-processing", "grey-world WB\nGaussian blur"),
    ("Segmentation", "HSV, S & V\nthreshold, morphology"),
    ("Features", "contours, centroid,\nmean hue, mean Lab"),
    ("Classifier", "HSV rules or\nLab nearest-centroid"),
    ("Tracker", "centroid matching,\nmajority vote"),
    ("Gate\ncontroller", "timed push into\ncolour bin"),
]
fig, ax = plt.subplots(figsize=(13, 2.6))
w, h, gap = 1.35, 1.0, 0.28
for i, (title, sub) in enumerate(steps):
    x = i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 0.6), w, h, boxstyle="round,pad=0.03",
                                fc="#e8f0fb" if i not in (0, 7) else "#eeeeee", ec="#2f6db5", lw=1.2))
    ax.text(x + w / 2, 1.1, title, ha="center", va="center", fontsize=9.5, weight="bold")
    ax.text(x + w / 2, 0.25, sub, ha="center", va="center", fontsize=7.5, color="#444")
    if i < len(steps) - 1:
        ax.annotate("", (x + w + gap, 1.1), (x + w, 1.1),
                    arrowprops=dict(arrowstyle="->", color="#2f6db5", lw=1.3))
ax.annotate("", (0.6, 1.65), (7 * (w + gap) + 0.7, 1.65),
            arrowprops=dict(arrowstyle="->", color="#999", lw=1, ls="--",
                            connectionstyle="arc3,rad=0.12"))
ax.text(7 * (w + gap) / 2 + 0.6, 2.15, "gate command acts back on the simulated belt",
        ha="center", fontsize=8, color="#777")
ax.set_xlim(-0.1, len(steps) * (w + gap))
ax.set_ylim(-0.2, 2.4)
ax.axis("off")
fig.tight_layout()
fig.savefig("results/system_pipeline.png", dpi=160)
print("saved results/system_pipeline.png")
