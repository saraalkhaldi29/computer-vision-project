"""
evaluate.py - Reproduces every number and figure in the report.

  python evaluate.py            # full run (200 items per condition), results in ./results
  python evaluate.py --items 60 # quicker run

Protocol
  * Training data: seed 100, "normal" condition only (Lab centroids are learned here).
  * Test data:     seed 1, every condition, items never seen in training.
  * Classification accuracy: label given when a track crosses the decision line,
    compared with the true colour of the item at that position.
  * Sorting accuracy: bin each item actually landed in vs its true colour
    (includes missed and rejected items, so it measures the whole system).
"""
import argparse
import csv
import json
import os
import time
from multiprocessing import Pool

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simulator import ConveyorSimulator, CONDITIONS, CLASS_NAMES, CAMERA_X, REJECT
from classifier import HSVRuleClassifier, LabCentroidClassifier
from main import SortingController, train_lab_classifier
from vision import detect, segment, gray_world_balance

OUT = "results"
COND_LABELS = {"normal": "Normal", "low_light": "Low light", "noise": "Sensor noise",
               "fast_blur": "Fast belt + blur", "warm_light": "Warm light", "crowded": "Crowded belt"}


def run_condition(condition, clf, n_items, seed=1, white_balance=True, brightness=None):
    sim = ConveyorSimulator(condition, seed=seed)
    if brightness is not None:                 # used by the brightness sweep
        sim.cfg["brightness"] = brightness
    ctrl = SortingController(sim, clf, white_balance)
    y_true, y_pred, times, done = [], [], [], []
    failures = []
    while len(done) < n_items:
        sim.step()
        done.extend(sim.finished)
        sim.finished.clear()
        frame = sim.render_camera(CAMERA_X)
        _, _, decisions, _ = ctrl.process(frame)
        times.append(ctrl.last_ms)
        for tr in decisions:
            it = sim.items_near(*tr.centroid, radius=25)
            if it is not None:
                y_true.append(it.colour)
                y_pred.append(tr.decided)
                if it.colour != tr.decided and len(failures) < 4:
                    failures.append((frame.copy(), tr.centroid, it.colour, tr.decided))
    done = done[:n_items]
    sorted_ok = sum(it.bin == it.colour for it in done)
    rejected = sum(it.bin == REJECT for it in done)
    return {
        "y_true": y_true, "y_pred": y_pred,
        "cls_acc": float(np.mean(np.array(y_true) == np.array(y_pred))) if y_true else 0.0,
        "sort_acc": sorted_ok / len(done),
        "rejected": rejected / len(done),
        "ms": float(np.mean(times)), "fps": 1000.0 / max(np.mean(times), 1e-6),
        "failures": failures,
    }


def _job(args):
    """Worker for the process pool: (condition, classifier, n_items, white_balance)."""
    cond, clf, n, wb = args
    return run_condition(cond, clf, n, white_balance=wb)


BRIGHTNESS_LEVELS = [1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.12]


def _sweep_job(args):
    clf, level, n = args
    return run_condition("normal", clf, n, seed=2, brightness=level)["cls_acc"]


def plot_sweep(sweep, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    styles = {"HSV rules": ("#9aa5b1", "o"), "Lab nearest-centroid": ("#2f6db5", "s"),
              "Lab (a, b only)": ("#e08a2c", "^")}
    for name, vals in sweep.items():
        col, mk = styles[name]
        ax.plot([100 * b for b in BRIGHTNESS_LEVELS], [100 * v for v in vals], marker=mk, color=col, label=name)
    ax.axvline(45, color="#bbb", ls="--", lw=1)
    ax.text(46, 8, "low-light test\ncondition", fontsize=8, color="#777")
    ax.invert_xaxis()
    ax.set_xlabel("Scene brightness (% of normal)")
    ax.set_ylabel("Classification accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion(y_true, y_pred):
    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), int)
    for t, p in zip(y_true, y_pred):
        cm[CLASS_NAMES.index(t), CLASS_NAMES.index(p)] += 1
    return cm


def precision_recall(cm):
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(axis=0), 1)
    rec = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return prec, rec, f1


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if norm[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=35)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted colour")
    ax.set_ylabel("True colour")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_accuracy(rows, path):
    conds = list(CONDITIONS)
    x = np.arange(len(conds))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, (m, col) in enumerate([("HSV rules", "#9aa5b1"), ("Lab nearest-centroid", "#2f6db5")]):
        vals = [100 * next(r["sort_acc"] for r in rows if r["condition"] == c and r["method"] == m)
                for c in conds]
        bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, label=m, color=col)
        ax.bar_label(bars, fmt="%.0f", fontsize=8)
    ax.set_xticks(x, [COND_LABELS[c] for c in conds], fontsize=9)
    ax.set_ylabel("Sorting accuracy (%)")
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_pipeline_figure(path):
    """One frame shown at each step of the pipeline (for the methodology section)."""
    sim = ConveyorSimulator("normal", seed=5)
    for _ in range(140):
        sim.step()
    frame = sim.render_camera()
    roi = gray_world_balance(frame[:, CAMERA_X[0]:CAMERA_X[1]])
    mask, hsv, _ = segment(roi)
    dets, _ = detect(roi)
    boxed = roi.copy()
    for d in dets:
        x, y, w, h = d["bbox"]
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (255, 255, 255), 2)
    panels = [("1. Camera window", cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)),
              ("2. Saturation channel", hsv[:, :, 1]),
              ("3. Mask after morphology", mask),
              ("4. Detected items", cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB))]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(im, cmap="gray")
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_conditions_figure(path):
    fig, axes = plt.subplots(2, 3, figsize=(11, 3.6))
    for ax, cond in zip(axes.ravel(), CONDITIONS):
        sim = ConveyorSimulator(cond, seed=3)
        for _ in range(int(500 / CONDITIONS[cond]["speed"])):
            sim.step()
        ax.imshow(cv2.cvtColor(sim.render_camera(), cv2.COLOR_BGR2RGB))
        ax.set_title(COND_LABELS[cond], fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_failures_figure(failures, path):
    if not failures:
        return
    fig, axes = plt.subplots(1, len(failures), figsize=(2.8 * len(failures), 2.6))
    axes = np.atleast_1d(axes)
    for ax, (cond, (frame, (cx, cy), true, pred)) in zip(axes, failures):
        x0, y0 = int(max(cx - 60, 0)), int(max(cy - 50, 0))
        crop = frame[y0:y0 + 100, x0:x0 + 120]
        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{COND_LABELS[cond]}\ntrue={true}, pred={pred}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    t0 = time.time()
    lab_clf, n_samples = train_lab_classifier()
    print(f"Lab classifier trained on {n_samples} labelled samples")
    methods = [HSVRuleClassifier(), lab_clf]

    # every (condition, method) run is independent -> run them in parallel
    jobs = [(c, clf, args.items, True) for c in CONDITIONS for clf in methods]
    jobs += [("warm_light", clf, args.items, False) for clf in methods]   # white-balance ablation
    # brightness sweep: where does each classifier break as the light dims?
    lab_ab = LabCentroidClassifier(use_lightness=False)
    lab_ab.centroids = lab_clf.centroids
    sweep_clfs = methods + [lab_ab]
    sweep_jobs = [(clf, b, 60) for clf in sweep_clfs for b in BRIGHTNESS_LEVELS]
    with Pool() as pool:
        results = pool.map(_job, jobs)
        sweep_vals = pool.map(_sweep_job, sweep_jobs)
    sweep = {clf.name: sweep_vals[i * len(BRIGHTNESS_LEVELS):(i + 1) * len(BRIGHTNESS_LEVELS)]
             for i, clf in enumerate(sweep_clfs)}
    for name, vals in sweep.items():
        print(f"sweep {name:22s} " + "  ".join(f"{b:.2f}:{100 * v:5.1f}%" for b, v in zip(BRIGHTNESS_LEVELS, vals)))

    rows, all_true, all_pred, failures, ablation = [], {}, {}, [], []
    for (cond, clf, _, wb), r in zip(jobs, results):
        if not wb:
            continue
        rows.append({"condition": cond, "method": clf.name, **{k: v for k, v in r.items()
                     if k not in ("y_true", "y_pred", "failures")}})
        all_true.setdefault(clf.name, []).extend(r["y_true"])
        all_pred.setdefault(clf.name, []).extend(r["y_pred"])
        if clf.name.startswith("Lab") and r["failures"]:
            failures.append((cond, r["failures"][0]))
        if cond == "normal" and clf.name.startswith("Lab"):
            plot_confusion(confusion(r["y_true"], r["y_pred"]),
                           "Lab nearest-centroid - normal condition", f"{OUT}/confusion_lab_normal.png")
        print(f"{cond:11s} {clf.name:22s} cls={100 * r['cls_acc']:5.1f}%  sort={100 * r['sort_acc']:5.1f}%"
              f"  rejected={100 * r['rejected']:4.1f}%  {r['ms']:.2f} ms/frame")
    for (cond, clf, _, wb), r in zip(jobs, results):
        if cond == "warm_light":
            ablation.append({"method": clf.name, "white_balance": wb,
                             "cls_acc": r["cls_acc"], "sort_acc": r["sort_acc"]})
            print(f"warm_light  {clf.name:22s} WB={wb!s:5s} sort={100 * r['sort_acc']:5.1f}%")

    per_class = {}
    for name in all_true:
        cm = confusion(all_true[name], all_pred[name])
        p, rc, f1 = precision_recall(cm)
        per_class[name] = {c: {"precision": float(p[i]), "recall": float(rc[i]), "f1": float(f1[i])}
                           for i, c in enumerate(CLASS_NAMES)}
        tag = "lab" if "Lab" in name else "hsv"
        plot_confusion(cm, f"{name} - all conditions", f"{OUT}/confusion_{tag}_all.png")

    with open(f"{OUT}/results_by_condition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(f"{OUT}/metrics.json", "w") as f:
        json.dump({"items_per_condition": args.items, "train_samples": n_samples,
                   "by_condition": rows, "per_class_all_conditions": per_class,
                   "white_balance_ablation": ablation,
                   "brightness_sweep": {"levels": BRIGHTNESS_LEVELS, "cls_acc": sweep}}, f, indent=2)

    plot_accuracy(rows, f"{OUT}/accuracy_by_condition.png")
    plot_sweep(sweep, f"{OUT}/brightness_sweep.png")
    save_pipeline_figure(f"{OUT}/pipeline_steps.png")
    save_conditions_figure(f"{OUT}/test_conditions.png")
    save_failures_figure(failures, f"{OUT}/failure_cases.png")
    print(f"Done in {time.time() - t0:.0f} s. Results written to ./{OUT}/")


if __name__ == "__main__":
    main()

