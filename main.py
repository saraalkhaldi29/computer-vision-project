"""
main.py - Live demo of the colour-sorting system.

Usage:
  python main.py                       # live simulator (random seed)
  python main.py --seed 7 --method hsv # choose seed / classifier (lab or hsv)
  python main.py --image photo.jpg     # classify coloured objects in any image

Keys in the live demo:
  1..6  switch condition (normal, low light, noise, fast+blur, warm light, crowded)
  W     toggle white balance on/off      M  switch classifier (Lab <-> HSV)
  S     save a screenshot of both windows into ./screenshots
  SPACE pause                            Q / ESC  quit
"""
import argparse
import os
import time

import cv2
import numpy as np

import simulator as sim_mod
from simulator import ConveyorSimulator, CAMERA_X, DECISION_X, GATE_X, CLASS_NAMES, REJECT
from vision import detect
from classifier import HSVRuleClassifier, LabCentroidClassifier
from tracker import CentroidTracker

HERE = os.path.dirname(os.path.abspath(__file__))
CENTROIDS_FILE = os.path.join(HERE, "lab_centroids.json")
SHOTS_DIR = os.path.join(HERE, "screenshots")
DRAW = {k: v for k, v in sim_mod.COLOURS.items()}


class SortingController:
    """Connects camera -> vision -> classifier -> tracker -> gates."""

    def __init__(self, sim, classifier, white_balance=True):
        self.sim = sim
        self.clf = classifier
        self.white_balance = white_balance
        self.tracker = CentroidTracker()
        self.last_ms = 0.0

    def process(self, frame):
        x0, x1 = CAMERA_X
        roi = frame[:, x0:x1]
        t0 = time.perf_counter()
        dets, mask = detect(roi, self.white_balance)
        for d in dets:                              # ROI -> full-frame coordinates
            cx, cy = d["centroid"]
            d["centroid"] = (cx + x0, cy)
        labels = [self.clf.predict(d) for d in dets]
        self.tracker.update(dets, labels)
        decisions = self.tracker.crossed(DECISION_X)
        for tr in decisions:
            self.sim.command_gate(tr.decided, self.sim.frame_no)
        self.last_ms = (time.perf_counter() - t0) * 1000
        return dets, labels, decisions, mask


def train_lab_classifier(n_frames=1500, seed=100):
    """Collect labelled Lab samples from the simulator (normal condition) and fit centroids."""
    sim = ConveyorSimulator("normal", seed=seed)
    samples = []
    for _ in range(n_frames):
        sim.step()
        frame = sim.render_camera(CAMERA_X)
        dets, _ = detect(frame[:, CAMERA_X[0]:CAMERA_X[1]])
        for d in dets:
            cx, cy = d["centroid"]
            it = sim.items_near(cx + CAMERA_X[0], cy, radius=12)
            if it is not None:
                samples.append((d["mean_lab"], it.colour))
    clf = LabCentroidClassifier().fit(samples)
    clf.save(CENTROIDS_FILE)
    return clf, len(samples)


def load_lab_classifier():
    if os.path.exists(CENTROIDS_FILE):
        return LabCentroidClassifier().load(CENTROIDS_FILE)
    print("Training Lab classifier (first run only)...")
    return train_lab_classifier()[0]


def draw_overlay(frame, ctrl, dets, labels, stats):
    out = frame.copy()
    x0, x1 = CAMERA_X
    cv2.rectangle(out, (x0, 60), (x1, 240), (255, 255, 255), 2)
    cv2.putText(out, "camera", (x0 + 4, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
    cv2.line(out, (DECISION_X, 60), (DECISION_X, 240), (0, 0, 255), 1)
    for name, gx in GATE_X.items():
        open_ = ctrl.sim.open_gates.get(name, 0) > 0
        cv2.rectangle(out, (gx - 30, 240), (gx + 30, 290), DRAW[name], -1 if open_ else 2)
        cv2.putText(out, f"{name}:{stats['bins'][name]}", (gx - 34, 285 - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1)
    for d, lab in zip(dets, labels):
        x, y, w, h = d["bbox"]
        cv2.rectangle(out, (x + x0, y), (x + x0 + w, y + h), (255, 255, 255), 1)
        cv2.putText(out, lab, (x + x0, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    total = max(stats["correct"] + stats["wrong"], 1)
    info = (f"cond={ctrl.sim.condition}  method={ctrl.clf.name}  WB={'on' if ctrl.white_balance else 'off'}"
            f"  correct={stats['correct']} wrong={stats['wrong']} acc={100 * stats['correct'] / total:.1f}%"
            f"  {ctrl.last_ms:.1f} ms/frame")
    cv2.putText(out, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return out


def run_live(seed, method):
    sim = ConveyorSimulator("normal", seed=seed)
    lab_clf, hsv_clf = load_lab_classifier(), HSVRuleClassifier()
    ctrl = SortingController(sim, lab_clf if method == "lab" else hsv_clf)
    stats = {"correct": 0, "wrong": 0, "bins": {n: 0 for n in CLASS_NAMES + [REJECT]}}
    conds = list(sim_mod.CONDITIONS)
    paused = False
    view, mask = None, None
    while True:
        if not paused:
            sim.step()
            for it in sim.finished:
                stats["bins"][it.bin] += 1
                stats["correct" if it.bin == it.colour else "wrong"] += 1
            sim.finished.clear()
            frame = sim.render_camera()
            dets, labels, _, mask = ctrl.process(frame)
            view = draw_overlay(frame, ctrl, dets, labels, stats)
            cv2.imshow("Colour sorter", view)
            cv2.imshow("Segmentation mask (camera window)", mask)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        if ord("1") <= key <= ord(str(len(conds))):
            sim.set_condition(conds[key - ord("1")])
        if key == ord("w"):
            ctrl.white_balance = not ctrl.white_balance
        if key == ord("m"):
            ctrl.clf = hsv_clf if ctrl.clf is lab_clf else lab_clf
        if key == ord("s") and view is not None:
            save_screenshot(view, mask, ctrl)
    cv2.destroyAllWindows()


def save_screenshot(view, mask, ctrl):
    """Save the belt view with the mask placed next to its camera window, as one PNG."""
    os.makedirs(SHOTS_DIR, exist_ok=True)
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    pad = np.full((view.shape[0], 20, 3), 255, np.uint8)
    combined = np.hstack([view, pad, mask_bgr])
    method = "lab" if "Lab" in ctrl.clf.name else "hsv"
    wb = "wb-on" if ctrl.white_balance else "wb-off"
    name = f"live_{ctrl.sim.condition}_{method}_{wb}_{time.strftime('%H%M%S')}.png"
    cv2.imwrite(os.path.join(SHOTS_DIR, name), combined)
    print("saved screenshots/" + name)


def run_image(path, method):
    """Classify coloured objects in a new image (e.g. a photo of sweets or blocks)."""
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Cannot read image: {path}")
    scale = 900 / max(img.shape[:2])          # phone photos are huge: resize to ~900 px
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    clf = load_lab_classifier() if method == "lab" else HSVRuleClassifier()
    dets, mask = detect(img, white_balance=True)
    for d in dets:
        x, y, w, h = d["bbox"]
        lab = clf.predict(d)
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), 2)
        cv2.putText(img, lab, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    print(f"{len(dets)} objects found")
    os.makedirs(SHOTS_DIR, exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(SHOTS_DIR, f"image_{base}_{method}.png")
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(out, np.hstack([img, np.full((img.shape[0], 20, 3), 255, np.uint8), mask_bgr]))
    print("saved " + os.path.relpath(out, HERE))
    cv2.imshow("Result", img)
    cv2.imshow("Mask", mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Colour-based sorting system simulator")
    ap.add_argument("--seed", type=int, default=int(time.time()) % 10000)
    ap.add_argument("--method", choices=["lab", "hsv"], default="lab")
    ap.add_argument("--image", help="classify the objects in this image instead of running the simulator")
    args = ap.parse_args()
    if args.image:
        run_image(args.image, args.method)
    else:
        print(f"seed = {args.seed}")
        run_live(args.seed, args.method)