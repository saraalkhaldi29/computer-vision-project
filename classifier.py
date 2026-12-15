"""
classifier.py - Two simple colour classifiers.

1) HSVRuleClassifier  : hand-set hue ranges (the baseline).
2) LabCentroidClassifier : learns the mean Lab colour of each class from
   labelled samples and picks the nearest one (Euclidean distance = Delta E 1976).
"""
import json
import numpy as np

# OpenCV hue is 0..179 (degrees / 2). Ranges are [low, high).
HUE_RANGES = [
    ("red", 0, 8), ("orange", 8, 20), ("yellow", 20, 38), ("green", 38, 85),
    ("blue", 85, 130), ("purple", 130, 165), ("red", 165, 180),
]


class HSVRuleClassifier:
    name = "HSV rules"

    def predict(self, det):
        h = det["mean_hsv"][0]
        for label, lo, hi in HUE_RANGES:
            if lo <= h < hi:
                return label
        return "red"


class LabCentroidClassifier:
    name = "Lab nearest-centroid"

    def __init__(self, use_lightness=True):
        # use_lightness=False compares only the colour axes (a, b) and ignores L.
        # This is used in the brightness experiment of evaluate.py.
        self.use_lightness = use_lightness
        self.centroids = {}
        if not use_lightness:
            self.name = "Lab (a, b only)"

    def fit(self, samples):
        """samples: list of (lab_vector, label)."""
        by_class = {}
        for lab, label in samples:
            by_class.setdefault(label, []).append(lab)
        self.centroids = {k: np.mean(v, axis=0) for k, v in by_class.items()}
        return self

    def predict(self, det):
        lab = np.array(det["mean_lab"])
        first = 0 if self.use_lightness else 1      # skip L when use_lightness is False
        return min(self.centroids,
                   key=lambda k: np.linalg.norm(lab[first:] - self.centroids[k][first:]))

    def save(self, path):
        with open(path, "w") as f:
            json.dump({k: list(map(float, v)) for k, v in self.centroids.items()}, f, indent=2)

    def load(self, path):
        with open(path) as f:
            self.centroids = {k: np.array(v) for k, v in json.load(f).items()}
        return self
