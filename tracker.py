"""
tracker.py - Simple centroid tracker.

Each new detection is matched to the closest existing track (within MAX_DIST).
Unmatched detections start new tracks; tracks not seen for a few frames are dropped.
A track collects one colour vote per frame; when it crosses the decision line the
majority vote becomes its final label (this smooths out noisy frames).
"""
from collections import Counter
import numpy as np


class Track:
    def __init__(self, tid, centroid):
        self.id = tid
        self.centroid = centroid
        self.prev_x = centroid[0]
        self.votes = Counter()
        self.missed = 0
        self.decided = None      # final label once the decision line is crossed


class CentroidTracker:
    def __init__(self, max_dist=45, max_missed=3):
        self.max_dist = max_dist
        self.max_missed = max_missed
        self.tracks = []
        self._next = 0

    def update(self, detections, labels):
        """detections: list of dicts from vision.detect; labels: predicted label per detection."""
        unmatched = list(range(len(detections)))
        for tr in self.tracks:
            tr.missed += 1
        # greedy matching: closest pairs first
        pairs = []
        for ti, tr in enumerate(self.tracks):
            for di in unmatched:
                d = np.hypot(tr.centroid[0] - detections[di]["centroid"][0],
                             tr.centroid[1] - detections[di]["centroid"][1])
                if d < self.max_dist:
                    pairs.append((d, ti, di))
        used_t, used_d = set(), set()
        for d, ti, di in sorted(pairs):
            if ti in used_t or di in used_d:
                continue
            tr = self.tracks[ti]
            tr.prev_x = tr.centroid[0]
            tr.centroid = detections[di]["centroid"]
            tr.votes[labels[di]] += 1
            tr.missed = 0
            used_t.add(ti)
            used_d.add(di)
        for di in unmatched:
            if di not in used_d:
                tr = Track(self._next, detections[di]["centroid"])
                tr.votes[labels[di]] += 1
                tr.missed = 0
                self._next += 1
                self.tracks.append(tr)
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return self.tracks

    def crossed(self, line_x):
        """Tracks that crossed the decision line in this frame and have no label yet."""
        out = []
        for t in self.tracks:
            if t.decided is None and t.missed == 0 and t.prev_x < line_x <= t.centroid[0]:
                t.decided = t.votes.most_common(1)[0][0]
                out.append(t)
        return out
