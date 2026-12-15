"""
simulator.py - A simple 2D conveyor-belt world drawn with OpenCV.

The simulator knows the TRUE colour of every item (ground truth). The vision
system never reads that information: it only sees the rendered camera image.
"""
import cv2
import numpy as np

# Six colour classes with their base BGR values (OpenCV uses BGR order).
COLOURS = {
    "red":    (40, 40, 210),
    "orange": (30, 140, 245),
    "yellow": (40, 215, 230),
    "green":  (60, 165, 60),
    "blue":   (200, 110, 30),
    "purple": (150, 50, 130),
}
CLASS_NAMES = list(COLOURS.keys())

# Test conditions used for the live demo and for evaluation.
CONDITIONS = {
    "normal":     dict(brightness=1.00, cast=(1.0, 1.0, 1.0), noise=4,  speed=4, gap=(90, 160)),
    "low_light":  dict(brightness=0.45, cast=(1.0, 1.0, 1.0), noise=6,  speed=4, gap=(90, 160)),
    "noise":      dict(brightness=1.00, cast=(1.0, 1.0, 1.0), noise=25, speed=4, gap=(90, 160)),
    "fast_blur":  dict(brightness=1.00, cast=(1.0, 1.0, 1.0), noise=4,  speed=10, gap=(90, 160)),
    "warm_light": dict(brightness=1.00, cast=(0.80, 1.0, 1.25), noise=4, speed=4, gap=(90, 160)),
    "crowded":    dict(brightness=1.00, cast=(1.0, 1.0, 1.0), noise=4,  speed=4, gap=(36, 60)),
}

WIDTH, HEIGHT = 960, 300          # size of the camera image
BELT_TOP, BELT_BOTTOM = 70, 230   # belt occupies these rows
BELT_GREY = 115
CAMERA_X = (60, 300)              # columns seen by the vision "camera window"
DECISION_X = 180                  # an item is classified when it crosses this column
GATE_X = {name: 380 + i * 95 for i, name in enumerate(CLASS_NAMES)}  # one gate per bin
REJECT = "reject"                 # items that no gate pushed off end here


class Item:
    """One object on the belt."""
    _next_id = 0

    def __init__(self, colour, bgr, shape, size, x, y):
        self.id = Item._next_id
        Item._next_id += 1
        self.colour = colour      # ground-truth label
        self.bgr = bgr            # actual drawn colour (base colour + small jitter)
        self.shape = shape        # "circle" or "square"
        self.size = size          # radius / half side, in pixels
        self.x, self.y = float(x), float(y)
        self.bin = None           # where it ended up (filled in by the simulator)


class ConveyorSimulator:
    def __init__(self, condition="normal", seed=0):
        self.rng = np.random.default_rng(seed)
        self.set_condition(condition)
        self.items = []
        self.finished = []        # items that left the belt (sorted or rejected)
        self.frame_no = 0
        self.next_spawn = 0
        self.gate_commands = []   # list of (frame_to_fire, bin_name)
        self.open_gates = {}      # bin_name -> frames left open

    def set_condition(self, name):
        self.condition = name
        self.cfg = dict(CONDITIONS[name])

    # ---------------- world update ----------------
    def spawn_item(self):
        colour = CLASS_NAMES[self.rng.integers(len(CLASS_NAMES))]
        base = np.array(COLOURS[colour], dtype=float)
        bgr = np.clip(base + self.rng.integers(-15, 16, 3), 0, 255)
        shape = "circle" if self.rng.random() < 0.5 else "square"
        size = int(self.rng.integers(16, 24))
        y = self.rng.integers(BELT_TOP + 30, BELT_BOTTOM - 30)
        self.items.append(Item(colour, tuple(int(v) for v in bgr), shape, size, -size, y))

    def command_gate(self, bin_name, decision_frame):
        """Called by the controller: fire the gate when the item reaches it.
        Travel time = distance / belt speed (like a real belt encoder)."""
        travel = (GATE_X[bin_name] - DECISION_X) / self.cfg["speed"]
        self.gate_commands.append((decision_frame + int(round(travel)), bin_name))

    def step(self):
        """Advance the world by one frame."""
        self.frame_no += 1
        speed = self.cfg["speed"]
        if self.frame_no >= self.next_spawn:
            self.spawn_item()
            gap = self.rng.integers(*self.cfg["gap"])
            self.next_spawn = self.frame_no + int(gap / speed)

        # fire gates whose time has come (gate stays open for a short window)
        for cmd in [c for c in self.gate_commands if c[0] <= self.frame_no]:
            self.open_gates[cmd[1]] = 2
            self.gate_commands.remove(cmd)

        still_on_belt = []
        for it in self.items:
            it.x += speed
            pushed = None
            for name, gx in GATE_X.items():
                # the gate paddle is a few pixels wide, so allow a small tolerance
                if self.open_gates.get(name, 0) > 0 and abs(it.x - gx) <= speed + 6:
                    pushed = name
                    break
            if pushed:
                it.bin = pushed
                self.finished.append(it)
            elif it.x - it.size > WIDTH:
                it.bin = REJECT
                self.finished.append(it)
            else:
                still_on_belt.append(it)
        self.items = still_on_belt
        self.open_gates = {k: v - 1 for k, v in self.open_gates.items() if v > 1}

    # ---------------- rendering ----------------
    def render_clean(self):
        img = np.full((HEIGHT, WIDTH, 3), 235, np.uint8)            # floor
        cv2.rectangle(img, (0, BELT_TOP), (WIDTH, BELT_BOTTOM), (BELT_GREY,) * 3, -1)
        offset = (self.frame_no * self.cfg["speed"]) % 40           # moving belt cleats
        for x in range(-40 + offset, WIDTH, 40):
            cv2.line(img, (x, BELT_TOP), (x, BELT_BOTTOM), (BELT_GREY - 20,) * 3, 2)
        for it in self.items:
            c = (int(it.x), int(it.y))
            if it.shape == "circle":
                cv2.circle(img, c, it.size, it.bgr, -1, cv2.LINE_AA)
            else:
                cv2.rectangle(img, (c[0] - it.size, c[1] - it.size),
                              (c[0] + it.size, c[1] + it.size), it.bgr, -1)
        return img

    def render_camera(self, window=None):
        """What the camera sees: clean image + lighting, blur and sensor noise.
        If window=(x0, x1) is given, the effects are only computed inside those
        columns (much faster; the vision system only looks there anyway)."""
        full = self.render_clean()
        x0, x1 = window if window else (0, WIDTH)
        img = full[:, x0:x1].astype(np.float32)
        img *= np.array(self.cfg["cast"], np.float32) * self.cfg["brightness"]
        k = self.cfg["speed"] // 3                                   # motion blur
        if k > 1:
            kernel = np.zeros((1, 2 * k + 1), np.float32)
            kernel[0, :] = 1.0 / (2 * k + 1)
            img = cv2.filter2D(img, -1, kernel)
        img += self.rng.normal(0, self.cfg["noise"], img.shape)
        full[:, x0:x1] = np.clip(img, 0, 255).astype(np.uint8)
        return full

    def items_near(self, x, y, radius=30):
        """Ground truth lookup (used ONLY for evaluation, never by the vision code)."""
        best, best_d = None, radius
        for it in self.items:
            d = np.hypot(it.x - x, it.y - y)
            if d < best_d:
                best, best_d = it, d
        return best
