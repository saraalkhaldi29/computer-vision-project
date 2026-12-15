"""
vision.py - Classic image-processing pipeline that finds coloured items.

Steps: (optional white balance) -> Gaussian blur -> HSV -> saturation/value
threshold -> morphological opening + closing -> contours -> features.
"""
import cv2
import numpy as np

S_MIN = 90      # belt is grey => low saturation; items are strongly coloured
V_MIN = 35      # ignore very dark pixels (shadows, cleats)
MIN_AREA = 300  # smaller blobs are noise
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def gray_world_balance(img):
    """Grey-world white balance: scale each channel so their means are equal.
    Removes a colour cast (e.g. warm lighting) because most of the scene is the grey belt."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    f *= means.mean() / np.maximum(means, 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def segment(img_bgr):
    """Return the binary mask of item pixels and the HSV image."""
    blur = cv2.GaussianBlur(img_bgr, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    mask = ((s > S_MIN) & (v > V_MIN)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)   # remove speckles
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)  # fill small holes
    return mask, hsv, blur


def detect(img_bgr, white_balance=True):
    """Find items. Returns a list of dicts with centroid, bbox, area and mean colours."""
    if white_balance:
        img_bgr = gray_world_balance(img_bgr)
    mask, hsv, blur = segment(img_bgr)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA:
            continue
        m = cv2.moments(cnt)
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        # inner mask: erode so edge pixels (mixed with belt colour) are ignored
        obj = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(obj, [cnt], -1, 255, -1)
        inner = cv2.erode(obj, KERNEL, iterations=2)
        if cv2.countNonZero(inner) < 20:
            inner = obj
        detections.append({
            "centroid": (cx, cy),
            "bbox": cv2.boundingRect(cnt),
            "area": area,
            "mean_hsv": hue_aware_mean(hsv, inner),
            "mean_lab": cv2.mean(lab, mask=inner)[:3],
        })
    return detections, mask


def hue_aware_mean(hsv, mask):
    """Hue is an angle (red is at both 0 and 180), so average it as a circular value."""
    h = hsv[:, :, 0][mask > 0].astype(np.float32) * 2 * np.pi / 180.0
    mean_h = (np.degrees(np.arctan2(np.sin(h).mean(), np.cos(h).mean())) % 360) / 2.0
    s = hsv[:, :, 1][mask > 0].mean()
    v = hsv[:, :, 2][mask > 0].mean()
    return (float(mean_h), float(s), float(v))
