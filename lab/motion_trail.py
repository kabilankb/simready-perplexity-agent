"""Turn a policy recording into ONE picture a vision model can read: a motion trail.

N moments, evenly spaced in time, are overlaid on the static background. A robot that
walked shows up as a row of copies along its path; a robot that stood still shows up
once. Stacked frames were tried first and the local model misread them; the trail is
the form it reads reliably.

    motion_trail.py <video.mp4> <out.jpg> [--frames 6]

Prints JSON: the frames used and, per frame, the share of the picture that differs
from the background (near zero once a robot stops moving).
Run with the Isaac Lab python (imageio, numpy and Pillow are already installed there).
"""
import argparse
import json

import imageio.v3 as iio
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--top", type=float, default=-1, help="manual crop: fraction of height cut from the top (default: automatic)")
    ap.add_argument("--bottom", type=float, default=-1, help="manual crop: keep down to this fraction of height")
    ap.add_argument("--width", type=int, default=1280)
    a = ap.parse_args()

    frames = iio.imread(a.video)                       # (T, H, W, 3)
    total, h, w = frames.shape[:3]
    background = np.median(frames[::max(1, total // 40)], axis=0).astype(np.uint8)
    n = max(2, min(a.frames, total))
    picks = [round(i * (total - 1) / (n - 1)) for i in range(n)]

    trail = background.copy()
    bg16 = background.astype(np.int16)
    bg_marker = ((bg16[..., 1] - np.maximum(bg16[..., 0], bg16[..., 2])) > 70) | ((bg16[..., 2] - np.maximum(bg16[..., 0], bg16[..., 1])) > 70)
    moving = []
    seen = np.zeros((h, w), dtype=bool)
    for k in picks:
        f = frames[k].astype(np.int16)
        diff = np.abs(f - background.astype(np.int16)).sum(axis=2)
        # Isaac Lab draws pure green / blue velocity arrows above each robot. They jitter
        # even when the robot stands still, so they are left out of the picture and the count.
        r, g, b = f[..., 0], f[..., 1], f[..., 2]
        marker = ((g - np.maximum(r, b)) > 70) | ((b - np.maximum(r, g)) > 70)
        mask = (diff > 60) & ~marker
        moving.append(round(100 * float(mask.mean()), 2))
        trail[mask] = frames[k][mask]
        seen |= mask

    # Crop to where anything moved (any robot, any camera), with a margin. Rows only:
    # the full width keeps the left / centre / right layout the skill refers to.
    rows = np.where(seen.mean(axis=1) > 0.002)[0]
    if a.top >= 0 and a.bottom > a.top:                 # explicit crop wins
        y0, y1 = int(h * a.top), int(h * a.bottom)
    elif len(rows):
        pad = int(0.06 * h)
        y0, y1 = max(0, rows[0] - pad), min(h, rows[-1] + pad)
        if y1 - y0 < 0.25 * h:                          # keep a readable strip
            mid = (y0 + y1) // 2
            y0, y1 = max(0, mid - int(0.125 * h)), min(h, mid + int(0.125 * h))
    else:
        y0, y1 = 0, h
    trail = trail[y0:y1]

    img = Image.fromarray(trail)
    img = img.resize((a.width, int(img.height * a.width / img.width)), Image.LANCZOS)
    img.save(a.out, quality=85)
    late = moving[len(moving) // 2:]
    print(json.dumps({"out": a.out, "moments": n, "of_frames": total, "size": list(img.size),
                      "moving_percent": moving,
                      "moving_percent_late": round(sum(late) / len(late), 2)}))


if __name__ == "__main__":
    main()
