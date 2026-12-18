"""One still picture from a recording: the last frame, so the scene is shown after it has settled.

    frame.py <video.mp4> <out.jpg> [--width 1280]
"""
import argparse

import imageio.v3 as iio
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("out")
ap.add_argument("--width", type=int, default=1280)
a = ap.parse_args()
frames = iio.imread(a.video)
img = Image.fromarray(frames[-1])
img = img.resize((a.width, int(img.height * a.width / img.width)), Image.LANCZOS)
img.save(a.out, quality=85)
print(a.out)
