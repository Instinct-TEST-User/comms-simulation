"""Render the full image run and save every stage's output as a PNG."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from infotheory.frame import DEFAULT_MAX_IMAGE_PIXELS
from infotheory.pipeline import transmit_image

SOURCE = Path("/tmp/photo_new.jpg")
OUT = Path("/downloads")
MAX_PIXELS = DEFAULT_MAX_IMAGE_PIXELS


def load(path):
    with Image.open(path) as image:
        oriented = ImageOps.exif_transpose(image).convert("RGB")
    if oriented.width * oriented.height > MAX_PIXELS:
        scale = (MAX_PIXELS / (oriented.width * oriented.height)) ** 0.5
        size = (max(1, round(oriented.width * scale)), max(1, round(oriented.height * scale)))
        while size[0] * size[1] > MAX_PIXELS:
            size = (max(1, size[0] - 1), max(1, size[1] - 1))
        print(f"downscaled {oriented.width}x{oriented.height} -> {size[0]}x{size[1]}")
        oriented = oriented.resize(size, Image.LANCZOS)
    return np.array(oriented)


def save(array, name):
    path = OUT / name
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(path)
    print("wrote", path, array.shape if hasattr(array, "shape") else "")


def main():
    rgb = load(SOURCE)
    result = transmit_image(rgb, 50, eb_n0_db=10.0, seed=1, use_frame=False)
    quality = result.image_quality
    save(rgb, "output_original.png")
    save(result.direct.reception.output, "output_direct.png")
    save(result.coded.reception.output, "output_corrected.png")
    print("channel errors:", result.direct.channel.error_count)
    print("data errors before:", result.correction.data_errors_before)
    print("data errors after direct:", result.direct.frame_bit_errors)
    print("data errors after hamming:", result.coded.frame_bit_errors)
    print("status:", result.correction.status)
    print("PSNR original vs corrected: %.2f dB" % quality.original_vs_corrected[1])
    print("PSNR original vs direct: %.2f dB" % quality.original_vs_direct[1])
    print("PSNR clean vs corrected: %.2f dB" % quality.clean_vs_corrected[1])


if __name__ == "__main__":
    main()
