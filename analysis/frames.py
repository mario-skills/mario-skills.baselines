"""Frames of the game: downscale and encode."""

import io

import numpy as np
from PIL import Image


def downscale(frame, factor):
    """Shrink an (H, W, 3) uint8 frame by an integer factor, averaging pixels."""
    if factor == 1:
        return frame
    height, width = frame.shape[:2]
    size = (max(1, width // factor), max(1, height // factor))
    return np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.BOX))


def to_png(frame):
    """PNG bytes of an (H, W, 3) uint8 frame."""
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="PNG")
    return buffer.getvalue()


def encode(frames, factor):
    """The list of frames as PNG bytes, each downscaled by `factor`."""
    return [to_png(downscale(frame, factor)) for frame in frames]
