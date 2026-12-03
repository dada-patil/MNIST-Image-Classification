"""Shared MNIST image preprocessing used by the notebook and Streamlit app."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps


def _to_grayscale_array(image):
    """Convert a PIL image or 2-D array to an 8-bit grayscale array."""
    if isinstance(image, Image.Image):
        return np.asarray(ImageOps.grayscale(image), dtype=np.uint8)
    array = np.asarray(image)
    if array.ndim == 3:
        # Accept RGB/RGBA arrays as well as grayscale arrays.
        array = np.asarray(ImageOps.grayscale(Image.fromarray(array)))
    if array.ndim != 2:
        raise ValueError("Expected a grayscale image or RGB/RGBA image.")
    if np.issubdtype(array.dtype, np.floating):
        if array.size and array.max() <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    else:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


def normalize_mnist_polarity(gray):
    """Return black-background/light-stroke pixels like MNIST.

    Compare the median border brightness with the image median. A bright border
    suggests a light page with dark writing, so invert it.
    """
    gray = np.asarray(gray, dtype=np.uint8)
    border = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
    if float(np.median(border)) > float(np.median(gray)):
        return 255 - gray
    return gray


def preprocess_image(image):
    """Preprocess one uploaded image into a (1, 784) float32 model input."""
    gray = _to_grayscale_array(image)
    mnist_polarity = normalize_mnist_polarity(gray)
    resized = Image.fromarray(mnist_polarity).resize((28, 28), Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    return pixels.reshape(1, 784), pixels


def preprocess_mnist_batch(images):
    """Scale and flatten MNIST image batches: (n,28,28) -> (n,784)."""
    images = np.asarray(images)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError("MNIST batch must have shape (n, 28, 28).")
    return images.astype(np.float32).reshape(len(images), 784) / 255.0
