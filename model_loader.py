"""Load the saved classifier or train it from the official MNIST archive."""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier

from preprocessing import preprocess_mnist_batch

DATASET_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DATASET_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def _load_mnist_dataset(cache_dir: Path):
    """Download and verify the same MNIST archive used by Keras."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = cache_dir / "mnist.npz"
    if not dataset_path.exists() or _sha256(dataset_path) != DATASET_SHA256:
        temporary_path = dataset_path.with_suffix(".download")
        try:
            with urlopen(DATASET_URL, timeout=60) as response, temporary_path.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if _sha256(temporary_path) != DATASET_SHA256:
                raise ValueError("Downloaded MNIST archive failed its checksum check.")
            os.replace(temporary_path, dataset_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    with np.load(dataset_path, allow_pickle=False) as dataset:
        return dataset["x_train"], dataset["y_train"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_or_train_model(model_path: Path):
    """Use a local trained model when present, otherwise train on first launch."""
    if model_path.exists():
        return joblib.load(model_path)

    cache_dir = Path(tempfile.gettempdir()) / "mnist-digit-classifier"
    images, labels = _load_mnist_dataset(cache_dir)
    features = preprocess_mnist_batch(images)
    model = SGDClassifier(loss="log_loss", random_state=42, max_iter=20, tol=None)
    model.fit(features, labels)
    return model
