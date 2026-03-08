"""
MNIST data loader for JAX training.
Downloads, preprocesses and batches MNIST for use with JAX arrays.
"""

import os
import gzip
import struct
import urllib.request
import numpy as np
import jax.numpy as jnp

try:
    import tensorflow_datasets as tfds
    HAS_TFDS = True
except ImportError:
    HAS_TFDS = False

# ─────────────────────────────────────────────────
#  Primary: Pure NumPy loader (no TensorFlow needed)
# ─────────────────────────────────────────────────

_MNIST_MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
_MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images":  "t10k-images-idx3-ubyte.gz",
    "test_labels":  "t10k-labels-idx1-ubyte.gz",
}
_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".mnist_cache")


def _download(filename: str) -> str:
    """Download a single MNIST gz file and return its local path."""
    os.makedirs(_CACHE_DIR, exist_ok=True)
    local_path = os.path.join(_CACHE_DIR, filename)
    if not os.path.exists(local_path):
        url = _MNIST_MIRROR + filename
        print(f"  Downloading {filename} ...", end=" ", flush=True)
        urllib.request.urlretrieve(url, local_path)
        print("done")
    return local_path


def _parse_images(filename: str) -> np.ndarray:
    path = _download(filename)
    with gzip.open(path, "rb") as f:
        _, n, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows, cols)


def _parse_labels(filename: str) -> np.ndarray:
    path = _download(filename)
    with gzip.open(path, "rb") as f:
        _, n = struct.unpack(">II", f.read(8))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data


def _load_mnist_numpy():
    """Load MNIST via direct download + pure NumPy parsing (no TF required)."""
    train_images = _parse_images(_MNIST_FILES["train_images"]).astype(np.float32) / 255.0
    train_labels = _parse_labels(_MNIST_FILES["train_labels"]).astype(np.int32)
    test_images  = _parse_images(_MNIST_FILES["test_images"]).astype(np.float32) / 255.0
    test_labels  = _parse_labels(_MNIST_FILES["test_labels"]).astype(np.int32)

    # Add channel dimension: (N, 28, 28) -> (N, 28, 28, 1)
    train_images = train_images[..., np.newaxis]
    test_images  = test_images[..., np.newaxis]

    return train_images, train_labels, test_images, test_labels


def _load_mnist_tfds():
    """Load MNIST using TensorFlow Datasets."""
    ds_builder = tfds.builder("mnist")
    ds_builder.download_and_prepare()

    train_ds = tfds.as_numpy(ds_builder.as_dataset(split="train", batch_size=-1))
    test_ds = tfds.as_numpy(ds_builder.as_dataset(split="test", batch_size=-1))

    train_images = train_ds["image"].astype(np.float32) / 255.0
    train_labels = train_ds["label"].astype(np.int32)
    test_images = test_ds["image"].astype(np.float32) / 255.0
    test_labels = test_ds["label"].astype(np.int32)

    return train_images, train_labels, test_images, test_labels

# fallback method if tfds is not available
def _load_mnist_keras():
    """Load MNIST using Keras built-in datasets (fallback)."""
    try:
        import keras
        from keras.datasets import mnist as keras_mnist
    except ImportError:
        from tensorflow.keras.datasets import mnist as keras_mnist

    (train_images, train_labels), (test_images, test_labels) = keras_mnist.load_data()

    train_images = train_images.astype(np.float32) / 255.0
    train_labels = train_labels.astype(np.int32)
    test_images = test_images.astype(np.float32) / 255.0
    test_labels = test_labels.astype(np.int32)

    # Add channel dimension: (N, 28, 28) -> (N, 28, 28, 1)
    # tfds already have this , but keras does not so i added it here
    train_images = train_images[..., np.newaxis]
    test_images = test_images[..., np.newaxis]

    return train_images, train_labels, test_images, test_labels


def load_mnist():
    """
    Load and preprocess the MNIST dataset.

    Returns:
        tuple: (train_images, train_labels, test_images, test_labels)
            - images: float32 arrays of shape (N, 28, 28, 1), normalized to [0, 1]
            - labels: int32 arrays of shape (N,)
    """
    print("Loading MNIST dataset...")

    # 1. Pure NumPy (no TensorFlow needed) — primary method
    try:
        data = _load_mnist_numpy()
        print("  Loaded via direct download (numpy)")
        return data
    except Exception as e:
        print(f"  numpy loader failed: {e}, trying tensorflow-datasets...")

    # 2. TensorFlow Datasets — requires TF installed
    if HAS_TFDS:
        try:
            data = _load_mnist_tfds()
            print("  Loaded via tensorflow-datasets")
            return data
        except Exception as e:
            print(f"  tensorflow-datasets failed: {e}, trying Keras fallback...")

    # 3. Keras fallback
    try:
        data = _load_mnist_keras()
        print("  Loaded via Keras")
        return data
    except Exception as e:
        raise RuntimeError(
            "Could not load MNIST via any method.\n"
            "Make sure you have internet access for the first run.\n"
            f"Last error: {e}"
        )


def one_hot(labels, num_classes=10):
    """Convert integer labels to one-hot encoded vectors."""
    return jnp.eye(num_classes)[labels]


def create_batches(images, labels, batch_size=128, shuffle=True, rng_key=None):
    """
    Split data into mini-batches.

    Args:
        images: Array of shape (N, 28, 28, 1)
        labels: Array of shape (N,)
        batch_size: Number of samples per batch
        shuffle: Whether to shuffle before batching
        rng_key: JAX PRNG key for shuffling (uses numpy if None)

    Returns:
        List of (batch_images, batch_labels) tuples
    """
    num_samples = images.shape[0]

    if shuffle:
        if rng_key is not None:
            import jax.random as jrandom
            perm = jrandom.permutation(rng_key, num_samples)
        else:
            perm = np.random.permutation(num_samples)
        images = images[perm]
        labels = labels[perm]

    batches = []
    for i in range(0, num_samples, batch_size):
        batch_imgs = images[i : i + batch_size]
        batch_lbls = labels[i : i + batch_size]
        batches.append((jnp.array(batch_imgs), jnp.array(batch_lbls)))

    return batches


def get_dataset_info():
    """Return a summary of the MNIST dataset."""
    return {
        "name": "MNIST",
        "num_classes": 10,
        "image_shape": (28, 28, 1),
        "train_samples": 60_000,
        "test_samples": 10_000,
        "description": "Handwritten digit classification (0-9)",
    }


if __name__ == "__main__":
    train_imgs, train_lbls, test_imgs, test_lbls = load_mnist()
    print(f"\nDataset loaded successfully:")
    print(f"  Train: images {train_imgs.shape}, labels {train_lbls.shape}")
    print(f"  Test:  images {test_imgs.shape}, labels {test_lbls.shape}")
    print(f"  Image range: [{train_imgs.min():.1f}, {train_imgs.max():.1f}]")
    print(f"  Label range: [{train_lbls.min()}, {train_lbls.max()}]")
