"""
Utility functions for benchmarking JAX training with and without XLA JIT.
Provides timing, memory measurement, result saving, and logging helpers.
"""

import time
import os
import json
import psutil
import numpy as np
from datetime import datetime


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, name=""):
        self.name = name
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start

    def __repr__(self):
        return f"Timer({self.name}): {self.elapsed:.4f}s"


def get_memory_usage_mb():
    """Get current process memory usage in MB."""
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    return mem_info.rss / (1024 * 1024)


def get_peak_memory_mb():
    """Get peak memory usage in MB (platform dependent)."""
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    return mem_info.peak_wset / (1024 * 1024) if hasattr(mem_info, 'peak_wset') else mem_info.rss / (1024 * 1024)


class MemoryTracker:
    """Track memory usage before and after a code block."""

    def __init__(self):
        self.before = 0.0
        self.after = 0.0
        self.peak = 0.0

    def __enter__(self):
        self.before = get_memory_usage_mb()
        return self

    def __exit__(self, *args):
        self.after = get_memory_usage_mb()
        self.peak = get_peak_memory_mb()

    @property
    def used(self):
        return self.after - self.before

    def summary(self):
        return {
            "before_mb": round(self.before, 2),
            "after_mb": round(self.after, 2),
            "peak_mb": round(self.peak, 2),
            "delta_mb": round(self.used, 2),
        }


def save_results(results: dict, filepath: str):
    """Save benchmark results to a JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Convert numpy types to native Python types for JSON serialization
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        return obj

    cleaned = json.loads(json.dumps(results, default=convert))
    with open(filepath, "w") as f:
        json.dump(cleaned, f, indent=2)
    print(f"Results saved to {filepath}")


def load_results(filepath: str) -> dict:
    """Load benchmark results from a JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


def print_header(title: str, width: int = 60):
    """Print a formatted section header."""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def print_epoch_summary(epoch: int, total_epochs: int, loss: float,
                        accuracy: float, epoch_time: float):
    """Print a formatted summary for one training epoch."""
    print(
        f"  Epoch [{epoch + 1}/{total_epochs}]  "
        f"Loss: {loss:.4f}  "
        f"Accuracy: {accuracy:.2%}  "
        f"Time: {epoch_time:.3f}s"
    )


def format_time(seconds: float) -> str:
    """Format seconds into a human-readable string."""
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    elif seconds < 60:
        return f"{seconds:.2f} s"
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"


def create_training_log():
    """Create a training log dictionary to collect metrics during training."""
    return {
        "epoch_times": [],
        "losses": [],
        "accuracies": [],
        "memory_usage": [],
        "total_time": 0.0,
        "timestamp": datetime.now().isoformat(),
    }
