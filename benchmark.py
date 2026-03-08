"""
Benchmark script: runs training with and without XLA JIT,
collects metrics, generates comparison plots and saves results.
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
from tabulate import tabulate

from train_no_jit import train_no_jit
from train_with_jit import train_with_jit
from utils import print_header, format_time, save_results


# ─────────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────────

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
NUM_EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 0.01
SEED = 42

# Plot styling
plt.style.use("seaborn-v0_8-darkgrid")
COLORS = {"no_jit": "#e74c3c", "with_jit": "#2ecc71"}
LABELS = {"no_jit": "Without XLA JIT", "with_jit": "With XLA JIT"}


# ─────────────────────────────────────────────────
#  Visualization Helpers
# ─────────────────────────────────────────────────

def plot_training_time_comparison(no_jit_log, jit_log, save_path):
    """Bar chart: per-epoch time + total training time comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Per-epoch time ───────────────────────────
    epochs = list(range(1, NUM_EPOCHS + 1))
    ax = axes[0]
    x = np.arange(len(epochs))
    width = 0.35

    bars1 = ax.bar(x - width / 2, no_jit_log["epoch_times"], width,
                   label=LABELS["no_jit"], color=COLORS["no_jit"], alpha=0.85)
    bars2 = ax.bar(x + width / 2, jit_log["epoch_times"], width,
                   label=LABELS["with_jit"], color=COLORS["with_jit"], alpha=0.85)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Time (seconds)", fontsize=12)
    ax.set_title("Time per Epoch", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(epochs)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    # ── Total training time ──────────────────────
    ax2 = axes[1]
    modes = [LABELS["no_jit"], LABELS["with_jit"]]
    times = [no_jit_log["total_time"], jit_log["total_time"]]
    colors = [COLORS["no_jit"], COLORS["with_jit"]]

    bars = ax2.bar(modes, times, color=colors, alpha=0.85, width=0.5)
    for bar, t in zip(bars, times):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 format_time(t), ha="center", va="bottom", fontsize=12, fontweight="bold")

    ax2.set_ylabel("Time (seconds)", fontsize=12)
    ax2.set_title("Total Training Time", fontsize=14, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    # Speedup annotation
    speedup = no_jit_log["total_time"] / jit_log["total_time"] if jit_log["total_time"] > 0 else 0
    ax2.text(0.5, 0.92, f"Speedup: {speedup:.2f}×",
             transform=ax2.transAxes, ha="center", fontsize=13,
             fontweight="bold", color="#2c3e50",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0f0f0", edgecolor="#bbb"))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_loss_curves(no_jit_log, jit_log, save_path):
    """Plot training loss curves for both modes."""
    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = list(range(1, NUM_EPOCHS + 1))

    ax.plot(epochs, no_jit_log["losses"], "o-",
            color=COLORS["no_jit"], label=LABELS["no_jit"],
            linewidth=2, markersize=6)
    ax.plot(epochs, jit_log["losses"], "s-",
            color=COLORS["with_jit"], label=LABELS["with_jit"],
            linewidth=2, markersize=6)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("Training Loss Curve", fontsize=14, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_accuracy_curves(no_jit_log, jit_log, save_path):
    """Plot test accuracy curves for both modes."""
    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = list(range(1, NUM_EPOCHS + 1))

    ax.plot(epochs, [a * 100 for a in no_jit_log["accuracies"]], "o-",
            color=COLORS["no_jit"], label=LABELS["no_jit"],
            linewidth=2, markersize=6)
    ax.plot(epochs, [a * 100 for a in jit_log["accuracies"]], "s-",
            color=COLORS["with_jit"], label=LABELS["with_jit"],
            linewidth=2, markersize=6)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Test Accuracy Curve", fontsize=14, fontweight="bold")
    ax.legend(fontsize=12, loc="lower right")
    ax.set_ylim([50, 100])
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ─────────────────────────────────────────────────
#  Summary Table
# ─────────────────────────────────────────────────

def print_benchmark_summary(no_jit_log, jit_log):
    """Print a formatted comparison table."""
    speedup = no_jit_log["total_time"] / jit_log["total_time"] if jit_log["total_time"] > 0 else 0

    avg_epoch_no_jit = np.mean(no_jit_log["epoch_times"])
    avg_epoch_jit = np.mean(jit_log["epoch_times"])

    table = [
        ["Total Training Time",
         format_time(no_jit_log["total_time"]),
         format_time(jit_log["total_time"]),
         f"{speedup:.2f}×"],
        ["Avg. Time per Epoch",
         format_time(avg_epoch_no_jit),
         format_time(avg_epoch_jit),
         f"{avg_epoch_no_jit / avg_epoch_jit:.2f}×" if avg_epoch_jit > 0 else "N/A"],
        ["Final Loss",
         f"{no_jit_log['losses'][-1]:.4f}",
         f"{jit_log['losses'][-1]:.4f}",
         "—"],
        ["Final Test Accuracy",
         f"{no_jit_log['accuracies'][-1]:.2%}",
         f"{jit_log['accuracies'][-1]:.2%}",
         "—"],
        ["Peak Memory (MB)",
         f"{no_jit_log['memory']['peak_mb']:.1f}",
         f"{jit_log['memory']['peak_mb']:.1f}",
         "—"],
        ["Memory Delta (MB)",
         f"{no_jit_log['memory']['delta_mb']:.1f}",
         f"{jit_log['memory']['delta_mb']:.1f}",
         "—"],
    ]

    if "jit_warmup_time" in jit_log:
        table.append([
            "JIT Warm-up Time", "—",
            format_time(jit_log["jit_warmup_time"]), "—"
        ])

    print_header("BENCHMARK RESULTS")
    print(tabulate(
        table,
        headers=["Metric", "Without JIT", "With JIT", "Speedup"],
        tablefmt="fancy_grid",
        stralign="center",
    ))


# ─────────────────────────────────────────────────
#  Main Benchmark Runner
# ─────────────────────────────────────────────────

def run_benchmark():
    """Run the full benchmark: train both modes, visualize, and report."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print_header("JAX / XLA Training Speed Benchmark")
    print(f"  Dataset:       MNIST (60k train / 10k test)")
    print(f"  Model:         MLP (784 → 512 → 256 → 10)")
    print(f"  Epochs:        {NUM_EPOCHS}")
    print(f"  Batch size:    {BATCH_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Seed:          {SEED}")

    # ── Train WITHOUT JIT ─────────────────────────
    no_jit_log = train_no_jit(
        num_epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        seed=SEED,
    )

    # ── Train WITH JIT ────────────────────────────
    jit_log = train_with_jit(
        num_epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        seed=SEED,
    )

    # ── Save Raw Results ──────────────────────────
    save_results(no_jit_log, os.path.join(RESULTS_DIR, "no_jit_results.json"))
    save_results(jit_log, os.path.join(RESULTS_DIR, "jit_results.json"))
    save_results(
        {"no_jit": no_jit_log, "with_jit": jit_log},
        os.path.join(RESULTS_DIR, "benchmark_results.json"),
    )

    # ── Generate Visualizations ───────────────────
    print_header("Generating Visualizations")
    plot_training_time_comparison(
        no_jit_log, jit_log,
        os.path.join(RESULTS_DIR, "training_time.png"),
    )
    plot_loss_curves(
        no_jit_log, jit_log,
        os.path.join(RESULTS_DIR, "loss_curve.png"),
    )
    plot_accuracy_curves(
        no_jit_log, jit_log,
        os.path.join(RESULTS_DIR, "accuracy_curve.png"),
    )

    # ── Print Summary ─────────────────────────────
    print_benchmark_summary(no_jit_log, jit_log)

    print("\n✅ Benchmark complete! Results saved to results/\n")

    return no_jit_log, jit_log


if __name__ == "__main__":
    run_benchmark()
