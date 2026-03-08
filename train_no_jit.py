"""
Train an MLP on MNIST WITHOUT XLA JIT compilation.
This script intentionally avoids jax.jit to serve as a baseline.
"""

import time
import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from model import init_mlp_params, mlp_forward, cross_entropy_loss, grad_loss, sgd_update, compute_accuracy
from data_loader import load_mnist, create_batches
from utils import Timer, MemoryTracker, print_header, print_epoch_summary, format_time, create_training_log, save_results


def train_no_jit(
    num_epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 0.01,
    seed: int = 42,
    verbose: bool = True,
):

    if verbose:
        print_header("Training WITHOUT XLA JIT")

    log = create_training_log()
    log["mode"] = "no_jit"
    log["config"] = {
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
    }

    train_images, train_labels, test_images, test_labels = load_mnist()

    rng_key = jrandom.PRNGKey(seed)
    params = init_mlp_params(rng_key)

    if verbose:
        total_params = sum(w.size + b.size for w, b in params)
        print(f"  Model parameters: {total_params:,}")
        print(f"  Training samples: {train_images.shape[0]:,}")
        print(f"  Batch size: {batch_size}")
        print(f"  Epochs: {num_epochs}\n")

    mem_tracker = MemoryTracker()

    with mem_tracker:
        total_timer = Timer("total_training")
        with total_timer:
            for epoch in range(num_epochs):
                epoch_timer = Timer(f"epoch_{epoch}")

                with epoch_timer:
                    # Create batches (reshuffle each epoch)
                    batches = create_batches(
                        train_images, train_labels,
                        batch_size=batch_size, shuffle=True
                    )

                    epoch_loss = 0.0
                    num_batches = 0

                    for batch_imgs, batch_lbls in batches:
                        # Forward + backward (NO JIT)
                        grads = grad_loss(params, batch_imgs, batch_lbls)
                        loss = cross_entropy_loss(params, batch_imgs, batch_lbls)

                        # Update parameters
                        params = sgd_update(params, grads, learning_rate)

                        epoch_loss += float(loss)
                        num_batches += 1

                avg_loss = epoch_loss / num_batches

                # Evaluate accuracy on test set
                test_acc = float(compute_accuracy(
                    params,
                    jnp.array(test_images),
                    jnp.array(test_labels),
                ))

                # Record metrics
                log["epoch_times"].append(epoch_timer.elapsed)
                log["losses"].append(avg_loss)
                log["accuracies"].append(test_acc)
                log["memory_usage"].append(mem_tracker.after if hasattr(mem_tracker, 'after') else 0)

                if verbose:
                    print_epoch_summary(epoch, num_epochs, avg_loss, test_acc, epoch_timer.elapsed)

    log["total_time"] = total_timer.elapsed
    log["memory"] = mem_tracker.summary()

    if verbose:
        print(f"\n  Total training time: {format_time(total_timer.elapsed)}")
        print(f"  Final test accuracy: {log['accuracies'][-1]:.2%}")
        print(f"  Peak memory: {mem_tracker.peak:.1f} MB")

    return log

if __name__ == "__main__":
    results = train_no_jit(num_epochs=10, batch_size=128, learning_rate=0.01)
    save_results(results, "results/no_jit_results.json")
