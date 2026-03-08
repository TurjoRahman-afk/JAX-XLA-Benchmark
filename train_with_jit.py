"""
Train an MLP on MNIST WITH XLA JIT compilation.
This script uses jax.jit to compile the training step for maximum performance.
"""

import time
import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
from functools import partial

from model import init_mlp_params, mlp_forward, cross_entropy_loss, sgd_update, compute_accuracy
from data_loader import load_mnist, create_batches
from utils import Timer, MemoryTracker, print_header, print_epoch_summary, format_time, create_training_log, save_results


#  JIT-compiled training step

@jax.jit
def train_step_jit(params, images, labels, learning_rate):
    """
    Single JIT-compiled training step: forward, backward, update.

    Args:
        params: Model parameters
        images: Batch of images
        labels: Batch of labels
        learning_rate: SGD step size

    Returns:
        (updated_params, loss)
    """
    loss, grads = jax.value_and_grad(cross_entropy_loss)(params, images, labels)
    new_params = sgd_update(params, grads, learning_rate)
    return new_params, loss


@jax.jit
def eval_step_jit(params, images, labels):
    """JIT-compiled evaluation step."""
    return compute_accuracy(params, images, labels)


def train_with_jit(
    num_epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 0.01,
    seed: int = 42,
    verbose: bool = True,
):

    #Train the MLP on MNIST with XLA JIT compilation.

    if verbose:
        print_header("Training WITH XLA JIT")

    log = create_training_log()
    log["mode"] = "with_jit"
    log["config"] = {
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
    }

    # Load Data 
    train_images, train_labels, test_images, test_labels = load_mnist()

    # Initialize Model
    rng_key = jrandom.PRNGKey(seed)
    params = init_mlp_params(rng_key)

    if verbose:
        total_params = sum(w.size + b.size for w, b in params)
        print(f"  Model parameters: {total_params:,}")
        print(f"  Training samples: {train_images.shape[0]:,}")
        print(f"  Batch size: {batch_size}")
        print(f"  Epochs: {num_epochs}")

    # Warm-up JIT compilation
    if verbose:
        print("\n  Warming up JIT compilation...")
    warmup_timer = Timer("jit_warmup")
    with warmup_timer:
        dummy_imgs = jnp.ones((batch_size, 28, 28, 1))
        dummy_lbls = jnp.zeros(batch_size, dtype=jnp.int32)
        _ = train_step_jit(params, dummy_imgs, dummy_lbls, learning_rate)
        # Block until computation completes
        jax.block_until_ready(_)
    if verbose:
        print(f"  JIT warm-up time: {format_time(warmup_timer.elapsed)}")

    log["jit_warmup_time"] = warmup_timer.elapsed

  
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
                        # JIT-compiled training step
                        params, loss = train_step_jit(
                            params, batch_imgs, batch_lbls, learning_rate
                        )
                        epoch_loss += float(loss)
                        num_batches += 1

                    # Ensure all async computations are finished
                    jax.block_until_ready(params)

                avg_loss = epoch_loss / num_batches

                # Evaluate accuracy on test set (JIT-compiled)
                test_acc = float(eval_step_jit(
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
    results = train_with_jit(num_epochs=10, batch_size=128, learning_rate=0.01)
    save_results(results, "results/jit_results.json")
