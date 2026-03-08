"""
Neural network model definitions for MNIST classification in JAX.
Implements a simple MLP and a CNN, using pure JAX (no Flax) for clarity.
"""

import jax
import jax.numpy as jnp
import jax.random as jrandom


#  Parameter Initialization

def init_mlp_params(rng_key, layer_sizes=(784, 512, 256, 10)):
    """
    Initialize parameters for a multi-layer perceptron.

    Args:
        rng_key: JAX PRNG key
        layer_sizes: Tuple of layer dimensions, e.g. (784, 512, 256, 10)

    Returns:
        List of (weight, bias) tuples for each layer.
    """
    params = []
    for i in range(len(layer_sizes) - 1):
        rng_key, subkey = jrandom.split(rng_key)
        fan_in = layer_sizes[i]
        fan_out = layer_sizes[i + 1]
        # He initialization
        scale = jnp.sqrt(2.0 / fan_in)    # prevents gradients from exploding or vanishing 
        w = scale * jrandom.normal(subkey, (fan_in, fan_out))
        b = jnp.zeros(fan_out)
        params.append((w, b)) # store parameters
    return params



#  Forward Pass
def mlp_forward(params, x):
    """
    Forward pass through the MLP.
    """
    # Flatten input
    x = x.reshape(x.shape[0], -1)  # (batch, 784)

    # Hidden layers with ReLU
    for w, b in params[:-1]:
        x = jnp.dot(x, w) + b # does linear transoformation
        x = jax.nn.relu(x) # does RELU activation

    # Output layer (no activation — raw logits)
    w, b = params[-1]
    logits = jnp.dot(x, w) + b
    return logits# final layer no activation 


#  Loss Function

def cross_entropy_loss(params, images, labels):

    #Compute softmax cross-entropy loss.

 
    logits = mlp_forward(params, images)
    #converts logits into log probabilities 
    log_probs = jax.nn.log_softmax(logits, axis=-1) # softmax converts scores into probabilitiees
    # Select the log-prob of the correct class
    one_hot_labels = jax.nn.one_hot(labels, num_classes=10)
    loss = -jnp.sum(one_hot_labels * log_probs, axis=-1) # compute loss entropy
    return jnp.mean(loss)


def compute_accuracy(params, images, labels):

    logits = mlp_forward(params, images)
    predictions = jnp.argmax(logits, axis=-1)
    return jnp.mean(predictions == labels)


#  Gradient Computation
# Gradient function (not JIT-compiled — used by train_no_jit.py)
grad_loss = jax.grad(cross_entropy_loss)

"""here JAX's mose powerful feature - automatic differentiation
we dont have to write the backpropagation
JAX does it but itself """
# JIT-compiled gradient function (used by train_with_jit.py)
grad_loss_jit = jax.jit(jax.grad(cross_entropy_loss))

def sgd_update(params, grads, learning_rate=0.01):
    """Perform a SGD update on the parameters."""
    
    return [
        (w - learning_rate * dw, b - learning_rate * db)
        for (w, b), (dw, db) in zip(params, grads)
    ]

def model_summary(layer_sizes=(784, 512, 256, 10)):
    """Print a summary of the model architecture."""
    total_params = 0
    print("\n┌─────────────────────────────────────────────────┐")
    print("│              MLP Model Summary                  │")
    print("├──────────┬──────────────┬────────────────────────┤")
    print("│  Layer   │    Shape     │   Parameters           │")
    print("├──────────┼──────────────┼────────────────────────┤")
    for i in range(len(layer_sizes) - 1):
        fan_in = layer_sizes[i]
        fan_out = layer_sizes[i + 1]
        n_params = fan_in * fan_out + fan_out
        total_params += n_params
        act = "ReLU" if i < len(layer_sizes) - 2 else "Softmax"
        print(f"│  FC-{i+1}    │ ({fan_in:>4},{fan_out:>4}) │ {n_params:>10,}  ({act:<8}) │")
    print("├──────────┼──────────────┼────────────────────────┤")
    print(f"│  Total   │              │ {total_params:>10,}               │")
    print("└──────────┴──────────────┴────────────────────────┘")
    return total_params


if __name__ == "__main__":
    key = jrandom.PRNGKey(42)
    params = init_mlp_params(key)
    model_summary()

    # Quick smoke test
    dummy_input = jnp.ones((4, 28, 28, 1))
    logits = mlp_forward(params, dummy_input)
    print(f"\nSmoke test — input: {dummy_input.shape} → logits: {logits.shape}")
    print(f"Logits sample: {logits[0]}")
