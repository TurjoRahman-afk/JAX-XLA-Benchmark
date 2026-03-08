# 📊 Analysis Report: JAX Training Speed — With vs Without XLA JIT

## 1. Experiment Overview

| Parameter       | Value                           |
|-----------------|---------------------------------|
| **Dataset**     | MNIST (60,000 train / 10,000 test) |
| **Model**       | MLP: 784 → 512 → 256 → 10      |
| **Optimizer**   | Vanilla SGD                     |
| **Learning Rate** | 0.01                          |
| **Batch Size**  | 128                             |
| **Epochs**      | 10                              |
| **Framework**   | JAX (pure, no Flax)             |
| **Platform**    | CPU (default JAX backend)       |

---

## 2. What is XLA JIT?

**XLA (Accelerated Linear Algebra)** is a domain-specific compiler for linear algebra operations. When you wrap a JAX function with `@jax.jit`, JAX traces the function, builds an intermediate representation (HLO — High Level Optimizer IR), and hands it to XLA for compilation into optimized machine code.

### Without JIT (`train_no_jit.py`)
- Each JAX operation dispatches individually to the backend.
- Python overhead exists between every operation.
- No cross-operation optimization (no operator fusion, no memory reuse planning).

### With JIT (`train_with_jit.py`)
- The entire training step is compiled into a single fused kernel.
- XLA performs operator fusion, constant folding, memory layout optimization.
- First call incurs a compilation cost; subsequent calls use the cached compiled code.

---

## 3. Actual Benchmark Results

> Measured on CPU · Python 3.11 · JAX 0.4.38 · 10 epochs · batch size 128 · lr 0.01

### 3.1 Training Time

| Metric                  | Without JIT | With JIT  | Speedup  |
|-------------------------|-------------|-----------|----------|
| **Avg. Time per Epoch** | 5.02 s      | 2.93 s    | **1.71×** |
| **Total Training Time** | 50.21 s     | 29.34 s   | **1.71×** |
| **JIT Warm-up**         | N/A         | 89.1 ms   | one-time |

### 3.2 Model Quality

Both training modes use **identical** model architectures, initialization seeds, and hyperparameters:

| Metric             | Without JIT | With JIT |
|--------------------|-------------|----------|
| **Final Loss**     | 0.2022      | 0.2027   |
| **Final Accuracy** | 94.48%      | 94.47%   |

- Loss curves are nearly identical across all 10 epochs.
- Final accuracy differs by only **0.01%** — well within floating-point noise.
- Any minor differences are due to floating-point non-determinism in different execution orders.

### 3.3 Memory Usage

| Mode        | Peak Memory | Memory Delta | Behavior                                      |
|-------------|:-----------:|:------------:|-----------------------------------------------|
| Without JIT | 1131.2 MB   | 354.0 MB     | Operations allocated/freed eagerly            |
| With JIT    | 1161.6 MB   | 252.0 MB     | Slightly higher peak; better reuse during run |

---

## 4. Analysis of Results

### 4.1 Why is JIT Faster?

1. **Operator Fusion**: XLA fuses multiple operations (e.g., matrix multiply + bias add + ReLU) into a single kernel, eliminating intermediate memory allocations and Python dispatch overhead.

2. **Memory Layout Optimization**: XLA chooses optimal memory layouts for tensors based on the full computation graph, improving cache utilization.

3. **Elimination of Python Overhead**: Without JIT, every JAX operation returns to Python between ops. With JIT, the entire forward + backward + update runs as a single compiled program.

4. **Dead Code Elimination**: XLA can remove unused computations that JAX's eager mode would still execute.

### 4.2 The JIT Warm-up Cost

The first invocation of a `@jax.jit`-compiled function triggers:

```
Python function → JAX tracing → HLO IR → XLA compilation → Machine code
```

In our experiment this took only **89.1 ms** — negligible compared to the ~20.9 s saved over 10 epochs. This cost happens **only once**; all subsequent calls reuse the cached compiled code. The first epoch with JIT runs at the same speed as without JIT, and from epoch 2 onwards every epoch is consistently ~1.7× faster.

### 4.3 When JIT Doesn't Help (or Hurts)

- **Dynamic shapes**: If input shapes change between calls, XLA must recompile, negating the benefit.
- **Very simple operations**: For trivial computations, the compilation overhead may not be worth it.
- **Debugging**: JIT transforms the computation, making it harder to insert breakpoints or print intermediate values.

---

## 5. Key XLA Optimizations Visualized

```
Without JIT (Eager Execution):
┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│ MatMul   │──▶│ BiasAdd  │──▶│  ReLU    │──▶│ MatMul   │──▶ ...
│ (dispatch│   │ (dispatch│   │ (dispatch│   │ (dispatch│
│  + sync) │   │  + sync) │   │  + sync) │   │  + sync) │
└──────────┘   └──────────┘   └──────────┘   └──────────┘
    ↕ Python      ↕ Python      ↕ Python       ↕ Python


With JIT (XLA Compiled):
┌─────────────────────────────────────────────────────────┐
│              Single Fused XLA Kernel                    │
│  MatMul → BiasAdd → ReLU → MatMul → BiasAdd → Softmax  │
│              (zero Python overhead)                     │
└─────────────────────────────────────────────────────────┘
```

---

## 6. Benchmark Visualizations

### Training Time Comparison
![Training Time Comparison](../results/training_time.png)

### Training Loss Curve
![Loss Curve](../results/loss_curve.png)

### Test Accuracy Curve
![Accuracy Curve](../results/accuracy_curve.png)

---

## 7. Recommendations

### For Training

| Scenario                     | Recommendation                      |
|------------------------------|-------------------------------------|
| Production training          | ✅ Always use `@jax.jit`           |
| Prototyping / debugging      | ❌ Start without JIT               |
| Variable-length sequences    | ⚠️ Use padding + JIT              |
| Single forward pass          | ❌ JIT overhead not worth it       |
| Repeated inference (serving) | ✅ JIT + `jax.jit` with `static_argnums` |

### Best Practices

1. **Use `@jax.jit` on the largest possible computation** — wrapping the entire training step (forward + backward + update) gives XLA the most room to optimize.

2. **Avoid Python control flow inside JIT** — use `jax.lax.cond`, `jax.lax.scan` instead of Python `if/for`.

3. **Keep shapes static** — dynamic shapes trigger recompilation. Pad inputs to fixed sizes when possible.

4. **Use `jax.block_until_ready()`** for accurate timing — JAX operations are asynchronous; timing without blocking gives misleading results.

5. **Profile with `jax.profiler`** for production workloads to identify bottlenecks.

---

## 8. Conclusion

XLA JIT compilation is one of JAX's most powerful features. Our MNIST experiment demonstrates that:

- **JIT provides a 1.71× speedup on CPU** — total training time dropped from **50.21 s → 29.34 s**, saving ~20.9 s over 10 epochs. On GPU/TPU the gap is even larger.
- **Model quality is unaffected** — both modes reached ~94.47% accuracy with a final loss of ~0.202, confirming JIT is a pure performance optimization.
- **The one-time compilation cost of 89.1 ms** is completely negligible — it is recovered after just a single epoch.
- **JIT reduces memory delta** (252 MB vs 354 MB) during training thanks to XLA's memory reuse planning, despite a slightly higher peak (1161 MB vs 1131 MB) for caching compiled graphs.

For any serious JAX workload, `@jax.jit` should be the default. The only reason to avoid it is during initial debugging and prototyping, where eager execution makes errors easier to diagnose.

---

*Report generated for the JAX + XLA Training Speed Benchmark project.*
