# Tangma: a tanh-guided activation with learnable parameters

```
Tangma(x) = x · tanh(x + α) + γx
```

**α** moves where the nonlinearity happens. **γ** adds a linear path. Both are learned.

[Paper (arXiv 2507.10560)](https://arxiv.org/abs/2507.10560) · [MNIST](mnist_cnn.ipynb) · [CIFAR-10](cifar10_cnn.ipynb)

## How it was built

### Step 1. Name the problem

| Activation | Limitation targeted |
|---|---|
| ReLU | No gradient for negative inputs, so neurons can die |
| Swish | Gradient fades for large negative inputs |
| GELU | Small gradients for moderate negatives, costlier to compute |

### Step 2. Compose the function

Start with `x · tanh(x)`, which is smooth. Add a shift α inside the tanh so the network can choose where it bends. Add γx so a linear path survives saturation.

### Step 3. Check the limits

| Input | Tangma(x) approaches | Slope |
|---|---|---|
| x → +∞ | (γ + 1)x | γ + 1 |
| x ≈ 0 | (tanh α + γ)x | tanh α + γ |
| x → −∞ | (γ − 1)x | γ − 1 |

```
d/dx = tanh(x + α) + x · sech²(x + α) + γ
```

The function is not monotonic, so this slope can be zero at some points. At initialization (α = γ = 0) it is zero at x = 0.

![Tangma and its derivative](tangma_paper/function_derivative.png)

### Step 4. Implement it

```python
class Tangma(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.gamma = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return x * torch.tanh(x + self.alpha) + self.gamma * x
```

Two scalars. One instance is reused at every activation site, so a whole network learns a single α and γ.

### Step 5. Build two test beds

Small CNNs with the activation passed in as an argument, so it is the only thing that changes.

```
MNIST      conv32 → act → conv64 → act → pool → drop .25 → fc128 → act → drop .5 → fc10
CIFAR-10   [conv → act → pool] × 3 (32, 64, 128) → fc512 → act → drop .5 → fc10
```

### Step 6. Fix the protocol

Adam, lr 1e-3, cross-entropy, 10 epochs, a fresh model per activation. Batch 64 (MNIST) and 128 (CIFAR-10). RTX 4060 Mobile.

### Step 7. Measure

Train loss, validation loss, accuracy and epoch time for each activation, plus α and γ during training.

## Results

As reported in the paper: one run per activation.

### MNIST

| Activation | Val acc (%) | Val loss | Train loss | Epoch (s) |
|---|---|---|---|---|
| **Tangma** | **99.09** | **0.0363** | **0.0239** | 3.45 |
| ReLU | 98.96 | 0.0451 | 0.0278 | **2.82** |
| GELU | 98.94 | 0.0506 | 0.0264 | 2.89 |
| Swish | 98.91 | 0.0533 | 0.0283 | 3.44 |

### CIFAR-10

| Activation | Val acc (%) | Val loss | Train loss | Epoch (s) |
|---|---|---|---|---|
| **Tangma** | **78.15** | 0.7631 | 0.2270 | **8.97** |
| GELU | 77.99 | 0.7740 | **0.1840** | 11.32 |
| Swish | 77.59 | 0.7649 | 0.2400 | 11.20 |
| ReLU | 77.42 | **0.7032** | 0.3802 | 9.35 |

![CIFAR-10 curves](tangma_paper/cifar_data.png)

### Validation accuracy by epoch

MNIST

| Epoch | Tangma | ReLU | Swish | GELU |
|---|---|---|---|---|
| 1 | 98.12 | 97.68 | 98.08 | 98.14 |
| 2 | 98.45 | 98.54 | 98.39 | 98.60 |
| 3 | 98.66 | 98.60 | 98.72 | 98.60 |
| 4 | 98.70 | 98.65 | 98.70 | 98.74 |
| 5 | 98.93 | 98.90 | 98.76 | 98.66 |
| 6 | 98.92 | 98.92 | 98.85 | 98.87 |
| 7 | 98.84 | 98.72 | 98.78 | 98.78 |
| 8 | 98.98 | 98.78 | 98.86 | 98.85 |
| 9 | 99.00 | 98.88 | 98.86 | 98.91 |
| 10 | 99.09 | 98.96 | 98.91 | 98.94 |

CIFAR-10

| Epoch | Tangma | Swish | GELU | ReLU |
|---|---|---|---|---|
| 1 | 52.76 | 59.01 | 60.72 | 57.52 |
| 2 | 66.51 | 65.74 | 68.80 | 66.80 |
| 3 | 71.26 | 71.43 | 73.51 | 71.68 |
| 4 | 75.10 | 73.87 | 75.12 | 74.08 |
| 5 | 76.32 | 75.48 | 76.25 | 73.28 |
| 6 | 76.70 | 76.10 | 77.29 | 75.78 |
| 7 | 76.55 | 77.02 | 77.74 | 76.88 |
| 8 | 78.40 | 76.96 | 77.99 | 76.34 |
| 9 | 78.16 | 77.16 | 77.89 | 77.58 |
| 10 | 78.15 | 77.59 | 77.99 | 77.42 |

### What α and γ learned (batch 260)

| Epoch | MNIST α | MNIST γ | CIFAR-10 α | CIFAR-10 γ |
|---|---|---|---|---|
| 1 | -0.0004 | 0.0222 | 0.1306 | 0.1169 |
| 2 | 0.0742 | 0.0627 | 0.2133 | 0.1923 |
| 3 | 0.1737 | 0.0971 | 0.2756 | 0.2499 |
| 4 | 0.2230 | 0.1217 | 0.3131 | 0.2859 |
| 5 | 0.2539 | 0.1345 | 0.3397 | 0.3127 |
| 6 | 0.2625 | 0.1398 | 0.3678 | 0.3399 |
| 7 | 0.2689 | 0.1380 | 0.3804 | 0.3507 |
| 8 | 0.2749 | 0.1349 | 0.3940 | 0.3644 |
| 9 | 0.2808 | 0.1337 | 0.3979 | 0.3744 |
| 10 | 0.2805 | 0.1336 | 0.3990 | 0.3777 |

Both move away from zero and level off. On CIFAR-10 they settle higher, especially γ.

<details>
<summary><b>Full per-epoch logs: MNIST</b></summary>

**Tangma**

| Epoch | Train loss | Val loss | Val acc (%) | Time (s) |
|---|---|---|---|---|
| 1 | 0.2505 | 0.0650 | 98.12 | 3.96 |
| 2 | 0.1015 | 0.0537 | 98.45 | 3.43 |
| 3 | 0.0752 | 0.0442 | 98.66 | 3.47 |
| 4 | 0.0595 | 0.0448 | 98.70 | 3.35 |
| 5 | 0.0483 | 0.0394 | 98.93 | 3.47 |
| 6 | 0.0425 | 0.0397 | 98.92 | 3.51 |
| 7 | 0.0350 | 0.0398 | 98.84 | 3.53 |
| 8 | 0.0316 | 0.0401 | 98.98 | 3.43 |
| 9 | 0.0295 | 0.0387 | 99.00 | 3.51 |
| 10 | 0.0239 | 0.0363 | 99.09 | 3.37 |

**ReLU**

| Epoch | Train loss | Val loss | Val acc (%) | Time (s) |
|---|---|---|---|---|
| 1 | 0.2756 | 0.0720 | 97.68 | 2.83 |
| 2 | 0.1000 | 0.0519 | 98.54 | 2.83 |
| 3 | 0.0767 | 0.0477 | 98.60 | 2.80 |
| 4 | 0.0631 | 0.0462 | 98.65 | 2.80 |
| 5 | 0.0508 | 0.0435 | 98.90 | 2.83 |
| 6 | 0.0476 | 0.0428 | 98.92 | 2.80 |
| 7 | 0.0396 | 0.0502 | 98.72 | 2.82 |
| 8 | 0.0393 | 0.0444 | 98.78 | 2.80 |
| 9 | 0.0338 | 0.0458 | 98.88 | 2.84 |
| 10 | 0.0278 | 0.0451 | 98.96 | 2.89 |

**Swish**

| Epoch | Train loss | Val loss | Val acc (%) | Time (s) |
|---|---|---|---|---|
| 1 | 0.2401 | 0.0685 | 98.08 | 3.30 |
| 2 | 0.0814 | 0.0564 | 98.39 | 3.33 |
| 3 | 0.0630 | 0.0458 | 98.72 | 3.42 |
| 4 | 0.0525 | 0.0503 | 98.70 | 4.10 |
| 5 | 0.0441 | 0.0481 | 98.76 | 3.44 |
| 6 | 0.0396 | 0.0489 | 98.85 | 3.58 |
| 7 | 0.0351 | 0.0429 | 98.78 | 3.38 |
| 8 | 0.0345 | 0.0477 | 98.86 | 3.32 |
| 9 | 0.0303 | 0.0571 | 98.86 | 3.35 |
| 10 | 0.0283 | 0.0533 | 98.91 | 3.30 |

**GELU**

| Epoch | Train loss | Val loss | Val acc (%) | Time (s) |
|---|---|---|---|---|
| 1 | 0.2278 | 0.0653 | 98.14 | 3.02 |
| 2 | 0.0824 | 0.0486 | 98.60 | 2.99 |
| 3 | 0.0625 | 0.0513 | 98.60 | 2.87 |
| 4 | 0.0513 | 0.0508 | 98.74 | 2.83 |
| 5 | 0.0430 | 0.0472 | 98.66 | 2.83 |
| 6 | 0.0377 | 0.0455 | 98.87 | 2.83 |
| 7 | 0.0332 | 0.0533 | 98.78 | 2.87 |
| 8 | 0.0312 | 0.0480 | 98.85 | 2.85 |
| 9 | 0.0278 | 0.0471 | 98.91 | 2.86 |
| 10 | 0.0264 | 0.0506 | 98.94 | 2.83 |

</details>

<details>
<summary><b>Full per-epoch logs: CIFAR-10</b></summary>

**Tangma**

| Epoch | Train loss | Val loss | Val acc (%) | Time (s) |
|---|---|---|---|---|
| 1 | 1.7313 | 1.3016 | 52.76 | 8.57 |
| 2 | 1.1485 | 0.9421 | 66.51 | 8.61 |
| 3 | 0.8750 | 0.8160 | 71.26 | 8.72 |
| 4 | 0.7059 | 0.7282 | 75.10 | 8.71 |
| 5 | 0.5773 | 0.6962 | 76.32 | 8.80 |
| 6 | 0.4742 | 0.6946 | 76.70 | 8.78 |
| 7 | 0.3800 | 0.7271 | 76.55 | 8.79 |
| 8 | 0.3132 | 0.7062 | 78.40 | 8.95 |
| 9 | 0.2628 | 0.7247 | 78.16 | 9.72 |
| 10 | 0.2270 | 0.7631 | 78.15 | 9.78 |

**Swish**

| Epoch | Train loss | Val loss | Val acc (%) | Time (s) |
|---|---|---|---|---|
| 1 | 1.4615 | 1.1562 | 59.01 | 9.71 |
| 2 | 1.0499 | 0.9742 | 65.74 | 10.60 |
| 3 | 0.8560 | 0.8226 | 71.43 | 14.16 |
| 4 | 0.7270 | 0.7437 | 73.87 | 12.15 |
| 5 | 0.6126 | 0.7231 | 75.48 | 11.66 |
| 6 | 0.5213 | 0.7099 | 76.10 | 11.19 |
| 7 | 0.4381 | 0.7001 | 77.02 | 11.30 |
| 8 | 0.3583 | 0.7349 | 76.96 | 10.60 |
| 9 | 0.2918 | 0.7784 | 77.16 | 9.38 |
| 10 | 0.2400 | 0.7649 | 77.59 | 12.25 |

**GELU**

| Epoch | Train loss | Val loss | Val acc (%) | Time (s) |
|---|---|---|---|---|
| 1 | 1.4403 | 1.0960 | 60.72 | 12.18 |
| 2 | 1.0019 | 0.8861 | 68.80 | 13.24 |
| 3 | 0.7946 | 0.7676 | 73.51 | 12.83 |
| 4 | 0.6489 | 0.7363 | 75.12 | 11.57 |
| 5 | 0.5351 | 0.6913 | 76.25 | 9.32 |
| 6 | 0.4362 | 0.6842 | 77.29 | 9.54 |
| 7 | 0.3514 | 0.6920 | 77.74 | 9.52 |
| 8 | 0.2863 | 0.7174 | 77.99 | 9.40 |
| 9 | 0.2302 | 0.7473 | 77.89 | 9.43 |
| 10 | 0.1840 | 0.7740 | 77.99 | 9.25 |

**ReLU**

| Epoch | Train loss | Val loss | Val acc (%) | Time (s) |
|---|---|---|---|---|
| 1 | 1.4932 | 1.1932 | 57.52 | 9.19 |
| 2 | 1.0897 | 0.9533 | 66.80 | 9.31 |
| 3 | 0.8931 | 0.8240 | 71.68 | 9.29 |
| 4 | 0.7721 | 0.7461 | 74.08 | 9.30 |
| 5 | 0.6836 | 0.7827 | 73.28 | 9.21 |
| 6 | 0.6126 | 0.7111 | 75.78 | 9.10 |
| 7 | 0.5417 | 0.6951 | 76.88 | 9.21 |
| 8 | 0.4783 | 0.6971 | 76.34 | 9.41 |
| 9 | 0.4326 | 0.6960 | 77.58 | 8.69 |
| 10 | 0.3802 | 0.7032 | 77.42 | 9.99 |

</details>

## Takeaways

- **Holds:** Tangma finished with the highest accuracy on both datasets, and α and γ learned stable values.
- **Modest:** the margin over the next best is 0.13 points (MNIST) and 0.16 points (CIFAR-10), from single runs.
- **Mixed:** ReLU had the lowest CIFAR-10 validation loss. Tangma was among the slower two on MNIST.
- **Next:** several seeds, per-layer or per-channel α and γ, deeper networks.

## Reproducing

- **MNIST:** download `mnist_train.csv.zip` from Kaggle, then run `mnist_cnn.ipynb`. The 80/20 split is not seeded.
- **CIFAR-10:** the committed notebook **does not run as is**. It uses `nn.module` for `nn.Module`, and defines `CIFAR_CNN` but calls `CNNModel`.
