# aai2-double-descent
# Model-Wise Double Descent in Deep Neural Networks

Empirical reproduction and analysis of the **Double Descent** phenomenon on MNIST with controlled label noise, created for **Algorithms for AI 2** at Technische Hochschule Ingolstadt.

## Overview

Classical statistical learning theory predicts a U-shaped bias–variance trade-off curve where increasing model capacity past an optimal point leads to overfitting and monotonically worse test error. In modern over-parameterized neural networks, however, test error follows a **double descent** curve:

1. **Under-parameterized Regime ($p < n$):** Test error decreases as model capacity grows, reaching a classical local minimum (`width = 8`, `19.02%` test error).
2. **Interpolation Threshold ($p \approx n$):** Once the network has just enough capacity to fit 100% of the noisy training labels (`train_err -> 0%`), it is forced to learn high-norm, oscillating decision boundaries, causing a sharp **test error spike** (`width = 24`, `23.44%` test error).
3. **Over-parameterized Regime ($p \gg n$):** Further increasing width enables gradient-based optimization to find smoother, lower-norm interpolating solutions, causing test error to **descend a second time** (`width = 512`, `11.50%` test error)—outperforming the classical sweet spot.

We also include an explicit regularization ablation (`weight_decay = 0.01`), demonstrating how $\ell_2$ regularization suppresses noisy label memorization and flattens the interpolation peak.

---

## Repository Structure

```text
aai2-double-descent/
├── src/
│   ├── dataset.py          # Deterministic MNIST subsampling & controlled label corruption
│   ├── models.py           # Parameterized 2-hidden-layer ReLU MLP (784 -> k -> k -> 10)
│   ├── train.py            # 30-run width & weight-decay sweep experiment runner
│   └── plot_figures.py     # Generates publication-ready figures from results/metrics.csv
├── results/
│   └── metrics.csv         # Logged train/test loss and error across all 30 runs
├── figures/
│   ├── double_descent_curve.png       # Unregularized double descent curve (wd = 0.0)
│   └── weight_decay_comparison.png    # Regularization ablation (wd = 0.0 vs. 0.01)
├── requirements.txt        # Python dependencies
└── README.md               # Setup and reproduction instructions
├── scientific-note.qmd                  # Quarto source for the scientific note
├── scientific-note.pdf                  # Rendered 4-page scientific note
├── Double_Descent_Presentation.pptx     # 63-slide presentation deck
```

---

## Experimental Setup

- **Data Acquisition:** No manual download is required. Running `python -m src.train` automatically downloads the official MNIST dataset via `torchvision.datasets.MNIST` into `data/`, deterministically subsamples $n = 4{,}000$ training images (`seed = 42`), and injects $15\%$ uniform label noise (`src/dataset.py`).
- **Dataset:** Deterministic subset of $n = 4{,}000$ MNIST training images (`seed = 42`) and the full $10{,}000$ clean MNIST test set.
- **Label Noise:** $15\%$ of training labels ($600$ samples) are deterministically corrupted to uniformly random incorrect classes; test labels remain $100\%$ clean.
- **Architecture:** Fully connected MLP (`784 -> k -> k -> 10`) with ReLU activations across 15 hidden widths:
  $$k \in \{2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 256, 512\}$$
- **Training:** Adam optimizer (`lr = 1e-3`), batch size `128`, trained for `150` epochs without early stopping under two conditions: `weight_decay = 0.0` and `weight_decay = 0.01`.
---

## Reproduction Instructions

### 1. Clone & Set Up Environment
```bash
git clone [https://github.com/faraztahaa/aai2-double-descent.git](https://github.com/faraztahaa/aai2-double-descent.git)
cd aai2-double-descent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Note for macOS users: If SSL certificate verification fails during the initial MNIST download, run `export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")` before running the training script.)*

### 2. Run the Experiment Sweep (~2–4 minutes on CPU)
```bash
python -m src.train
```
This reproduces all 30 runs deterministically (`seed = 42`) and writes the results to `results/metrics.csv`.

### 3. Regenerate Figures
```bash
python -m src.plot_figures
```
This reads `results/metrics.csv` and outputs high-resolution PNG figures into `figures/`.

---

## Key Results Summary

| Hidden Width ($k$) | Trainable Params ($p$) | Train Error (`wd=0.0`) | Test Error (`wd=0.0`) | Test Error (`wd=0.01`) | Regime |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `8` | `6,442` | `18.85%` | `19.02%` | `15.50%` | Classical Sweet Spot |
| `24` | `19,690` | `1.07%` | **`23.44%`** | `13.90%` | **Interpolation Peak** |
| `64` | `55,050` | `0.00%` | `16.93%` | `13.77%` | Early Over-parameterized |
| `512` | `669,706` | `0.00%` | **`11.50%`** | **`10.27%`** | Deep Over-parameterized |

---

## References

1. Belkin, M., Hsu, D., Ma, S., & Mandal, S. (2019). *Reconciling modern machine-learning practice and the classical bias–variance trade-off*. PNAS, 116(32), 15849–15854.
2. Zhang, C., Bengio, S., Hardt, M., Recht, B., & Vinyals, O. (2017). *Understanding deep learning requires rethinking generalization*. ICLR 2017.
3. Nakkiran, P., Kaplun, G., Bansal, Y., Yang, T., Barak, B., & Sutskever, I. (2020). *Deep Double Descent: Where Bigger Models and More Data Hurt*. ICLR 2020.