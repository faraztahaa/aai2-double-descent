import os
import pandas as pd
import matplotlib.pyplot as plt


def main():
    df = pd.read_csv("results/metrics.csv")
    os.makedirs("figures", exist_ok=True)

    df_unreg = df[df["weight_decay"] == 0.0].sort_values("width")
    df_reg = df[df["weight_decay"] == 0.01].sort_values("width")

    # --- Figure 1: Classic Double Descent Curve (Unregularized) ---
    plt.figure(figsize=(8, 5))
    plt.plot(
        df_unreg["width"],
        df_unreg["test_err"] * 100,
        marker="o",
        linewidth=2.2,
        color="#d62728",
        label="Test Error (Clean MNIST)",
    )
    plt.plot(
        df_unreg["width"],
        df_unreg["train_err"] * 100,
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color="#1f77b4",
        label="Train Error (15% Label Noise)",
    )

    # Mark the interpolation peak (Width = 24)
    peak_row = df_unreg.loc[df_unreg[df_unreg["width"] >= 8]["test_err"].idxmax()]
    plt.axvline(
        peak_row["width"],
        color="gray",
        linestyle=":",
        linewidth=1.5,
        label=f"Interpolation Peak (width={int(peak_row['width'])})",
    )

    plt.xscale("log", base=2)
    plt.xticks(df_unreg["width"], df_unreg["width"], rotation=45)
    plt.xlabel("Hidden Layer Width $k$ (log scale)")
    plt.ylabel("Classification Error (%)")
    plt.title("Model-Wise Double Descent on MNIST (n = 4,000, 15% Label Noise)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim(0, 35)
    plt.tight_layout()
    plt.savefig("figures/double_descent_curve.png", dpi=300)
    plt.close()

    # --- Figure 2: Unregularized vs. Weight Decay Ablation ---
    plt.figure(figsize=(8, 5))
    plt.plot(
        df_unreg["width"],
        df_unreg["test_err"] * 100,
        marker="o",
        linewidth=2.2,
        color="#d62728",
        label="Test Error (No Regularization, wd=0.0)",
    )
    plt.plot(
        df_reg["width"],
        df_reg["test_err"] * 100,
        marker="^",
        linewidth=2.2,
        color="#2ca02c",
        label="Test Error (L2 Weight Decay, wd=0.01)",
    )

    plt.xscale("log", base=2)
    plt.xticks(df_unreg["width"], df_unreg["width"], rotation=45)
    plt.xlabel("Hidden Layer Width $k$ (log scale)")
    plt.ylabel("Test Classification Error (%)")
    plt.title("Effect of Explicit L2 Regularization on the Double Descent Peak")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim(0, 35)
    plt.tight_layout()
    plt.savefig("figures/weight_decay_comparison.png", dpi=300)
    plt.close()

    print("Saved figures/double_descent_curve.png and figures/weight_decay_comparison.png")


if __name__ == "__main__":
    main()