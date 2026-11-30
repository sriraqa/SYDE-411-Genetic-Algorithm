"""Blank data-science starter.

From this folder, install and run with:
uv run --with numpy --with scikit-learn --with matplotlib python main.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split


def main() -> None:
    """Save a blank plot as a starting point for your own data."""
    x = np.array([], dtype=float)
    y = np.array([], dtype=float)

    # Example scikit-learn starting point once you have features and labels:
    # X_train, X_test, y_train, y_test = train_test_split(
    #     features, labels, test_size=0.2, random_state=42
    # )

    _, ax = plt.subplots()
    ax.set(title="Your plot", xlabel="X", ylabel="Y")
    ax.grid(True, alpha=0.3)

    # Replace the empty arrays with your data to populate the plot.
    ax.plot(x, y, label="Series")
    ax.legend()

    output_path = Path(__file__).with_name("plot.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
